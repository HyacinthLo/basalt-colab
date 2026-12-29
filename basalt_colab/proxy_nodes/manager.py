"""Proxy node persistence, loopback Xray/sing-box lifecycle, 0-CU exit probing, and CLI context."""
from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from basalt_colab.paths import Paths
from basalt_colab.proxy_nodes.core import (
    _XRAY_INSTALL_TIMEOUT_S,
    CoreInfo,
    _atomic_write_json,
    _launch_vless_core,
    _pid_alive,
    _terminate_proc,
    find_proxy_core,
    install_latest_xray,
)
from basalt_colab.proxy_nodes.uri import (
    SINGBOX_UNSUPPORTED_TRANSPORTS,
    ParsedNode,
    ProxyNodeError,
    _clean_text,
    _slug_id,
    parse_node_uri,
    redact_proxy_secrets,
)

_GEOIP_ENDPOINTS = (
    "https://ipinfo.io/json",
    "https://api.ip.sb/geoip",
)
_COLAB_PROBE_URL = "https://colaboratory.googleapis.com/"
_XRAY_RETRY_COOLDOWN_S = 60.0


def _auto_xray_enabled_by_env() -> bool:
    """Opt-in flag for automatic Xray-core download on startup (default: off)."""
    if os.environ.get("FAKE_COLAB_DIR"):
        return False
    raw = os.environ.get("BASALT_COLAB_AUTO_INSTALL_XRAY", "").strip().lower()
    return raw in ("1", "true", "yes", "on")


def _probe_exit_via_proxy(proxy_url: str | None, *, timeout: float = 10.0) -> dict[str, Any]:
    """Checks exit IP geolocation and Colab MCP HTTPS reachability (0 CU)."""
    handler = (
        urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url})
        if proxy_url
        else urllib.request.ProxyHandler({})
    )
    opener = urllib.request.build_opener(handler)

    geo_data: dict[str, Any] = {}
    geo_err = ""
    latency_ms: int | None = None

    for url in _GEOIP_ENDPOINTS:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "basalt-colab-node-test/1.0", "Accept": "application/json"},
        )
        t0 = time.monotonic()
        try:
            with opener.open(req, timeout=timeout) as resp:
                raw = resp.read(16384).decode("utf-8", "replace")
            latency_ms = max(1, int(round((time.monotonic() - t0) * 1000)))
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and (parsed.get("ip") or parsed.get("country") or parsed.get("country_code")):
                geo_data = parsed
                geo_err = ""
                break
        except Exception as exc:
            geo_err = redact_proxy_secrets(str(exc))

    colab_ok = False
    colab_latency_ms: int | None = None
    colab_err = ""
    t1 = time.monotonic()
    try:
        req2 = urllib.request.Request(
            _COLAB_PROBE_URL,
            method="GET",
            headers={"User-Agent": "basalt-colab-node-test/1.0"},
        )
        with opener.open(req2, timeout=timeout) as resp:
            _ = resp.status
        colab_ok = True
        colab_latency_ms = max(1, int(round((time.monotonic() - t1) * 1000)))
    except urllib.error.HTTPError:
        # 401/403/404 from Google API confirms full TLS/TCP reachability through the proxy.
        colab_ok = True
        colab_latency_ms = max(1, int(round((time.monotonic() - t1) * 1000)))
    except Exception as exc:
        colab_err = redact_proxy_secrets(str(exc))

    ip = str(geo_data.get("ip") or "").strip()
    country = str(geo_data.get("country") or geo_data.get("country_code") or "").strip().upper()
    region = str(geo_data.get("region") or "").strip()
    city = str(geo_data.get("city") or "").strip()
    org = str(geo_data.get("org") or geo_data.get("organization") or "").strip()

    ok = bool(geo_data) or colab_ok
    err_parts = [p for p in (geo_err if not geo_data else "", colab_err if not colab_ok else "") if p]
    return {
        "ok": ok,
        "latency_ms": colab_latency_ms if colab_latency_ms is not None else latency_ms,
        "geo_latency_ms": latency_ms,
        "ip": ip,
        "country": country,
        "region": region,
        "city": city,
        "org": org,
        "colab_ok": colab_ok,
        "tested_at": int(time.time()),
        "error": redact_proxy_secrets("; ".join(err_parts))[:240],
    }


def _sanitize_node(rec: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "id": str(rec.get("id") or ""),
        "name": str(rec.get("name") or ""),
        "kind": str(rec.get("kind") or ""),
        "host": str(rec.get("host") or ""),
        "port": int(rec.get("port") or 0),
        "protocol_summary": str(rec.get("protocol_summary") or ""),
        "masked_uri": str(rec.get("masked_uri") or ""),
        "created_at": int(rec.get("created_at") or 0),
    }
    lt = rec.get("last_test")
    if isinstance(lt, dict):
        sanitized_lt = dict(lt)
        if "error" in sanitized_lt:
            sanitized_lt["error"] = redact_proxy_secrets(str(sanitized_lt.get("error") or ""))[:240]
        out["last_test"] = sanitized_lt
    return out


# Process-local registry keyed by resolved state_dir so `colab_env()` and `mcp.py`
# automatically read the live ProxyNodeManager inside `serve`.
_REGISTRY_LOCK = threading.Lock()
_REGISTRY: dict[str, ProxyNodeManager] = {}
_TEMP_OVERRIDE: dict[str, str] = {}


def _state_key(paths: Paths) -> str:
    try:
        return str(paths.state_dir.resolve())
    except OSError:
        return str(paths.state_dir)


class ProxyNodeManager:
    """Manages saved exit proxy nodes, active selection, and loopback xray/sing-box lifecycle."""

    def __init__(
        self,
        paths: Paths,
        logger: Any | None = None,
        *,
        auto_install_core: bool | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> None:
        self.paths = paths
        self.logger = logger
        self._auto_install_core = (
            _auto_xray_enabled_by_env() if auto_install_core is None else bool(auto_install_core)
        )
        self._on_change = on_change
        self._lock = threading.RLock()
        self._install_lock = threading.Lock()
        self._installing_core = False
        self._install_done: threading.Event | None = None
        self._install_error = ""
        self._last_install_attempt_at = 0.0
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None
        self._local_port: int | None = None
        self._running_node_id: str = ""
        self._last_error: str = ""
        self._disk_error: str = ""
        self._direct_last_test: dict[str, Any] | None = None
        self._state: dict[str, Any] = self._load_disk()

    def _log(self, msg: str) -> None:
        if self.logger is not None:
            try:
                self.logger.log(msg, echo=False)
            except Exception:
                pass

    def _load_disk(self) -> dict[str, Any]:
        p = self.paths.proxy_nodes_file
        if not p.is_file():
            self._disk_error = ""
            return {"version": 1, "active_id": "", "nodes": []}
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            self._disk_error = redact_proxy_secrets(f"corrupt {p.name}: {exc}")
            self._last_error = self._disk_error
            return {"version": 1, "active_id": "", "nodes": []}
        if not isinstance(raw, dict):
            self._disk_error = f"corrupt {p.name}: expected a JSON object"
            self._last_error = self._disk_error
            return {"version": 1, "active_id": "", "nodes": []}
        self._disk_error = ""
        nodes_in = raw.get("nodes")
        nodes: list[dict[str, Any]] = []
        if isinstance(nodes_in, list):
            for item in nodes_in:
                if isinstance(item, dict) and item.get("id") and item.get("uri"):
                    nodes.append(dict(item))
        active_id = str(raw.get("active_id") or "").strip()
        if active_id and not any(str(n.get("id")) == active_id for n in nodes):
            active_id = ""
        return {"version": 1, "active_id": active_id, "nodes": nodes}

    def _save_disk(self) -> None:
        self.paths.ensure_dirs()
        _atomic_write_json(self.paths.proxy_nodes_file, self._state)
        self._disk_error = ""

    def _write_runtime_file(self, *, node_id: str, url: str, kind: str, core_kind: str) -> None:
        self.paths.ensure_dirs()
        _atomic_write_json(
            self.paths.proxy_runtime_file,
            {
                "pid": os.getpid(),
                "core_pid": int(self._proc.pid) if self._proc is not None else 0,
                "node_id": node_id,
                "url": url,
                "kind": kind,
                "core": core_kind,
                "updated_at": int(time.time()),
            },
        )

    def _remove_runtime_file(self) -> None:
        try:
            self.paths.proxy_runtime_file.unlink(missing_ok=True)
        except OSError:
            pass

    def _stop_core_locked(self) -> None:
        if self._proc is not None:
            _terminate_proc(self._proc)
            self._proc = None
        self._local_port = None
        self._running_node_id = ""
        self._remove_runtime_file()
        try:
            self.paths.proxy_core_config_file.unlink(missing_ok=True)
        except OSError:
            pass

    def _find_node_locked(self, node_id: str) -> dict[str, Any] | None:
        for n in self._state["nodes"]:
            if str(n.get("id")) == node_id:
                return n
        return None

    def register(self) -> None:
        with _REGISTRY_LOCK:
            _REGISTRY[_state_key(self.paths)] = self

    def unregister(self) -> None:
        with _REGISTRY_LOCK:
            key = _state_key(self.paths)
            if _REGISTRY.get(key) is self:
                del _REGISTRY[key]

    def set_on_change(self, cb: Callable[[], None] | None) -> None:
        self._on_change = cb

    def _notify_change(self) -> None:
        cb = self._on_change
        if cb is not None and not self._closed:
            try:
                cb()
            except Exception:
                pass

    def _start_background_install(
        self,
        *,
        retry_active: bool = False,
        force: bool = False,
        explicit: bool = False,
    ) -> threading.Event | None:
        if self._closed or (not explicit and not self._auto_install_core):
            return None
        with self._install_lock:
            if self._installing_core and self._install_done is not None:
                return self._install_done
            now = time.monotonic()
            if (
                not force
                and not explicit
                and self._last_install_attempt_at
                and (now - self._last_install_attempt_at) < _XRAY_RETRY_COOLDOWN_S
            ):
                return None
            evt = threading.Event()
            self._installing_core = True
            self._install_done = evt
            self._install_error = ""
            self._last_install_attempt_at = now

        def _worker() -> None:
            installed_ok = False
            err_msg = ""
            dl_proxy_url: str | None = None
            with self._lock:
                aid = str(self._state.get("active_id") or "")
                rec = self._find_node_locked(aid) if aid else None
                if rec is not None and str(rec.get("kind") or "") in ("http", "https"):
                    try:
                        parsed_http = parse_node_uri(str(rec.get("uri") or ""))
                        if parsed_http.kind in ("http", "https"):
                            dl_proxy_url = parsed_http.uri
                    except ProxyNodeError:
                        dl_proxy_url = None
            try:
                if not self._closed:
                    if dl_proxy_url:
                        install_latest_xray(
                            self.paths,
                            logger=self.logger,
                            timeout=_XRAY_INSTALL_TIMEOUT_S,
                            proxy_url=dl_proxy_url,
                        )
                    else:
                        install_latest_xray(self.paths, logger=self.logger, timeout=_XRAY_INSTALL_TIMEOUT_S)
                    installed_ok = True
            except ProxyNodeError as exc:
                err_msg = redact_proxy_secrets(str(exc))
                self._log(f"proxy core install failed: {err_msg}")
            except Exception as exc:
                err_msg = redact_proxy_secrets(str(exc))
                self._log(f"proxy core install unexpected error: {err_msg}")
            finally:
                with self._install_lock:
                    self._installing_core = False
                    self._install_error = "" if installed_ok else err_msg
                    evt.set()
            if installed_ok and retry_active and not self._closed:
                with self._lock:
                    if str(self._state.get("active_id") or "") and (
                        self._proc is None or self._proc.poll() is not None
                    ):
                        try:
                            self._ensure_active_locked()
                        except ProxyNodeError as exc:
                            self._last_error = redact_proxy_secrets(str(exc))
                            self._log(f"proxy node delayed startup failed: {self._last_error}")
            elif not installed_ok and not self._closed:
                with self._lock:
                    aid_now = str(self._state.get("active_id") or "")
                    rec_now = self._find_node_locked(aid_now) if aid_now else None
                    if rec_now is not None and str(rec_now.get("kind") or "") == "vless" and (
                        self._proc is None or self._proc.poll() is not None
                    ):
                        self._last_error = f"Xray-core install failed: {err_msg}"
            self._notify_change()

        threading.Thread(target=_worker, name="xray-install", daemon=True).start()
        return evt

    def install_core(self) -> dict[str, Any]:
        """Explicitly starts a single-flight background download of the latest stable Xray-core."""
        core = find_proxy_core(self.paths)
        if core.available:
            snap = self.snapshot()
            snap["already_installed"] = True
            return snap
        with self._lock:
            has_active = bool(str(self._state.get("active_id") or ""))
        self._start_background_install(retry_active=has_active, force=True, explicit=True)
        return self.snapshot()

    def _ensure_core_ready(self, *, wait_timeout: float = _XRAY_INSTALL_TIMEOUT_S + 5.0) -> CoreInfo:
        """Returns installed core immediately, joins an in-flight install, or runs opt-in auto-install."""
        core = find_proxy_core(self.paths)
        if core.available:
            return core
        with self._install_lock:
            inflight = self._install_done if self._installing_core else None
        if inflight is not None:
            inflight.wait(timeout=wait_timeout)
            return find_proxy_core(self.paths)
        if self._auto_install_core:
            evt = self._start_background_install(retry_active=False, force=True)
            if evt is not None:
                evt.wait(timeout=wait_timeout)
        return find_proxy_core(self.paths)

    def _core_status_dict(self) -> tuple[CoreInfo, dict[str, Any]]:
        core = find_proxy_core(self.paths)
        with self._install_lock:
            installing = self._installing_core
            install_err = "" if core.available else self._install_error
        payload = core.to_dict()
        payload["installing"] = installing
        if install_err:
            payload["install_error"] = install_err
        return core, payload

    def startup(self) -> None:
        """Registers manager and activates any saved node without downloading binaries by default."""
        self.register()
        core = find_proxy_core(self.paths)
        with self._lock:
            active_id = str(self._state.get("active_id") or "")
            rec = self._find_node_locked(active_id) if active_id else None
            if self._disk_error:
                self._last_error = self._disk_error
                self._log(f"proxy node startup blocked by corrupt config: {self._disk_error}")
            elif not active_id:
                self._remove_runtime_file()
            elif core.available or rec is None or str(rec.get("kind")) != "vless":
                try:
                    self._ensure_active_locked()
                except ProxyNodeError as exc:
                    self._last_error = redact_proxy_secrets(str(exc))
                    self._log(f"proxy node startup failed for {active_id!r}: {self._last_error}")
            elif not self._auto_install_core:
                self._last_error = (
                    "Xray-core / sing-box is not installed; click Install Xray-core or switch to direct"
                )
        if not core.available and self._auto_install_core:
            self._start_background_install(retry_active=bool(active_id))

    def shutdown(self) -> None:
        self._closed = True
        self.unregister()
        with self._lock:
            self._stop_core_locked()

    def _ensure_active_locked(self) -> str | None:
        if self._disk_error:
            raise ProxyNodeError(self._disk_error)
        active_id = str(self._state.get("active_id") or "")
        if not active_id:
            self._stop_core_locked()
            self._last_error = ""
            return None
        rec = self._find_node_locked(active_id)
        if rec is None:
            self._state["active_id"] = ""
            self._save_disk()
            self._stop_core_locked()
            self._last_error = ""
            return None

        parsed = parse_node_uri(str(rec["uri"]))
        if parsed.kind in ("http", "https"):
            self._stop_core_locked()
            self._last_error = ""
            return parsed.uri

        # VLESS node: reuse running core if healthy
        if (
            self._proc is not None
            and self._proc.poll() is None
            and self._running_node_id == active_id
            and self._local_port is not None
        ):
            return f"http://127.0.0.1:{self._local_port}"

        # Validate core availability and transport compatibility BEFORE stopping any healthy core
        core = find_proxy_core(self.paths)
        if not core.available:
            with self._install_lock:
                err_hint = self._install_error
            if err_hint:
                raise ProxyNodeError(
                    f"Xray-core is not ready ({err_hint}); retry Install Xray-core or place xray in state/bin"
                )
            raise ProxyNodeError(
                "Neither xray nor sing-box was found; install Xray-core or place xray/sing-box "
                "in PATH or state/bin (or use an http:// proxy node)"
            )
        if core.kind == "sing-box" and parsed.transport in SINGBOX_UNSUPPORTED_TRANSPORTS:
            raise ProxyNodeError(
                f"sing-box does not support VLESS transport {parsed.transport!r}; install Xray-core instead"
            )
        self._stop_core_locked()
        proc, port = _launch_vless_core(core, parsed, self.paths.proxy_core_config_file)
        self._proc = proc
        self._local_port = port
        self._running_node_id = active_id
        self._last_error = ""
        url = f"http://127.0.0.1:{port}"
        self._write_runtime_file(node_id=active_id, url=url, kind="vless", core_kind=core.kind or "")
        self._log(
            f"proxy node started: {rec.get('name')} ({parsed.protocol_summary}, {parsed.host}:{parsed.port}) "
            f"via {core.kind} on 127.0.0.1:{port}"
        )
        return url

    def active_proxy_url(self) -> str | None:
        """Returns the active proxy URL, None for Direct, or raises ProxyNodeError (fail-closed)."""
        with self._lock:
            try:
                return self._ensure_active_locked()
            except ProxyNodeError as exc:
                self._last_error = redact_proxy_secrets(str(exc))
                raise

    def summary(self) -> dict[str, Any]:
        """Compact summary embedded in ``/_control/status``."""
        with self._lock:
            core, core_dict = self._core_status_dict()
            active_id = str(self._state.get("active_id") or "")
            rec = self._find_node_locked(active_id) if active_id else None
            if not rec:
                return {
                    "id": "",
                    "name": "Direct (default)",
                    "kind": "direct",
                    "host": "",
                    "protocol_summary": "Direct local connection",
                    "running": not bool(self._disk_error),
                    "error": self._disk_error,
                    "core_available": core.available,
                    "core_kind": core.kind,
                    "core_installing": bool(core_dict.get("installing")),
                    "nodes_count": len(self._state["nodes"]),
                    "last_test": self._direct_last_test,
                }
            running = True
            if rec.get("kind") == "vless":
                running = (
                    self._proc is not None
                    and self._proc.poll() is None
                    and self._running_node_id == active_id
                    and self._local_port is not None
                )
            return {
                "id": str(rec.get("id") or ""),
                "name": str(rec.get("name") or ""),
                "kind": str(rec.get("kind") or ""),
                "host": str(rec.get("host") or ""),
                "port": int(rec.get("port") or 0),
                "protocol_summary": str(rec.get("protocol_summary") or ""),
                "running": running,
                "error": self._last_error,
                "core_available": core.available,
                "core_kind": core.kind,
                "core_installing": bool(core_dict.get("installing")),
                "nodes_count": len(self._state["nodes"]),
                "last_test": dict(rec["last_test"]) if isinstance(rec.get("last_test"), dict) else None,
            }

    def snapshot(self) -> dict[str, Any]:
        """Full sanitized payload for ``GET /_control/nodes``."""
        with self._lock:
            _, core_dict = self._core_status_dict()
            active_id = str(self._state.get("active_id") or "")
            return {
                "active_id": active_id,
                "active": self.summary(),
                "direct_last_test": self._direct_last_test,
                "core": core_dict,
                "nodes": [_sanitize_node(n) for n in self._state["nodes"]],
            }

    def add_node(self, *, uri: str, name: str = "", activate: bool = True) -> dict[str, Any]:
        parsed = parse_node_uri(uri)
        clean_name = _clean_text(name, field="Node name", max_len=64) if name.strip() else parsed.default_name
        if activate and parsed.kind == "vless":
            self._ensure_core_ready()
        with self._lock:
            existing_ids = {str(n.get("id") or "") for n in self._state["nodes"]}
            node_id = _slug_id(clean_name, parsed.uri, existing_ids)
            rec: dict[str, Any] = {
                "id": node_id,
                "name": clean_name,
                "kind": parsed.kind,
                "uri": parsed.uri,
                "host": parsed.host,
                "port": parsed.port,
                "protocol_summary": parsed.protocol_summary,
                "masked_uri": parsed.masked_uri,
                "created_at": int(time.time()),
            }
            self._state["nodes"].append(rec)
            self._save_disk()
            self._log(f"proxy node added: {clean_name} ({parsed.masked_uri})")

            activation_warning = ""
            if activate:
                prev_active = str(self._state.get("active_id") or "")
                self._state["active_id"] = node_id
                try:
                    self._ensure_active_locked()
                    self._save_disk()
                except ProxyNodeError as exc:
                    # Keep the newly added node saved, revert active selection, and restore prev_active
                    self._state["active_id"] = prev_active
                    self._save_disk()
                    activation_warning = redact_proxy_secrets(str(exc))
                    if prev_active:
                        try:
                            self._ensure_active_locked()
                        except ProxyNodeError as restore_exc:
                            self._last_error = redact_proxy_secrets(str(restore_exc))
                    else:
                        self._stop_core_locked()
                        self._last_error = ""

            out = self.snapshot()
            out["added_id"] = node_id
            if activation_warning:
                out["warning"] = activation_warning
            return out

    def select_node(self, node_id: str) -> dict[str, Any]:
        target = node_id.strip()
        needs_vless = False
        if target:
            with self._lock:
                rec = self._find_node_locked(target)
                if rec is None:
                    raise ProxyNodeError(f"Proxy node not found: {target!r}")
                needs_vless = str(rec.get("kind") or "") == "vless"
        if needs_vless:
            self._ensure_core_ready()
        with self._lock:
            prev_active = str(self._state.get("active_id") or "")
            prev_disk_err = self._disk_error
            selected_rec = self._find_node_locked(target) if target else None
            if target and selected_rec is None:
                raise ProxyNodeError(f"Proxy node not found: {target!r}")
            self._state["active_id"] = target
            if not target:
                self._disk_error = ""
            try:
                self._ensure_active_locked()
            except ProxyNodeError:
                self._state["active_id"] = prev_active
                self._disk_error = prev_disk_err
                try:
                    if prev_active:
                        self._ensure_active_locked()
                    else:
                        self._stop_core_locked()
                except ProxyNodeError:
                    pass
                raise
            self._save_disk()
            label = "Direct (default)" if selected_rec is None else str(selected_rec.get("name") or target)
            self._log(f"proxy node selected: {label}")
            return self.snapshot()

    def rename_node(self, node_id: str, new_name: str) -> dict[str, Any]:
        target = node_id.strip()
        clean_name = _clean_text(new_name, field="Node name", max_len=64)
        if not clean_name:
            raise ProxyNodeError("Node name cannot be empty")
        with self._lock:
            rec = self._find_node_locked(target)
            if rec is None:
                raise ProxyNodeError(f"Proxy node not found: {target!r}")
            rec["name"] = clean_name
            self._save_disk()
            return self.snapshot()

    def delete_node(self, node_id: str) -> dict[str, Any]:
        target = node_id.strip()
        if not target:
            raise ProxyNodeError("Cannot delete the built-in Direct (default) option")
        with self._lock:
            rec = self._find_node_locked(target)
            if rec is None:
                raise ProxyNodeError(f"Proxy node not found: {target!r}")
            self._state["nodes"] = [n for n in self._state["nodes"] if str(n.get("id")) != target]
            if str(self._state.get("active_id") or "") == target:
                self._state["active_id"] = ""
                self._stop_core_locked()
                self._last_error = ""
            self._save_disk()
            self._log(f"proxy node deleted: {rec.get('name')} ({target})")
            return self.snapshot()

    def test_node(self, node_id: str = "", *, timeout: float = 10.0) -> dict[str, Any]:
        """Tests exit IP geolocation and Colab reachability through the given node (or direct)."""
        target = node_id.strip()
        proxy_url: str | None = None
        temp_proc: subprocess.Popen[bytes] | None = None
        temp_cfg: Path | None = None
        parsed: ParsedNode | None = None

        with self._lock:
            if not target:
                proxy_url = None
            else:
                rec = self._find_node_locked(target)
                if rec is None:
                    raise ProxyNodeError(f"Proxy node not found: {target!r}")
                parsed = parse_node_uri(str(rec["uri"]))
                if parsed.kind in ("http", "https"):
                    proxy_url = parsed.uri
                elif (
                    self._proc is not None
                    and self._proc.poll() is None
                    and self._running_node_id == target
                    and self._local_port is not None
                ):
                    proxy_url = f"http://127.0.0.1:{self._local_port}"

        try:
            if target and proxy_url is None and parsed is not None and parsed.kind == "vless":
                core = self._ensure_core_ready()
                self.paths.ensure_dirs()
                fd, tmp_name = tempfile.mkstemp(prefix="proxy_test_", suffix=".json", dir=str(self.paths.state_dir))
                os.close(fd)
                temp_cfg = Path(tmp_name)
                temp_proc, port = _launch_vless_core(core, parsed, temp_cfg)
                proxy_url = f"http://127.0.0.1:{port}"

            result = _probe_exit_via_proxy(proxy_url, timeout=timeout)
        finally:
            _terminate_proc(temp_proc)
            if temp_cfg is not None:
                try:
                    temp_cfg.unlink(missing_ok=True)
                except OSError:
                    pass

        with self._lock:
            if not target:
                self._direct_last_test = result
            else:
                rec = self._find_node_locked(target)
                if rec is not None:
                    rec["last_test"] = result
                    self._save_disk()
            snap = self.snapshot()
            snap["test_id"] = target
            snap["test"] = result
            return snap


def describe_configured_proxy(paths: Paths) -> str:
    """Returns a human-readable label for the configured exit node without starting any process."""
    p = paths.proxy_nodes_file
    if not p.is_file():
        return "direct"
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"invalid {p.name}"
    if not isinstance(raw, dict):
        return f"invalid {p.name}"
    active_id = str(raw.get("active_id") or "").strip()
    if not active_id:
        return "direct"
    rec = next(
        (n for n in (raw.get("nodes") or []) if isinstance(n, dict) and str(n.get("id")) == active_id),
        None,
    )
    if not rec:
        return "direct"
    name = str(rec.get("name") or active_id).strip()
    summary = str(rec.get("protocol_summary") or rec.get("kind") or "proxy").strip()
    return f"{name} ({summary})"


def resolve_active_proxy_url(paths: Paths, *, allow_unavailable: bool = False) -> str | None:
    """Returns the live HTTP(S) proxy URL for the active node, or None for direct.

    Fails closed (raises ``ProxyNodeError``) when an exit node is configured as active
    but its loopback proxy core is missing or stopped, or when an existing
    ``proxy_nodes.json`` is unreadable/corrupt, unless ``allow_unavailable=True``.
    """
    key = _state_key(paths)
    with _REGISTRY_LOCK:
        override = _TEMP_OVERRIDE.get(key)
        mgr = _REGISTRY.get(key)
    if override:
        return override
    if mgr is not None:
        try:
            return mgr.active_proxy_url()
        except ProxyNodeError:
            if allow_unavailable:
                return None
            raise

    # Standalone CLI path (e.g. `basalt-colab doctor` or `colab_env` outside `serve`)
    p = paths.proxy_nodes_file
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        if allow_unavailable:
            return None
        raise ProxyNodeError(f"cannot read {p.name}: {exc}") from exc
    if not isinstance(raw, dict):
        if allow_unavailable:
            return None
        raise ProxyNodeError(f"corrupt {p.name}: expected a JSON object")
    active_id = str(raw.get("active_id") or "").strip()
    if not active_id:
        return None
    nodes = raw.get("nodes") or []
    rec = next((n for n in nodes if isinstance(n, dict) and str(n.get("id")) == active_id), None)
    if not rec:
        return None
    try:
        parsed = parse_node_uri(str(rec.get("uri") or ""))
    except ProxyNodeError:
        if allow_unavailable:
            return None
        raise
    if parsed.kind in ("http", "https"):
        return parsed.uri

    # For VLESS outside `serve`, reuse `serve`'s live runtime loopback proxy if alive
    rt_file = paths.proxy_runtime_file
    if rt_file.is_file():
        try:
            rt = json.loads(rt_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rt = {}
        if (
            isinstance(rt, dict)
            and str(rt.get("node_id") or "") == active_id
            and _pid_alive(int(rt.get("pid") or 0))
            and str(rt.get("url") or "").startswith("http://127.0.0.1:")
        ):
            try:
                port = int(urllib.parse.urlsplit(str(rt["url"])).port or 0)
                if port:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                        return str(rt["url"])
            except OSError:
                pass
    if allow_unavailable:
        return None
    label = str(rec.get("name") or active_id).strip()
    raise ProxyNodeError(
        f"Active exit proxy node {label!r} is not running; start the proxy server, install Xray-core, or switch to direct"
    )


@contextlib.contextmanager
def active_proxy_context(paths: Paths) -> Iterator[tuple[str | None, str]]:
    """Context manager for standalone CLI commands (like ``doctor``) needing the active proxy node.

    Yields ``(proxy_url, summary_label)``. Reuses ``serve``'s running proxy when alive, or spins up a
    short-lived loopback core for VLESS when ``serve`` is not running.
    """
    existing = resolve_active_proxy_url(paths, allow_unavailable=True)
    p = paths.proxy_nodes_file
    active_name = "direct"
    active_rec: dict[str, Any] | None = None
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ProxyNodeError(f"cannot read {p.name}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ProxyNodeError(f"corrupt {p.name}: expected a JSON object")
        aid = str(raw.get("active_id") or "").strip()
        if aid:
            active_rec = next(
                (n for n in (raw.get("nodes") or []) if isinstance(n, dict) and str(n.get("id")) == aid),
                None,
            )

    if not active_rec:
        yield None, "direct"
        return

    active_name = f"{active_rec.get('name')} ({active_rec.get('protocol_summary') or active_rec.get('kind')})"
    if existing:
        yield existing, active_name
        return

    parsed = parse_node_uri(str(active_rec.get("uri") or ""))
    if parsed.kind in ("http", "https"):
        yield parsed.uri, active_name
        return

    core = find_proxy_core(paths)
    paths.ensure_dirs()
    fd, tmp_name = tempfile.mkstemp(prefix="proxy_cli_", suffix=".json", dir=str(paths.state_dir))
    os.close(fd)
    tmp_cfg = Path(tmp_name)
    proc: subprocess.Popen[bytes] | None = None
    key = _state_key(paths)
    try:
        proc, port = _launch_vless_core(core, parsed, tmp_cfg)
        url = f"http://127.0.0.1:{port}"
        with _REGISTRY_LOCK:
            _TEMP_OVERRIDE[key] = url
        yield url, f"{active_name} via {core.kind}"
    finally:
        with _REGISTRY_LOCK:
            _TEMP_OVERRIDE.pop(key, None)
        _terminate_proc(proc)
        try:
            tmp_cfg.unlink(missing_ok=True)
        except OSError:
            pass
