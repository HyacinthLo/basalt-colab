"""Xray-core and sing-box binary discovery, config generation, opt-in installer, and process helpers."""
from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from basalt_colab.paths import IS_WIN, Paths, atomic_write_text
from basalt_colab.proxy_nodes.uri import (
    SINGBOX_UNSUPPORTED_TRANSPORTS,
    ParsedNode,
    ProxyNodeError,
    is_loopback_url,
)

NO_WINDOW = 0x08000000
CHILD_FLAGS = NO_WINDOW if IS_WIN else 0

_XRAY_RELEASES_LATEST_URL = "https://github.com/XTLS/Xray-core/releases/latest"
_XRAY_RELEASE_DOWNLOAD_BASE = "https://github.com/XTLS/Xray-core/releases/download"
_XRAY_TAG_RE = re.compile(r"/releases/tag/([^/?#]+)")
_XRAY_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_XRAY_DGST_SHA256_RE = re.compile(r"^\s*SHA(?:2-)?256\s*=\s*([0-9a-fA-F]{64})\s*$", re.M | re.I)
_XRAY_BARE_SHA256_RE = re.compile(r"^\s*([0-9a-fA-F]{64})(?:\s|$)", re.M)
_XRAY_VER_MAJOR_RE = re.compile(r"\bxray\s+v?(\d+)\.", re.I)
_XRAY_MAX_ZIP_BYTES = 128 << 20
_XRAY_MAX_BIN_BYTES = 256 << 20
_XRAY_INSTALL_TIMEOUT_S = 90.0

_CORE_VER_CACHE_LOCK = threading.Lock()
_CORE_VER_CACHE: dict[tuple[str, int, int], tuple[str | None, str]] = {}


@dataclass(frozen=True, slots=True)
class CoreInfo:
    available: bool
    kind: str | None  # "xray" | "sing-box" | None
    path: str
    version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "kind": self.kind,
            "path": self.path,
            "version": self.version,
        }


def _detect_core_kind_and_version(binary_path: str) -> tuple[str | None, str]:
    try:
        st = os.stat(binary_path)
    except OSError:
        return None, ""
    cache_key = (binary_path, st.st_mtime_ns, st.st_size)
    with _CORE_VER_CACHE_LOCK:
        cached = _CORE_VER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    name = Path(binary_path).name.lower()
    if name.endswith(".exe"):
        name = name[:-4]
    guessed: str | None = None
    if "sing-box" in name or "singbox" in name:
        guessed = "sing-box"
    elif "xray" in name:
        guessed = "xray"

    try:
        proc = subprocess.run(
            [binary_path, "version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5,
            creationflags=CHILD_FLAGS,
            check=False,
        )
        out = proc.stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.SubprocessError):
        return None, ""

    if proc.returncode != 0:
        return None, ""

    first_line = next((ln.strip() for ln in out.splitlines() if ln.strip()), "")
    low = out.lower()
    kind = guessed
    if "sing-box" in low:
        kind = "sing-box"
    elif "xray" in low:
        kind = "xray"
    res = (kind, first_line[:96])
    with _CORE_VER_CACHE_LOCK:
        if len(_CORE_VER_CACHE) > 32:
            _CORE_VER_CACHE.clear()
        _CORE_VER_CACHE[cache_key] = res
    return res


def _xray_release_asset(
    sys_platform: str | None = None,
    machine: str | None = None,
) -> tuple[str, str] | None:
    """Maps OS and CPU architecture to official XTLS/Xray-core archive and binary names."""
    plat = (sys_platform or sys.platform).lower()
    arch = (machine or platform.machine()).strip().lower()
    if arch in ("x86_64", "amd64", "x64"):
        norm_arch = "64"
    elif arch in ("aarch64", "arm64", "armv8", "armv8l"):
        norm_arch = "arm64-v8a"
    else:
        return None

    if plat.startswith("linux"):
        return (f"Xray-linux-{norm_arch}.zip", "xray")
    if plat == "darwin":
        return (f"Xray-macos-{norm_arch}.zip", "xray")
    if plat in ("win32", "cygwin", "msys"):
        return (f"Xray-windows-{norm_arch}.zip", "xray.exe")
    return None


def _parse_xray_dgst_sha256(text: str) -> str:
    m = _XRAY_DGST_SHA256_RE.search(text)
    if m:
        return m.group(1).lower()
    m2 = _XRAY_BARE_SHA256_RE.search(text)
    if m2:
        return m2.group(1).lower()
    raise ProxyNodeError("Failed to parse Xray SHA-256 checksum from official .dgst file")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> None:
        return None


class _NoHttpsDowngradeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Rejects non-HTTPS redirects (allowing http:// only when both origin and target are loopback)."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        new_scheme = urllib.parse.urlsplit(resolved).scheme.lower()
        allow_loopback_http = (
            new_scheme == "http" and is_loopback_url(req.full_url) and is_loopback_url(resolved)
        )
        if new_scheme != "https" and not allow_loopback_http:
            raise ProxyNodeError(f"Refusing redirect to insecure URL ({new_scheme}://)")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _xray_urlopen(
    req: urllib.request.Request,
    *,
    timeout: float,
    proxy_url: str | None = None,
) -> Any:
    handlers: list[Any] = [_NoHttpsDowngradeRedirectHandler()]
    if proxy_url:
        handlers.append(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = urllib.request.build_opener(*handlers)
    return opener.open(req, timeout=timeout)


def _resolve_latest_xray_tag(timeout: float = 15.0, *, proxy_url: str | None = None) -> str:
    """Resolves the latest stable Xray-core tag via GitHub /releases/latest redirect (no API quota)."""
    pinned = os.environ.get("BASALT_COLAB_XRAY_VERSION", "").strip()
    if pinned:
        if not _XRAY_SAFE_TAG_RE.match(pinned):
            raise ProxyNodeError(f"Invalid BASALT_COLAB_XRAY_VERSION: {pinned!r}")
        return pinned

    req = urllib.request.Request(
        _XRAY_RELEASES_LATEST_URL,
        method="HEAD",
        headers={"User-Agent": "basalt-colab/1.0"},
    )
    no_redir_handlers: list[Any] = [_NoRedirectHandler()]
    if proxy_url:
        no_redir_handlers.append(urllib.request.ProxyHandler({"http": proxy_url, "https": proxy_url}))
    opener = urllib.request.build_opener(*no_redir_handlers)
    location = ""
    try:
        with opener.open(req, timeout=timeout) as resp:
            location = str(resp.headers.get("Location") or resp.geturl() or "")
    except urllib.error.HTTPError as exc:
        if exc.code in (301, 302, 303, 307, 308):
            location = str(exc.headers.get("Location") or "")
        else:
            raise ProxyNodeError(f"Failed to resolve latest Xray release tag (HTTP {exc.code})") from exc
    except Exception as exc:
        raise ProxyNodeError(f"Failed to resolve latest Xray release tag: {exc}") from exc

    m = _XRAY_TAG_RE.search(location)
    if not m:
        # Fallback: follow redirects directly in case a proxy rewrote the initial response
        req_follow = urllib.request.Request(
            _XRAY_RELEASES_LATEST_URL,
            method="HEAD",
            headers={"User-Agent": "basalt-colab/1.0"},
        )
        try:
            ctx = (
                _xray_urlopen(req_follow, timeout=timeout, proxy_url=proxy_url)
                if proxy_url
                else _xray_urlopen(req_follow, timeout=timeout)
            )
            with ctx as resp:
                m = _XRAY_TAG_RE.search(str(resp.geturl() or ""))
        except ProxyNodeError:
            raise
        except Exception as exc:
            raise ProxyNodeError(f"Failed to parse latest Xray release tag: {exc}") from exc
    if not m:
        raise ProxyNodeError("Failed to parse latest Xray release tag from GitHub Releases")
    tag = m.group(1).strip()
    if not _XRAY_SAFE_TAG_RE.match(tag):
        raise ProxyNodeError(f"Unexpected Xray release tag format: {tag!r}")
    return tag


def install_latest_xray(
    paths: Paths,
    *,
    logger: Any | None = None,
    timeout: float = _XRAY_INSTALL_TIMEOUT_S,
    proxy_url: str | None = None,
) -> CoreInfo:
    """Downloads, SHA-256 verifies, and atomically installs the latest stable Xray-core into state/bin."""
    asset_pair = _xray_release_asset()
    if asset_pair is None:
        raise ProxyNodeError(
            f"Automatic Xray download is not supported on this platform ({sys.platform}/{platform.machine()})"
        )
    asset_name, bin_name = asset_pair

    deadline = time.monotonic() + max(15.0, float(timeout))

    def _remaining(cap: float) -> float:
        rem = deadline - time.monotonic()
        if rem <= 0.5:
            raise ProxyNodeError("Timed out while downloading Xray-core")
        return min(cap, rem)

    tag = (
        _resolve_latest_xray_tag(timeout=_remaining(20.0), proxy_url=proxy_url)
        if proxy_url
        else _resolve_latest_xray_tag(timeout=_remaining(20.0))
    )
    mirror = os.environ.get("BASALT_COLAB_XRAY_MIRROR", "").strip().rstrip("/")
    if mirror:
        scheme = urllib.parse.urlsplit(mirror).scheme.lower()
        if scheme != "https" and not (scheme == "http" and is_loopback_url(mirror)):
            raise ProxyNodeError("BASALT_COLAB_XRAY_MIRROR must use an https:// URL")
    base_url = f"{mirror}/{tag}" if mirror else f"{_XRAY_RELEASE_DOWNLOAD_BASE}/{tag}"
    dgst_url = f"{base_url}/{asset_name}.dgst"
    zip_url = f"{base_url}/{asset_name}"

    if logger is not None:
        try:
            logger.log(f"proxy core: downloading latest stable Xray-core {tag} ({asset_name})...", echo=False)
        except Exception:
            pass

    try:
        req_dgst = urllib.request.Request(dgst_url, headers={"User-Agent": "basalt-colab/1.0"})
        dgst_ctx = (
            _xray_urlopen(req_dgst, timeout=_remaining(20.0), proxy_url=proxy_url)
            if proxy_url
            else _xray_urlopen(req_dgst, timeout=_remaining(20.0))
        )
        with dgst_ctx as resp:
            dgst_text = resp.read(16384).decode("utf-8", "replace")
    except ProxyNodeError:
        raise
    except Exception as exc:
        raise ProxyNodeError(f"Failed to download Xray checksum file ({tag}): {exc}") from exc
    expected_sha = _parse_xray_dgst_sha256(dgst_text)

    bin_dir = paths.state_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    target_bin = bin_dir / bin_name
    tmp_zip = bin_dir / f".xray-dl-{os.getpid()}-{threading.get_ident()}.zip"
    tmp_bin = bin_dir / f".xray-tmp-{os.getpid()}-{threading.get_ident()}{'.exe' if IS_WIN else ''}"

    try:
        hasher = hashlib.sha256()
        total = 0
        req_zip = urllib.request.Request(zip_url, headers={"User-Agent": "basalt-colab/1.0"})
        zip_ctx = (
            _xray_urlopen(req_zip, timeout=_remaining(timeout), proxy_url=proxy_url)
            if proxy_url
            else _xray_urlopen(req_zip, timeout=_remaining(timeout))
        )
        with zip_ctx as resp, open(tmp_zip, "wb") as out_f:
            while True:
                chunk = resp.read(131072)
                if not chunk:
                    break
                total += len(chunk)
                if total > _XRAY_MAX_ZIP_BYTES:
                    raise ProxyNodeError("Xray archive exceeds safety size limit")
                if time.monotonic() > deadline:
                    raise ProxyNodeError("Timed out while downloading Xray archive")
                hasher.update(chunk)
                out_f.write(chunk)

        actual_sha = hasher.hexdigest().lower()
        if not hmac.compare_digest(actual_sha, expected_sha):
            raise ProxyNodeError(f"Xray {tag} SHA-256 checksum mismatch")

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            member = next(
                (
                    info
                    for info in zf.infolist()
                    if not info.is_dir() and Path(info.filename).name.lower() == bin_name.lower()
                ),
                None,
            )
            if member is None:
                raise ProxyNodeError(f"Executable {bin_name} not found inside Xray archive")
            if member.file_size > _XRAY_MAX_BIN_BYTES:
                raise ProxyNodeError("Extracted Xray binary exceeds safety size limit")
            extracted = 0
            with zf.open(member, "r") as src, open(tmp_bin, "wb") as dst:
                while True:
                    buf = src.read(131072)
                    if not buf:
                        break
                    extracted += len(buf)
                    if extracted > _XRAY_MAX_BIN_BYTES:
                        raise ProxyNodeError("Extracted Xray binary exceeds safety size limit")
                    dst.write(buf)

        if not IS_WIN:
            os.chmod(tmp_bin, 0o755)
        kind, ver = _detect_core_kind_and_version(str(tmp_bin))
        if kind != "xray":
            raise ProxyNodeError("Downloaded Xray binary failed verification (could not run 'version')")

        os.replace(tmp_bin, target_bin)
        if not IS_WIN:
            os.chmod(target_bin, 0o755)
        if logger is not None:
            try:
                logger.log(f"proxy core: installed {ver or f'xray {tag}'} -> {target_bin}", echo=False)
            except Exception:
                pass
        return CoreInfo(True, "xray", str(target_bin), ver or f"Xray {tag}")
    except ProxyNodeError:
        raise
    except Exception as exc:
        raise ProxyNodeError(f"Failed to install Xray {tag}: {exc}") from exc
    finally:
        for p in (tmp_zip, tmp_bin):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def find_proxy_core(paths: Paths | None = None) -> CoreInfo:
    """Finds an installed ``xray`` (preferred for full VLESS support) or ``sing-box`` binary."""
    override = os.environ.get("BASALT_COLAB_PROXY_BIN", "").strip()
    if override:
        p = Path(override).expanduser()
        if p.is_file():
            kind, ver = _detect_core_kind_and_version(str(p))
            if kind in ("xray", "sing-box"):
                return CoreInfo(True, kind, str(p), ver or kind)
        found_ov = shutil.which(override)
        if found_ov:
            kind, ver = _detect_core_kind_and_version(found_ov)
            if kind in ("xray", "sing-box"):
                return CoreInfo(True, kind, found_ov, ver or kind)

    exe_suffix = ".exe" if IS_WIN else ""
    candidates: list[tuple[str, Path]] = []
    if paths is not None:
        candidates.append(("xray", paths.state_dir / "bin" / f"xray{exe_suffix}"))
        candidates.append(("sing-box", paths.state_dir / "bin" / f"sing-box{exe_suffix}"))

    for _, cand in candidates:
        if cand.is_file():
            kind, ver = _detect_core_kind_and_version(str(cand))
            if kind in ("xray", "sing-box"):
                return CoreInfo(True, kind, str(cand), ver or kind)

    for cmd_name in ("xray", "sing-box"):
        found = shutil.which(cmd_name)
        if found:
            kind, ver = _detect_core_kind_and_version(found)
            if kind in ("xray", "sing-box"):
                return CoreInfo(True, kind, found, ver or kind)

    return CoreInfo(False, None, "", "")


def _xray_uses_flat_vless_settings(xray_version: str) -> bool:
    """Xray 26+ (removed in v26.12.22) requires flat VLESS outbound settings instead of settings.vnext."""
    m = _XRAY_VER_MAJOR_RE.search(xray_version or "")
    if m and int(m.group(1)) < 26:
        return False
    return True


def build_xray_config(node: ParsedNode, listen_port: int, *, xray_version: str = "") -> dict[str, Any]:
    """Builds a minimal loopback-only Xray-core JSON config for a VLESS outbound."""
    if node.kind != "vless":
        raise ProxyNodeError("build_xray_config only accepts VLESS nodes")

    use_flat = _xray_uses_flat_vless_settings(xray_version)
    user: dict[str, Any] = {
        "id": node.uuid,
        "encryption": node.encryption or "none",
    }
    if node.flow:
        user["flow"] = node.flow

    stream: dict[str, Any] = {
        "network": (
            "xhttp"
            if node.transport == "splithttp"
            else ("http" if node.transport == "h2" else node.transport)
        ),
        "security": node.security,
    }
    if node.security == "reality":
        stream["realitySettings"] = {
            "serverName": node.sni,
            "fingerprint": node.fp or "chrome",
            "publicKey": node.pbk,
            "shortId": node.sid,
            "spiderX": node.spx,
        }
    elif node.security == "tls":
        tls_cfg: dict[str, Any] = {
            "serverName": node.sni or node.host,
        }
        if use_flat:
            if node.allow_insecure:
                raise ProxyNodeError(
                    "Xray 26+ removed TLS allowInsecure; use a valid certificate or switch to sing-box / Xray <26"
                )
        else:
            tls_cfg["allowInsecure"] = bool(node.allow_insecure)
        if node.fp:
            tls_cfg["fingerprint"] = node.fp
        if node.alpn:
            tls_cfg["alpn"] = list(node.alpn)
        stream["tlsSettings"] = tls_cfg

    if node.transport == "ws":
        ws_cfg: dict[str, Any] = {"path": node.path or "/"}
        if node.ws_host:
            if use_flat:
                ws_cfg["host"] = node.ws_host
            else:
                ws_cfg["headers"] = {"Host": node.ws_host}
        stream["wsSettings"] = ws_cfg
    elif node.transport == "grpc":
        stream["grpcSettings"] = {
            "serviceName": node.service_name or node.path.lstrip("/"),
            "multiMode": node.mode.lower() == "multi",
        }
    elif node.transport == "httpupgrade":
        hu_cfg: dict[str, Any] = {"path": node.path or "/"}
        if node.ws_host:
            hu_cfg["host"] = node.ws_host
        stream["httpupgradeSettings"] = hu_cfg
    elif node.transport in ("xhttp", "splithttp"):
        xh_cfg: dict[str, Any] = {"path": node.path or "/"}
        if node.ws_host:
            xh_cfg["host"] = node.ws_host
        if node.mode:
            xh_cfg["mode"] = node.mode
        stream["xhttpSettings"] = xh_cfg
    elif node.transport in ("http", "h2"):
        h2_cfg: dict[str, Any] = {"path": node.path or "/"}
        if node.ws_host:
            h2_cfg["host"] = [node.ws_host]
        stream["httpSettings"] = h2_cfg

    if use_flat:
        vless_settings: dict[str, Any] = {
            "address": node.host,
            "port": int(node.port),
            **user,
        }
    else:
        vless_settings = {
            "vnext": [
                {
                    "address": node.host,
                    "port": int(node.port),
                    "users": [user],
                }
            ]
        }

    return {
        "log": {"loglevel": "warning"},
        "inbounds": [
            {
                "tag": "http-in",
                "listen": "127.0.0.1",
                "port": int(listen_port),
                "protocol": "http",
                "settings": {"allowTransparent": False},
            }
        ],
        "outbounds": [
            {
                "tag": "proxy",
                "protocol": "vless",
                "settings": vless_settings,
                "streamSettings": stream,
            }
        ],
    }


def build_singbox_config(node: ParsedNode, listen_port: int) -> dict[str, Any]:
    """Builds a minimal loopback-only sing-box 1.11+/1.12+ JSON config for a VLESS outbound."""
    if node.kind != "vless":
        raise ProxyNodeError("build_singbox_config only accepts VLESS nodes")
    if node.transport in SINGBOX_UNSUPPORTED_TRANSPORTS:
        raise ProxyNodeError(
            f"Active proxy core sing-box does not support VLESS {node.transport} transport; "
            "use Xray-core or switch to a tcp/ws/grpc/httpupgrade node"
        )

    outbound: dict[str, Any] = {
        "type": "vless",
        "tag": "proxy",
        "server": node.host,
        "server_port": int(node.port),
        "uuid": node.uuid,
    }
    if node.flow and node.transport == "tcp":
        outbound["flow"] = node.flow

    if node.security in ("tls", "reality"):
        tls_obj: dict[str, Any] = {
            "enabled": True,
            "server_name": node.sni or node.host,
        }
        if node.allow_insecure:
            tls_obj["insecure"] = True
        if node.alpn:
            tls_obj["alpn"] = list(node.alpn)
        if node.fp or node.security == "reality":
            tls_obj["utls"] = {
                "enabled": True,
                "fingerprint": node.fp or "chrome",
            }
        if node.security == "reality":
            reality_obj: dict[str, Any] = {
                "enabled": True,
                "public_key": node.pbk,
            }
            if node.sid:
                reality_obj["short_id"] = node.sid
            tls_obj["reality"] = reality_obj
        outbound["tls"] = tls_obj

    if node.transport == "ws":
        tr: dict[str, Any] = {"type": "ws", "path": node.path or "/"}
        if node.ws_host:
            tr["headers"] = {"Host": node.ws_host}
        outbound["transport"] = tr
    elif node.transport == "grpc":
        outbound["transport"] = {
            "type": "grpc",
            "service_name": node.service_name or node.path.lstrip("/"),
        }
    elif node.transport == "httpupgrade":
        tr_hu: dict[str, Any] = {"type": "httpupgrade", "path": node.path or "/"}
        if node.ws_host:
            tr_hu["host"] = node.ws_host
        outbound["transport"] = tr_hu
    elif node.transport in ("http", "h2"):
        tr_h2: dict[str, Any] = {"type": "http", "path": node.path or "/"}
        if node.ws_host:
            tr_h2["host"] = [node.ws_host]
        outbound["transport"] = tr_h2

    return {
        "log": {"level": "warn"},
        "inbounds": [
            {
                "type": "http",
                "tag": "http-in",
                "listen": "127.0.0.1",
                "listen_port": int(listen_port),
            }
        ],
        "outbounds": [outbound],
        "route": {"final": "proxy"},
    }


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", mode=0o600)


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_tcp_ready(port: int, proc: subprocess.Popen[bytes], timeout_s: float = 4.5) -> tuple[bool, str]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            out = ""
            try:
                if proc.stdout is not None:
                    out = proc.stdout.read().decode("utf-8", "replace").strip()
            except OSError:
                pass
            tail = " | ".join(ln.strip() for ln in out.splitlines()[-4:] if ln.strip())
            return False, f"Proxy core exited prematurely (code={rc}){f': {tail}' if tail else ''}"
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                return True, ""
        except OSError:
            time.sleep(0.08)
    return False, f"Proxy core did not start listening on 127.0.0.1:{port} within {timeout_s:.1f}s"


def _terminate_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            if IS_WIN:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=CHILD_FLAGS,
                    timeout=10,
                    check=False,
                )
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        if proc.stdout is not None:
            proc.stdout.close()
    except OSError:
        pass


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if IS_WIN:
        try:
            r = subprocess.run(
                ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=CHILD_FLAGS,
                timeout=5,
                check=False,
            )
            text = r.stdout.decode("utf-8", "replace")
            pid_str = str(pid)
            for row in csv.reader(io.StringIO(text)):
                if len(row) >= 2 and row[1].strip() == pid_str:
                    return True
            return False
        except (OSError, subprocess.SubprocessError):
            return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _launch_vless_core(core: CoreInfo, parsed: ParsedNode, cfg_path: Path) -> tuple[subprocess.Popen[bytes], int]:
    if not core.available or core.kind not in ("xray", "sing-box"):
        raise ProxyNodeError(
            "Neither xray nor sing-box was found; install Xray-core or place xray/sing-box "
            "in PATH or state/bin (or use an http:// proxy node)"
        )
    port = _pick_free_loopback_port()
    cfg_obj = (
        build_xray_config(parsed, port, xray_version=core.version)
        if core.kind == "xray"
        else build_singbox_config(parsed, port)
    )
    _atomic_write_json(cfg_path, cfg_obj)
    cmd = [core.path, "run", "-c", str(cfg_path)]
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            creationflags=CHILD_FLAGS,
            start_new_session=not IS_WIN,
        )
    except OSError as exc:
        raise ProxyNodeError(f"Failed to launch {core.kind}: {exc}") from exc
    ok, err = _wait_tcp_ready(port, proc)
    if not ok:
        _terminate_proc(proc)
        raise ProxyNodeError(err)
    return proc, port
