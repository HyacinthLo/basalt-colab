"""Colab Remote MCP client and native google-colab-cli handover bridge (zero third-party deps).

Allocates Google Colab G4 runtimes via the official Colab Remote MCP JSON-RPC endpoint
(https://colaboratory.googleapis.com/mcp) reusing google-colab-cli's existing OAuth2
credentials, then registers the allocated runtime directly into google-colab-cli's
SessionState store so upload, exec, SSH tunnel, and stop run natively via `colab`.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from basalt_colab.colab import (
    CHILD_FLAGS,
    Logger,
    colab_cmd,
    colab_env,
    is_loopback_url,
    resolve_control_proxy,
    run_cmd,
    split_cmd,
)
from basalt_colab.config import Config
from basalt_colab.paths import IS_WIN, Paths, atomic_write_bytes

DEFAULT_MCP_URL = "https://colaboratory.googleapis.com/mcp"
DEFAULT_CRM_URL = "https://cloudresourcemanager.googleapis.com/v1/projects?filter=lifecycleState:ACTIVE"
TOKEN_REFRESH_MARGIN_S = 300.0
BRIDGE_TIMEOUT_S = 45.0


class McpError(RuntimeError):
    """Base error for Colab Remote MCP operations."""


class McpUnavailableError(McpError):
    """Raised when MCP prerequisites (colab Python env, quota project, API access) are unavailable."""


class McpAuthError(McpError):
    """Raised when Colab OAuth credentials are missing or rejected."""


class McpErrorKind(StrEnum):
    OK = "ok"
    CAPACITY = "capacity"
    DEADLINE = "deadline"
    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    UNAVAILABLE_BACKEND = "unavailable_backend"
    PERMANENT = "permanent"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class McpCallResult:
    http_status: int
    is_error: bool
    structured: dict[str, Any] = field(default_factory=dict)
    text: str = ""
    raw_body: dict[str, Any] = field(default_factory=dict)
    elapsed_s: float = 0.0


def mcp_url() -> str:
    return os.environ.get("BASALT_COLAB_MCP_URL", "").strip() or DEFAULT_MCP_URL


def crm_url() -> str:
    return os.environ.get("BASALT_COLAB_CRM_URL", "").strip() or DEFAULT_CRM_URL


def load_mcp_state(paths: Paths) -> dict[str, Any]:
    try:
        raw = json.loads(paths.mcp_state_file.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def save_mcp_state(paths: Paths, data: dict[str, Any]) -> None:
    paths.ensure_dirs()
    clean = {k: v for k, v in data.items() if k in ("quota_project", "updated_ts")}
    payload = (json.dumps(clean, indent=2) + "\n").encode("utf-8")
    try:
        atomic_write_bytes(paths.mcp_state_file, payload, mode=0o600)
    except OSError:
        pass


def _is_python_name(name: str) -> bool:
    low = name.lower()
    if low.endswith(".exe"):
        low = low[:-4]
    return bool(re.match(r"^python(\d+(\.\d+)*)?$", low))


def _python_from_script(path: Path) -> str | None:
    try:
        head = path.read_bytes()[:4096]
    except OSError:
        return None
    if not head.startswith(b"#!"):
        return None
    lines = head.decode("utf-8", "replace").splitlines()
    if not lines:
        return None
    shebang = lines[0][2:].strip()
    shebang_unquoted = shebang.strip('"').strip("'")
    if _is_python_name(os.path.basename(shebang_unquoted)) and os.path.exists(shebang_unquoted):
        return shebang_unquoted
    try:
        tokens = shlex.split(shebang, posix=not IS_WIN)
    except ValueError:
        tokens = shebang.split()
    if not tokens:
        return None
    first = tokens[0].strip('"').strip("'")
    if os.path.basename(first) == "env":
        for tok in tokens[1:]:
            tok = tok.strip('"').strip("'")
            if tok.startswith("-") or "=" in tok:
                continue
            if _is_python_name(os.path.basename(tok)):
                return shutil.which(tok)
            break
    elif _is_python_name(os.path.basename(first)) and os.path.exists(first):
        return first
    # pip / uv POSIX wrapper for paths containing spaces: #!/bin/sh\n'''exec' '/path/python' "$0" "$@"
    for ln in lines[1:6]:
        m = re.search(r"exec['\"]?\s+['\"]([^'\"]+python[^'\"]*)['\"]", ln, re.I)
        if m and os.path.exists(m.group(1)):
            return m.group(1)
    return None


def _python_from_windows_exe(path: Path) -> str | None:
    sibling = path.parent / "python.exe"
    if sibling.is_file():
        return str(sibling)
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            if size > 65536:
                f.seek(size - 65536)
            tail = f.read()
        for m in re.finditer(rb"#!([^\r\n\x00]{3,260}?python[0-9.]*\.exe)", tail, re.I):
            cand = m.group(1).decode("utf-8", "replace").strip().strip('"')
            if os.path.isfile(cand):
                return cand
    except OSError:
        pass
    return None


def _known_tool_pythons() -> list[Path]:
    home = Path.home()
    cands: list[Path] = []
    if IS_WIN:
        local = Path(os.environ.get("LOCALAPPDATA") or (home / "AppData" / "Local"))
        appdata = Path(os.environ.get("APPDATA") or (home / "AppData" / "Roaming"))
        cands.extend([
            local / "uv" / "tools" / "google-colab-cli" / "Scripts" / "python.exe",
            appdata / "uv" / "tools" / "google-colab-cli" / "Scripts" / "python.exe",
            home / "pipx" / "venvs" / "google-colab-cli" / "Scripts" / "python.exe",
            local / "pipx" / "venvs" / "google-colab-cli" / "Scripts" / "python.exe",
        ])
    else:
        xdg_data = Path(os.environ.get("XDG_DATA_HOME") or (home / ".local" / "share"))
        cands.extend([
            xdg_data / "uv" / "tools" / "google-colab-cli" / "bin" / "python3",
            xdg_data / "uv" / "tools" / "google-colab-cli" / "bin" / "python",
            home / ".local" / "pipx" / "venvs" / "google-colab-cli" / "bin" / "python3",
            home / ".local" / "pipx" / "venvs" / "google-colab-cli" / "bin" / "python",
        ])
    return cands


def find_colab_python(colab_exe: str | None = None) -> str | None:
    """Locates the Python interpreter that owns the installed `google-colab-cli` package.

    Returns None when `BASALT_COLAB_CLI` points to a non-`colab` script (such as offline
    test fakes) or when the resolved `colab` executable does not exist on disk.
    """
    explicit_py = os.environ.get("BASALT_COLAB_MCP_PYTHON", "").strip()
    if explicit_py:
        return explicit_py

    env_cli = os.environ.get("BASALT_COLAB_CLI") or os.environ.get("LLM_COLAB")
    if colab_exe is not None:
        target = colab_exe
    elif env_cli:
        parts = split_cmd(env_cli)
        if not parts:
            return None
        if Path(parts[0]).stem.lower() != "colab":
            return None
        target = parts[0]
    else:
        target = colab_cmd()[0]

    resolved = target if os.path.exists(target) else shutil.which(target)
    if not resolved or not os.path.exists(resolved):
        return None

    path = Path(resolved)
    # Handle pyenv shims (bash scripts under .../shims/colab) before inspecting shebang.
    try:
        head_bytes = path.read_bytes()[:512]
    except OSError:
        head_bytes = b""
    if ("shims" in path.parts or b"pyenv" in head_bytes) and shutil.which("pyenv"):
        rc, out = run_cmd(["pyenv", "which", "colab"], 5)
        cand = out.strip().splitlines()[0].strip() if rc == 0 and out.strip() else ""
        if cand and os.path.exists(cand):
            path = Path(cand)

    try:
        real_path = path.resolve()
    except OSError:
        real_path = path

    if IS_WIN or real_path.suffix.lower() == ".exe":
        py = _python_from_windows_exe(real_path)
        if py:
            return py

    py = _python_from_script(real_path)
    if py:
        return py

    if not IS_WIN:
        sib = real_path.parent / "python3"
        if sib.is_file():
            return str(sib)

    for cand_path in _known_tool_pythons():
        if cand_path.is_file():
            return str(cand_path)

    if not env_cli and importlib.util.find_spec("colab_cli") is not None:
        return sys.executable
    return None


def extract_structured(resp_json: dict[str, Any]) -> tuple[bool, dict[str, Any], str]:
    """Extracts (is_error, structured_dict, text_summary) from a Colab Remote MCP JSON-RPC reply."""
    if "error" in resp_json:
        err = resp_json["error"]
        if isinstance(err, dict):
            return True, {}, f"JSONRPC error {err.get('code')}: {err.get('message', '')}"
        return True, {}, f"JSONRPC error: {err}"
    res = resp_json.get("result")
    if not isinstance(res, dict):
        raw_txt = str(resp_json.get("raw_text") or "")
        return bool(resp_json.get("raw_status", 200) != 200), {}, raw_txt
    is_err = bool(res.get("isError", False))
    sc = res.get("structuredContent")
    content = res.get("content") or []
    txt = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict)).strip()
    if isinstance(sc, dict):
        return is_err, sc, txt
    if txt.startswith("{"):
        try:
            parsed = json.loads(txt)
            if isinstance(parsed, dict):
                return is_err, parsed, txt
        except ValueError:
            pass
    return is_err, {}, txt


def classify_mcp_error(res: McpCallResult) -> McpErrorKind:
    """Classifies a Colab Remote MCP `create_runtime` response for retry/fallback policy.

    Crucial distinction from legacy `colab new`:
    - MCP `FAILED_PRECONDITION` (`Precondition check failed.`) means regional G4 capacity is full
      (normal capacity retry pacing, NOT a 3-7 min anti-abuse rate-limit cooldown).
    - MCP `DEADLINE_EXCEEDED` requires reusing the identical `requestId` plus `list_runtimes` reconciliation.
    - MCP `RESOURCE_EXHAUSTED` / HTTP 429 triggers the escalating 3-7 min cooldown.
    - HTTP 403 / `PERMISSION_DENIED` / `SERVICE_DISABLED` / `USER_PROJECT_DENIED` signals an
      inaccessible quota project or disabled MCP API (falls back to `colab new` in `auto` mode).
    """
    if res.http_status == 200 and not res.is_error:
        return McpErrorKind.OK
    up = res.text.upper()
    if (
        res.http_status == 407
        or "CONTROL_PROXY UNREACHABLE" in up
        or "TUNNEL CONNECTION FAILED" in up
        or "PROXY AUTHENTICATION REQUIRED" in up
    ):
        return McpErrorKind.PERMANENT
    if res.http_status == 429 or "RESOURCE_EXHAUSTED" in up or "RATE LIMIT" in up or "TOO MANY REQUESTS" in up:
        return McpErrorKind.RATE_LIMIT
    if "DEADLINE_EXCEEDED" in up or "TIMED OUT" in up or "TIMEOUT" in up:
        return McpErrorKind.DEADLINE
    if res.http_status == 401 or "UNAUTHENTICATED" in up:
        return McpErrorKind.AUTH
    if "FAILED_PRECONDITION" in up or "PRECONDITION CHECK FAILED" in up or res.http_status == 503 or "UNAVAILABLE" in up:
        return McpErrorKind.CAPACITY
    if (
        res.http_status == 403
        or "PERMISSION_DENIED" in up
        or "SERVICE_DISABLED" in up
        or "USER_PROJECT_DENIED" in up
    ):
        if any(k in up for k in ("COMPUTE UNIT", "INSUFFICIENT", "NO COMPUTE", "SUBSCRIPTION", "QUOTA EXCEEDED")):
            return McpErrorKind.PERMANENT
        return McpErrorKind.UNAVAILABLE_BACKEND
    if (
        res.http_status == 400
        or "INVALID_ARGUMENT" in up
        or "REJECTED ACCELERATOR" in up
        or "INSUFFICIENT" in up
        or "NO COMPUTE UNIT" in up
    ):
        return McpErrorKind.PERMANENT
    if res.http_status == 0 or res.http_status >= 500:
        return McpErrorKind.UNCERTAIN
    if 400 <= res.http_status < 500:
        return McpErrorKind.PERMANENT
    return McpErrorKind.UNCERTAIN


_BRIDGE_SCRIPT = r"""
import builtins, json, sys, time
from datetime import datetime

_real_stdout = sys.stdout
sys.stdout = sys.stderr

def _no_input(*_a, **_kw):
    raise RuntimeError("not_logged_in")

builtins.input = _no_input

def _emit(obj):
    _real_stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    _real_stdout.flush()

try:
    req = json.loads(sys.stdin.read() or "{}")
    action = req.get("action", "")

    if action == "get_token":
        import colab_cli.auth as cauth
        force = bool(req.get("force_refresh", False))
        # Pre-check stored OAuth token to avoid interactive browser prompt when logged out.
        has_token = False
        if hasattr(cauth, "_get_token_from_keyring"):
            try:
                has_token = bool(cauth._get_token_from_keyring())
            except Exception:
                has_token = False
        if not has_token:
            import os
            for attr in ("LEGACY_TOKEN_PATH", "TOKEN_PATH"):
                p = getattr(cauth, attr, "")
                if p and os.path.exists(p):
                    has_token = True
                    break
        if not has_token:
            _emit({"ok": False, "error": "not_logged_in"})
            raise SystemExit(0)

        provider_cls = getattr(cauth, "AuthProvider", None)
        if provider_cls is not None:
            sess = cauth.get_credentials(provider=provider_cls.OAUTH2)
        else:
            sess = cauth.get_credentials()
        creds = getattr(sess, "credentials", sess)
        if force or not getattr(creds, "valid", False) or not getattr(creds, "token", None):
            from google.auth.transport.requests import Request
            creds.refresh(Request())
            if hasattr(cauth, "_save_token_to_keyring") and hasattr(creds, "to_json"):
                try:
                    cauth._save_token_to_keyring(creds.to_json())
                except Exception:
                    pass
        tok = getattr(creds, "token", None) or ""
        if not tok:
            _emit({"ok": False, "error": "empty_token"})
            raise SystemExit(0)
        exp = getattr(creds, "expiry", None)
        exp_iso = exp.isoformat() if exp is not None else ""
        _emit({"ok": True, "token": tok, "expiry": exp_iso})

    elif action == "register_session":
        from colab_cli.common import state
        from colab_cli.state import SessionState

        session_name = str(req["session_name"])
        rt = req.get("runtime") or {}
        accelerator = str(req.get("accelerator") or "G4")
        shape = str(req.get("shape") or "SHAPE_STANDARD")
        baseline_eps = set(req.get("baseline_endpoints") or [])

        rt_name = str(rt.get("name") or "")
        rt_id = rt_name.split("/")[-1] if rt_name else ""
        conn = rt.get("connectionInfo") or {}
        url = str(conn.get("url") or "")
        tok = str(conn.get("token") or "")
        exp_s = str(conn.get("expireTime") or "")
        if not url or not tok:
            _emit({"ok": False, "error": f"MCP runtime missing connectionInfo url/token (name={rt_name})"})
            raise SystemExit(0)

        endpoint = rt_id
        reconciled = False
        for attempt_i in range(3):
            try:
                assignments = state.client.list_assignments()
                for a in assignments:
                    a_url = getattr(getattr(a, "runtime_proxy_info", None), "url", "")
                    a_ep = getattr(a, "endpoint", "")
                    if a_url and a_url == url and a_ep:
                        endpoint = a_ep
                        reconciled = True
                        break
                if not reconciled:
                    new_assigns = [
                        a for a in assignments
                        if getattr(a, "endpoint", "") and getattr(a, "endpoint", "") not in baseline_eps
                    ]
                    if len(new_assigns) == 1:
                        endpoint = new_assigns[0].endpoint
                        reconciled = True
                if reconciled:
                    break
            except Exception:
                pass
            if attempt_i < 2:
                time.sleep(1.0)

        exp_dt = None
        if exp_s:
            try:
                exp_dt = datetime.fromisoformat(exp_s.replace("Z", "+00:00"))
            except Exception:
                exp_dt = None

        machine_shape = "HIGH_RAM" if shape == "SHAPE_HIGHMEM" else "STANDARD"
        s = SessionState(
            name=session_name,
            token=tok,
            url=url,
            endpoint=endpoint,
            token_expires_at=exp_dt,
            variant="GPU",
            accelerator=accelerator,
            machine_shape=machine_shape,
        )
        state.store.add(s)
        try:
            state.history.log_event(
                session_name,
                "session_created",
                {
                    "source": "colab_mcp",
                    "runtime_name": rt_name,
                    "endpoint": endpoint,
                    "variant": "GPU",
                    "accelerator": accelerator,
                    "machine_shape": machine_shape,
                },
            )
        except Exception:
            pass
        _emit({
            "ok": True,
            "runtime_name": rt_name,
            "endpoint": endpoint,
            "session": session_name,
            "url": url,
            "expire_time": exp_s,
            "reconciled": reconciled,
        })

    elif action == "refresh_session_token":
        from colab_cli.common import state

        session_name = str(req["session_name"])
        conn = req.get("connection_info") or {}
        tok = str(conn.get("token") or "")
        url = str(conn.get("url") or "")
        exp_s = str(conn.get("expireTime") or "")
        s = state.store.get(session_name)
        if not s or not tok:
            _emit({"ok": True, "updated": False})
            raise SystemExit(0)
        s.token = tok
        if url:
            s.url = url
        if exp_s:
            try:
                s.token_expires_at = datetime.fromisoformat(exp_s.replace("Z", "+00:00"))
            except Exception:
                pass
        state.store.add(s)
        _emit({"ok": True, "updated": True, "expire_time": exp_s})

    else:
        _emit({"ok": False, "error": f"unknown action: {action}"})
except BaseException as exc:
    _emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
"""


class ColabCliBridge:
    """Safe cross-environment bridge into google-colab-cli's auth & SessionState store.

    Invokes `colab`'s own Python interpreter via stdin/stdout JSON pipes (using `colab_env()`
    for the Linux headless keyring shim) so `basalt-colab` stays zero-dependency and works
    even when `google-colab-cli` lives in an isolated `uv tool` / `pipx` Python 3.12 venv.
    """

    def __init__(
        self,
        python_exe: str | None = None,
        *,
        get_token_fn: Callable[[bool], tuple[str, float | None]] | None = None,
        register_fn: Callable[[str, dict[str, Any], str, str, list[str]], dict[str, Any]] | None = None,
        refresh_fn: Callable[[str, dict[str, Any]], bool] | None = None,
    ) -> None:
        self.python_exe = python_exe
        self._get_token_fn = get_token_fn
        self._register_fn = register_fn
        self._refresh_fn = refresh_fn

    def _run_bridge(self, payload: dict[str, Any], timeout: float = BRIDGE_TIMEOUT_S) -> dict[str, Any]:
        if not self.python_exe:
            raise McpUnavailableError("google-colab-cli Python interpreter not found")
        try:
            p = subprocess.Popen(
                [self.python_exe, "-c", _BRIDGE_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=colab_env(),
                creationflags=CHILD_FLAGS,
                start_new_session=not IS_WIN,
            )
        except OSError as exc:
            raise McpUnavailableError(f"cannot launch colab Python bridge ({self.python_exe}): {exc}") from exc
        try:
            raw_out, raw_err = p.communicate(json.dumps(payload).encode("utf-8"), timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            try:
                p.kill()
                p.communicate(timeout=5)
            except (OSError, subprocess.SubprocessError):
                pass
            raise McpUnavailableError(f"colab Python bridge timed out after {timeout:.0f}s") from exc

        text = raw_out.decode("utf-8", "replace").strip()
        last_line = text.splitlines()[-1].strip() if text else ""
        try:
            parsed = json.loads(last_line) if last_line else {}
        except ValueError:
            parsed = {}
        if not isinstance(parsed, dict) or not parsed:
            err_tail = raw_err.decode("utf-8", "replace").strip()[-240:]
            raise McpUnavailableError(f"colab Python bridge returned invalid output (rc={p.returncode}): {err_tail}")
        return parsed

    def get_access_token(self, force_refresh: bool = False) -> tuple[str, float | None]:
        if self._get_token_fn is not None:
            return self._get_token_fn(force_refresh)
        res = self._run_bridge({"action": "get_token", "force_refresh": force_refresh})
        if not res.get("ok"):
            err = str(res.get("error") or "unknown error")
            if "not_logged_in" in err:
                raise McpAuthError("Colab CLI OAuth credentials not found; run: basalt-colab setup")
            if "No module named" in err:
                raise McpUnavailableError(f"colab_cli package unavailable in {self.python_exe}: {err}")
            raise McpAuthError(f"failed to load Colab OAuth token: {err}")
        token = str(res.get("token") or "")
        if not token:
            raise McpAuthError("Colab CLI returned an empty OAuth access token")
        exp_ts: float | None = None
        exp_iso = str(res.get("expiry") or "")
        if exp_iso:
            try:
                dt = datetime.fromisoformat(exp_iso.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                exp_ts = dt.timestamp()
            except ValueError:
                exp_ts = None
        return token, exp_ts

    def register_session(
        self,
        session_name: str,
        runtime: dict[str, Any],
        *,
        accelerator: str = "G4",
        shape: str = "SHAPE_STANDARD",
        baseline_endpoints: list[str] | None = None,
    ) -> dict[str, Any]:
        if self._register_fn is not None:
            return self._register_fn(session_name, runtime, accelerator, shape, list(baseline_endpoints or []))
        res = self._run_bridge({
            "action": "register_session",
            "session_name": session_name,
            "runtime": runtime,
            "accelerator": accelerator,
            "shape": shape,
            "baseline_endpoints": list(baseline_endpoints or []),
        })
        if not res.get("ok"):
            raise McpError(f"failed to register MCP runtime in colab CLI store: {res.get('error', 'unknown')}")
        return {
            "runtime_name": str(res.get("runtime_name") or ""),
            "endpoint": str(res.get("endpoint") or ""),
            "session": str(res.get("session") or session_name),
            "url": str(res.get("url") or ""),
            "expire_time": str(res.get("expire_time") or ""),
            "reconciled": bool(res.get("reconciled", False)),
        }

    def refresh_session_token(self, session_name: str, connection_info: dict[str, Any]) -> bool:
        if self._refresh_fn is not None:
            return self._refresh_fn(session_name, connection_info)
        res = self._run_bridge({
            "action": "refresh_session_token",
            "session_name": session_name,
            "connection_info": connection_info,
        })
        return bool(res.get("ok") and res.get("updated"))


class ColabMcpClient:
    """Zero-dependency stdlib client for Google Colab Remote MCP (JSON-RPC 2.0)."""

    def __init__(
        self,
        token_provider: Callable[[bool], tuple[str, float | None]],
        *,
        endpoint_url: str | None = None,
        crm_endpoint_url: str | None = None,
        proxy_url: str | None = None,
        paths: Paths | None = None,
    ) -> None:
        self._token_provider = token_provider
        self.endpoint_url = endpoint_url or mcp_url()
        self.crm_endpoint_url = crm_endpoint_url or crm_url()
        self._proxy_url = proxy_url
        self._paths = paths
        self._token = ""
        self._token_expiry_ts: float | None = None
        self._req_seq = 0

    def _get_token(self, force_refresh: bool = False) -> str:
        now = time.time()
        expired = self._token_expiry_ts is not None and (self._token_expiry_ts - now <= TOKEN_REFRESH_MARGIN_S)
        if force_refresh or not self._token or expired:
            tok, exp = self._token_provider(force_refresh)
            self._token = tok
            self._token_expiry_ts = exp
        return self._token

    def _http_json(
        self,
        method: str,
        url: str,
        *,
        body_obj: dict[str, Any] | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, Any], float]:
        t0 = time.monotonic()
        data = None if body_obj is None else json.dumps(body_obj).encode("utf-8")
        for attempt in range(2):
            token = self._get_token(force_refresh=(attempt == 1))
            headers = {
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            }
            if data is not None:
                headers["Content-Type"] = "application/json"
            if extra_headers:
                headers.update(extra_headers)
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            eff_proxy = (
                ""
                if is_loopback_url(url)
                else (self._proxy_url if self._proxy_url is not None else resolve_control_proxy(self._paths))
            )
            try:
                if eff_proxy:
                    opener = urllib.request.build_opener(
                        urllib.request.ProxyHandler({"http": eff_proxy, "https": eff_proxy})
                    )
                    ctx_resp = opener.open(req, timeout=timeout)
                else:
                    ctx_resp = urllib.request.urlopen(req, timeout=timeout)
                with ctx_resp as resp:
                    status = int(resp.status)
                    raw_text = resp.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                try:
                    raw_text = exc.read().decode("utf-8", "replace")
                except OSError:
                    raw_text = str(exc.reason or "")
                if status == 401 and attempt == 0:
                    continue
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                dt = time.monotonic() - t0
                return 0, {"raw_status": 0, "raw_text": f"EXC: {exc}"}, dt
            dt = time.monotonic() - t0
            try:
                parsed = json.loads(raw_text) if raw_text.strip() else {}
                if not isinstance(parsed, dict):
                    parsed = {"raw_status": status, "raw_text": raw_text[:400]}
            except ValueError:
                parsed = {"raw_status": status, "raw_text": raw_text[:400]}
            return status, parsed, dt
        return 401, {"raw_status": 401, "raw_text": "HTTP 401 Unauthorized"}, time.monotonic() - t0

    def call_tool(
        self,
        quota_project: str,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        timeout: float = 120.0,
    ) -> McpCallResult:
        self._req_seq += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._req_seq,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }
        status, body, dt = self._http_json(
            "POST",
            self.endpoint_url,
            body_obj=payload,
            extra_headers={"X-Goog-User-Project": quota_project},
            timeout=timeout,
        )
        is_err, structured, text = extract_structured(body)
        if status != 200 and not is_err:
            is_err = True
        if not text and status != 200:
            err_obj = body.get("error")
            if isinstance(err_obj, dict):
                text = f"HTTP {status}: {err_obj.get('status', '')} {err_obj.get('message', '')}".strip()
            else:
                text = f"HTTP {status}: {body.get('raw_text', '')}".strip()
        return McpCallResult(
            http_status=status,
            is_error=is_err,
            structured=structured,
            text=text,
            raw_body=body,
            elapsed_s=dt,
        )

    def list_active_projects(self, *, timeout: float = 20.0) -> list[str]:
        status, body, _ = self._http_json("GET", self.crm_endpoint_url, timeout=timeout)
        if status != 200:
            return []
        out: list[str] = []
        for proj in body.get("projects") or []:
            if isinstance(proj, dict):
                pid = str(proj.get("projectId") or "").strip()
                if pid and pid not in out:
                    out.append(pid)
        return out

    def probe_quota_project(self, quota_project: str, *, timeout: float = 20.0) -> tuple[bool, int, str]:
        res = self.call_tool(quota_project, "list_runtimes", {}, timeout=timeout)
        if res.http_status == 200 and not res.is_error:
            rts = res.structured.get("runtimes")
            return True, len(rts) if isinstance(rts, list) else 0, ""
        brief = " ".join(res.text.split())[:180] or f"HTTP {res.http_status}"
        return False, 0, brief

    def discover_quota_project(self, *, preferred: str = "", cached: str = "") -> tuple[str, int]:
        """Finds an accessible GCP quota project for `X-Goog-User-Project`.

        If `preferred` is explicitly configured by the user, only probes `preferred` and raises
        `McpUnavailableError` if it fails. Otherwise tries `cached` first, then scans active
        GCP projects via Cloud Resource Manager.
        """
        preferred = preferred.strip()
        if preferred:
            ok, n_rts, reason = self.probe_quota_project(preferred)
            if ok:
                return preferred, n_rts
            raise McpUnavailableError(f"configured mcp_quota_project {preferred!r} rejected MCP list_runtimes ({reason})")

        tried: list[str] = []
        last_err = ""
        cached = cached.strip()
        if cached:
            tried.append(cached)
            ok, n_rts, reason = self.probe_quota_project(cached)
            if ok:
                return cached, n_rts
            last_err = reason

        for pid in self.list_active_projects():
            if pid in tried:
                continue
            tried.append(pid)
            ok, n_rts, reason = self.probe_quota_project(pid)
            if ok:
                return pid, n_rts
            last_err = reason

        if not tried:
            raise McpUnavailableError(
                "no active GCP project found for Colab Remote MCP X-Goog-User-Project "
                "(set colab.mcp_quota_project in config.toml)"
            )
        raise McpUnavailableError(
            f"no accessible GCP quota project for Colab Remote MCP (tried {', '.join(tried[:5])}; last error: {last_err})"
        )

    def list_runtimes(self, quota_project: str, *, timeout: float = 30.0) -> tuple[bool, list[dict[str, Any]], str]:
        res = self.call_tool(quota_project, "list_runtimes", {}, timeout=timeout)
        if res.http_status == 200 and not res.is_error:
            rts = res.structured.get("runtimes")
            if isinstance(rts, list):
                return True, [r for r in rts if isinstance(r, dict)], ""
            return True, [], ""
        return False, [], " ".join(res.text.split())[:180] or f"HTTP {res.http_status}"

    def create_runtime(
        self,
        quota_project: str,
        *,
        request_id: str,
        accelerator: str = "G4",
        shape: str = "SHAPE_STANDARD",
        timeout: float = 120.0,
    ) -> McpCallResult:
        return self.call_tool(
            quota_project,
            "create_runtime",
            {
                "requestId": request_id,
                "runtime": {
                    "runtimeSpec": {
                        "variant": "VARIANT_GPU",
                        "accelerator": accelerator,
                        "shape": shape,
                    }
                },
            },
            timeout=timeout,
        )

    def get_runtime(self, quota_project: str, name: str, *, timeout: float = 30.0) -> McpCallResult:
        return self.call_tool(quota_project, "get_runtime", {"name": name}, timeout=timeout)

    def delete_runtime(self, quota_project: str, name: str, *, timeout: float = 30.0) -> McpCallResult:
        return self.call_tool(quota_project, "delete_runtime", {"name": name}, timeout=timeout)


def prepare_mcp_client(
    paths: Paths,
    cfg: Config,
    *,
    colab_exe: str | None = None,
    bridge: ColabCliBridge | None = None,
    client: ColabMcpClient | None = None,
    proxy_url: str | None = None,
) -> tuple[ColabMcpClient, ColabCliBridge, str, int]:
    """Initializes MCP client + colab CLI bridge and resolves a verified quota project."""
    if bridge is None:
        py = find_colab_python(colab_exe=colab_exe)
        if not py:
            raise McpUnavailableError("google-colab-cli Python environment not found")
        bridge = ColabCliBridge(py)
    if client is None:
        eff_proxy = cfg.colab.control_proxy if proxy_url is None else proxy_url
        client = ColabMcpClient(bridge.get_access_token, proxy_url=eff_proxy, paths=paths)

    state = load_mcp_state(paths)
    cached_qp = str(state.get("quota_project") or "")
    preferred_qp = cfg.colab.mcp_quota_project.strip()
    quota_project, active_count = client.discover_quota_project(preferred=preferred_qp, cached=cached_qp)
    if quota_project != cached_qp:
        save_mcp_state(paths, {"quota_project": quota_project, "updated_ts": round(time.time(), 1)})
    return client, bridge, quota_project, active_count


def mcp_doctor_status(
    paths: Paths,
    cfg: Config,
    *,
    colab_exe: str | None = None,
) -> tuple[bool, str]:
    """Read-only diagnostic check for Colab Remote MCP availability (0 CU)."""
    try:
        _, _, qp, active_n = prepare_mcp_client(paths, cfg, colab_exe=colab_exe)
        return True, f"ready (quota_project={qp}, {active_n} active runtime{'' if active_n == 1 else 's'})"
    except McpError as exc:
        return False, str(exc)


def refresh_mcp_session_token(
    paths: Paths,
    s: dict[str, Any],
    logger: Logger | None = None,
    *,
    client: ColabMcpClient | None = None,
    bridge: ColabCliBridge | None = None,
) -> bool:
    """Refreshes an MCP-allocated runtime's proxy token in google-colab-cli's StateStore."""
    rt_name = str(s.get("mcp_runtime_name") or "").strip()
    qp = str(s.get("mcp_quota_project") or "").strip()
    session_name = str(s.get("name") or "").strip()
    if not rt_name or not qp or not session_name:
        return False
    try:
        if bridge is None:
            py = find_colab_python()
            if not py:
                return False
            bridge = ColabCliBridge(py)
        if client is None:
            client = ColabMcpClient(bridge.get_access_token, paths=paths)
        res = client.get_runtime(qp, rt_name, timeout=30.0)
        if res.http_status != 200 or res.is_error:
            return False
        conn = res.structured.get("connectionInfo")
        if not isinstance(conn, dict) or not conn.get("token"):
            return False
        updated = bridge.refresh_session_token(session_name, conn)
        if updated:
            s["mcp_token_expires_at"] = str(conn.get("expireTime") or "")
            if logger:
                logger.log(f"mcp: refreshed proxy token for {session_name} ({rt_name})", echo=False)
        return updated
    except Exception as exc:
        if logger:
            logger.log(f"mcp: token refresh skipped ({exc})", echo=False)
        return False


def ensure_mcp_runtime_deleted(
    paths: Paths,
    s: dict[str, Any],
    logger: Logger | None = None,
    *,
    client: ColabMcpClient | None = None,
    bridge: ColabCliBridge | None = None,
    retry_sleep_s: float = 5.0,
    proxy_url: str | None = None,
) -> bool:
    """Verifies an MCP-allocated runtime is deleted via MCP; deletes it if still active.

    If `control_proxy` is unreachable during teardown, falls back directly so a dead
    local proxy never strands a billing G4 runtime. Returns True ONLY if the runtime
    is confirmed still alive after retries.
    """
    rt_name = str(s.get("mcp_runtime_name") or "").strip()
    qp = str(s.get("mcp_quota_project") or "").strip()
    if not rt_name or not qp:
        return False
    try:
        if bridge is None:
            py = find_colab_python()
            if not py:
                return False
            bridge = ColabCliBridge(py)
        created_client = client is None
        if client is None:
            client = ColabMcpClient(bridge.get_access_token, proxy_url=proxy_url, paths=paths)

        ok, rts, _ = client.list_runtimes(qp, timeout=30.0)
        if not ok and created_client and proxy_url is None and resolve_control_proxy(paths):
            if logger:
                logger.log("mcp teardown: control_proxy unreachable; retrying directly to prevent G4 billing leak")
            client = ColabMcpClient(bridge.get_access_token, proxy_url="", paths=paths)
            ok, rts, _ = client.list_runtimes(qp, timeout=30.0)
        if ok and all(r.get("name") != rt_name for r in rts):
            return False
        if not ok:
            # Couldn't query list_runtimes; still attempt best-effort delete_runtime once.
            client.delete_runtime(qp, rt_name, timeout=30.0)
            return False

        for attempt in range(3):
            res = client.delete_runtime(qp, rt_name, timeout=30.0)
            if logger:
                logger.log(
                    f"mcp teardown {rt_name}: delete_runtime attempt {attempt + 1} http={res.http_status}",
                    echo=False,
                )
            ok2, rts2, _ = client.list_runtimes(qp, timeout=30.0)
            if ok2 and all(r.get("name") != rt_name for r in rts2):
                return False
            if attempt < 2 and retry_sleep_s > 0:
                time.sleep(retry_sleep_s)
        ok_final, rts_final, _ = client.list_runtimes(qp, timeout=30.0)
        return bool(ok_final and any(r.get("name") == rt_name for r in rts_final))
    except Exception as exc:
        if logger:
            logger.log(f"mcp teardown check skipped ({exc})", echo=False)
        return False
