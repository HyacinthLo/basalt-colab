"""Colab CLI wrapper, control-plane proxy, SSH tunnel builder, session persistence, and VM bundle builder."""
from __future__ import annotations

import http.client
import io
import json
import os
import re
import shutil
import socket
import sys
import tarfile
import threading
import time
import tomllib
import urllib.parse
from pathlib import Path
from typing import Any

from basalt_colab.paths import IS_WIN, PACKAGE_DIR, Paths, atomic_write_text, get_paths
from basalt_colab.proc import (
    BREAKAWAY as BREAKAWAY,
)
from basalt_colab.proc import (
    CHILD_FLAGS as CHILD_FLAGS,
)
from basalt_colab.proc import (
    DETACHED as DETACHED,
)
from basalt_colab.proc import (
    NEW_GROUP as NEW_GROUP,
)
from basalt_colab.proc import (
    NO_WINDOW as NO_WINDOW,
)
from basalt_colab.proc import (
    Logger as Logger,
)
from basalt_colab.proc import (
    alive as alive,
)
from basalt_colab.proc import (
    child_env as child_env,
)
from basalt_colab.proc import (
    find_tool as find_tool,
)
from basalt_colab.proc import (
    is_lock_held as is_lock_held,
)
from basalt_colab.proc import (
    join_cmd as join_cmd,
)
from basalt_colab.proc import (
    kill_rec as kill_rec,
)
from basalt_colab.proc import (
    kill_tree as kill_tree,
)
from basalt_colab.proc import (
    me as me,
)
from basalt_colab.proc import (
    proc_start as proc_start,
)
from basalt_colab.proc import (
    read_api_key as read_api_key,
)
from basalt_colab.proc import (
    read_bytes as read_bytes,
)
from basalt_colab.proc import (
    read_lock as read_lock,
)
from basalt_colab.proc import (
    redact as redact,
)
from basalt_colab.proc import (
    release_lock as release_lock,
)
from basalt_colab.proc import (
    remove_file as remove_file,
)
from basalt_colab.proc import (
    run_cmd as run_cmd,
)
from basalt_colab.proc import (
    serve_running as serve_running,
)
from basalt_colab.proc import (
    spawn_detached as spawn_detached,
)
from basalt_colab.proc import (
    split_cmd as split_cmd,
)
from basalt_colab.proc import (
    take_lock as take_lock,
)
from basalt_colab.proc import (
    update_lock as update_lock,
)

VM_PORT = 18080
KEYRING_SHIM_DIR = PACKAGE_DIR / "keyring_shim"
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_CONTROL_PROXY_CACHE_LOCK = threading.Lock()
_CONTROL_PROXY_CACHE: tuple[str, int, int, str] | None = None
_SESSION_LINE_RE = re.compile(r"^\s*\[([^\]]+)\]\s+(\S+)", re.M)


def normalize_control_proxy(raw: str) -> str:
    """Validates and normalizes an optional HTTP(S) proxy URL for Colab control-plane traffic."""
    s = str(raw or "").strip()
    if not s or s.lower() in ("direct", "none", "-"):
        return ""
    if any(ch.isspace() for ch in s):
        raise ValueError("control_proxy must not contain whitespace")
    u = urllib.parse.urlsplit(s)
    if u.scheme.lower() not in ("http", "https"):
        raise ValueError("control_proxy must start with http:// or https://")
    if not u.hostname:
        raise ValueError("control_proxy must include a host")
    try:
        port = u.port
    except ValueError as exc:
        raise ValueError(f"control_proxy has an invalid port: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError(f"control_proxy port out of range: {port}")
    return s


def is_loopback_url(url: str) -> bool:
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in _LOOPBACK_HOSTS or host.endswith(".localhost")


def merge_no_proxy(existing: str) -> str:
    items = [p.strip() for p in existing.split(",") if p.strip()]
    seen = {p.lower() for p in items}
    for h in _LOOPBACK_HOSTS:
        if h not in seen:
            items.append(h)
            seen.add(h)
    return ",".join(items)


def resolve_control_proxy(paths: Paths | None = None) -> str:
    """Returns the configured control-plane HTTP(S) proxy URL, or '' for direct."""
    global _CONTROL_PROXY_CACHE
    env_raw = os.environ.get("BASALT_COLAB_CONTROL_PROXY")
    if env_raw is not None and env_raw.strip():
        try:
            return normalize_control_proxy(env_raw)
        except ValueError:
            return ""
    cfg_path = (paths or get_paths()).config_file
    try:
        st = cfg_path.stat()
    except OSError:
        return ""
    key_path = str(cfg_path)
    with _CONTROL_PROXY_CACHE_LOCK:
        cached = _CONTROL_PROXY_CACHE
        if cached is not None and cached[0] == key_path and cached[1] == st.st_mtime_ns and cached[2] == st.st_size:
            return cached[3]
    val = ""
    try:
        doc = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        raw = doc.get("colab", {}).get("control_proxy", "")
        if isinstance(raw, str):
            val = normalize_control_proxy(raw)
    except (OSError, ValueError):
        val = ""
    with _CONTROL_PROXY_CACHE_LOCK:
        _CONTROL_PROXY_CACHE = (key_path, st.st_mtime_ns, st.st_size, val)
    return val


def check_control_proxy_tcp(proxy_url: str, *, timeout: float = 3.0) -> tuple[bool, float | None, str]:
    """Fast 0-CU TCP reachability check against the configured control_proxy host:port."""
    try:
        clean = normalize_control_proxy(proxy_url)
    except ValueError as exc:
        return False, None, str(exc)
    if not clean:
        return True, None, ""
    u = urllib.parse.urlsplit(clean)
    host = u.hostname or ""
    port = u.port or (443 if u.scheme.lower() == "https" else 80)
    t0 = time.monotonic()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, round((time.monotonic() - t0) * 1000.0, 1), ""
    except OSError as exc:
        return False, None, f"{exc.__class__.__name__}: {exc}"


def colab_env(
    extra: dict[str, str] | None = None,
    *,
    include_proxy: bool = True,
    control_proxy: str | None = None,
) -> dict[str, str]:
    """Environment for Colab CLI / SSH ProxyCommand subprocesses.

    On Linux, injects a zero-dependency FallbackFileKeyring shim when the user
    has not configured PYTHON_KEYRING_BACKEND, so google-colab-cli >= 0.7.6
    uses native GNOME Keyring / KWallet when available and falls back to an
    owner-only (0600) file store on headless Linux / WSL2 / Docker / SSH / Termux.

    When `include_proxy=True` (control-plane commands), injects `colab.control_proxy`
    into HTTP(S)_PROXY with loopback NO_PROXY protection. SSH inference tunnels pass
    `include_proxy=False` so data-plane traffic stays direct while preserving any
    user-exported system proxy variables.
    """
    env = child_env(extra)
    if sys.platform == "linux" and not env.get("PYTHON_KEYRING_BACKEND") and KEYRING_SHIM_DIR.is_dir():
        shim = str(KEYRING_SHIM_DIR)
        existing_pp = env.get("PYTHONPATH", "")
        parts = [p for p in existing_pp.split(os.pathsep) if p] if existing_pp else []
        if shim not in parts:
            parts.insert(0, shim)
        env["PYTHONPATH"] = os.pathsep.join(parts)
        env["PYTHON_KEYRING_BACKEND"] = "basalt_colab_keyring.FallbackFileKeyring"
        if not env.get("BASALT_COLAB_KEYRING_FILE"):
            env["BASALT_COLAB_KEYRING_FILE"] = str(get_paths().state_dir / "colab_keyring.json")
    if include_proxy and not (extra and ("HTTPS_PROXY" in extra or "https_proxy" in extra)):
        eff_proxy = resolve_control_proxy() if control_proxy is None else control_proxy
        if eff_proxy:
            no_proxy = merge_no_proxy(env.get("NO_PROXY") or env.get("no_proxy") or "")
            env["HTTP_PROXY"] = eff_proxy
            env["HTTPS_PROXY"] = eff_proxy
            env["http_proxy"] = eff_proxy
            env["https_proxy"] = eff_proxy
            env["NO_PROXY"] = no_proxy
            env["no_proxy"] = no_proxy
    return env


def colab_cmd() -> list[str]:
    override = os.environ.get("BASALT_COLAB_CLI")
    if override:
        return split_cmd(override) + ["--auth", "oauth2"]
    exe = shutil.which("colab") or os.path.join(
        os.path.expanduser("~"), ".local", "bin", "colab.exe" if IS_WIN else "colab"
    )
    return [exe, "--auth", "oauth2"]


def colab_present() -> bool:
    if os.environ.get("BASALT_COLAB_CLI"):
        return True
    cmd0 = colab_cmd()[0]
    return os.path.exists(cmd0) or bool(shutil.which(cmd0))


def colab_run(
    args: list[str],
    timeout: float = 120,
    input_text: str | None = None,
    extra_env: dict[str, str] | None = None,
    *,
    control_proxy: str | None = None,
) -> tuple[int, str]:
    return run_cmd(
        colab_cmd() + args,
        timeout,
        input_text,
        env=colab_env(extra_env, control_proxy=control_proxy),
    )


def vmx(session: str, cmd: str, timeout: int = 100) -> tuple[int, str]:
    code = (
        f"import subprocess\n"
        f"r = subprocess.run({json.dumps(cmd)}, shell=True, capture_output=True, text=True, timeout={timeout})\n"
        f"print(r.stdout[-20000:] + r.stderr[-4000:])\n"
    )
    return colab_run(["exec", "-s", session, "--timeout", str(timeout + 20)], timeout + 40, code)


def parse_colab_version(text: str) -> str | None:
    m = re.search(r"(?im)^\s*Version:\s*(\d+\.\d+\.\d+(?:[a-zA-Z0-9._+-]*)?)", text)
    if m:
        return m.group(1)
    m = re.search(r"(\d+\.\d+\.\d+(?:[a-zA-Z0-9._+-]*)?)", text)
    return m.group(1) if m else None


def colab_version() -> str | None:
    rc, out = colab_run(["version"], 20)
    return parse_colab_version(out) if rc == 0 else None


def colab_usage(*, control_proxy: str | None = None) -> tuple[float | None, float | None]:
    rc, out = colab_run(["usage"], 90, control_proxy=control_proxy)
    bal = re.search(r"balance: ([0-9.]+)", out)
    rate = re.search(r"rate: ([0-9.]+)", out)
    return (float(bal.group(1)) if bal else None), (float(rate.group(1)) if rate else None)


def parse_colab_sessions(out: str) -> tuple[set[str], set[str]]:
    """Parses `colab sessions` output into (named_sessions, orphan_endpoints).

    Named sessions appear as `[name] endpoint | ...`; server-side assignments with no
    local state (e.g. after a ReadTimeout) appear as `[?] endpoint | ...`.
    """
    named: set[str] = set()
    orphans: set[str] = set()
    for m in _SESSION_LINE_RE.finditer(out):
        name, endpoint = m.group(1).strip(), m.group(2).strip()
        if name == "?":
            orphans.add(endpoint)
        elif name and name.lower() != "colab":
            named.add(name)
    return named, orphans


def list_colab_sessions(
    timeout: float = 90,
    *,
    control_proxy: str | None = None,
) -> tuple[int, set[str], set[str]]:
    rc, out = colab_run(["sessions"], timeout, control_proxy=control_proxy)
    if rc != 0:
        return rc, set(), set()
    named, orphans = parse_colab_sessions(out)
    return 0, named, orphans


def session_alive(session: str, *, control_proxy: str | None = None) -> bool:
    rc, out = colab_run(["sessions"], 90, control_proxy=control_proxy)
    return f"[{session}]" in out


def vm_timeline(session: str) -> tuple[int, str]:
    return vmx(session, "cat /content/res/timeline.txt 2>/dev/null; ls /content/res/READY 2>/dev/null", 40)


def vm_logs(session: str) -> tuple[int, str]:
    return vmx(
        session,
        "cat /content/res/timeline.txt 2>/dev/null; tail -n 25 /content/res/server.log 2>/dev/null; "
        "tail -n 15 /root/.cache/basalt/*/engine.log 2>/dev/null || true",
        40,
    )


def load_session(paths: Paths) -> dict[str, Any] | None:
    for _ in range(5):
        try:
            return json.loads(paths.session_file.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(0.1)
    return None


def save_session(paths: Paths, s: dict[str, Any]) -> None:
    paths.ensure_dirs()
    atomic_write_text(paths.session_file, json.dumps(s, indent=1))


def cleanup_local(paths: Paths, s: dict[str, Any]) -> None:
    kill_rec(s.get("tunnel"))
    kill_rec(s.get("watchdog"))
    remove_file(paths.session_file)


def vm_files(vm_dir: Path) -> list[str]:
    out: list[str] = []
    for d, dirs, files in os.walk(vm_dir):
        dirs[:] = sorted(x for x in dirs if x != "__pycache__")
        for f in sorted(files):
            if not f.endswith(".pyc"):
                out.append(os.path.relpath(os.path.join(d, f), vm_dir).replace(os.sep, "/"))
    return out


def missing_vm_files(vm_dir: Path) -> list[str]:
    have = set(vm_files(vm_dir))
    refs: set[str] = set()
    scripts = ("boot.sh", "serve.sh", "build.sh")
    for f in scripts:
        p = vm_dir / f
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            refs |= set(re.findall(r"(?:\$V|/content/vm)/([\w.-]+\.(?:py|sh|txt|c|h|json))\b", text))
        except OSError:
            refs.add(f)
    refs |= set(scripts) | {"manifest.json"}
    return sorted(r for r in refs if r not in have and "$" not in r)


def build_bundle(paths: Paths, out_path: Path) -> None:
    """Writes VM tarball with LF line endings and strict 0600 secret permissions."""
    items: list[tuple[Path | None, str, int, bytes | None]] = [
        (paths.vm_dir / f, "vm/" + f, 0o644, None) for f in vm_files(paths.vm_dir)
    ]
    items.append((paths.key_file, "secrets/key", 0o600, None))
    if os.environ.get("HF_TOKEN"):
        hdr = f"Authorization: Bearer {os.environ['HF_TOKEN'].strip()}\n".encode()
        items.append((None, "secrets/hf_hdr", 0o600, hdr))
    fd = os.open(str(out_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as f, tarfile.open(fileobj=f, mode="w:gz") as tar:
        for src, arc, mode, data in items:
            if src is not None:
                data = src.read_bytes().replace(b"\r\n", b"\n")
            assert data is not None
            ti = tarfile.TarInfo(arc)
            ti.size, ti.mode, ti.mtime = len(data), mode, int(time.time())
            tar.addfile(ti, io.BytesIO(data))


def boot_cmd(env_vars: dict[str, str]) -> str:
    envs = " ".join(f"{k}='{v}'" for k, v in env_vars.items())
    return (
        "cd /content && umask 077 && tar xzf bundle.tgz && rm -f bundle.tgz && "
        "chmod 700 secrets && chmod 600 secrets/* && "
        f"mkdir -p res && ({envs} setsid nohup bash vm/boot.sh > res/boot.out 2>&1 < /dev/null &) && echo BOOT_STARTED"
    )


def ssh_cmd(session: str, ssh_key: Path, port: int, win: bool = IS_WIN) -> list[str]:
    proxy = join_cmd(colab_cmd() + ["ssh", "--proxy-mode", "-s", session, "-i", str(ssh_key)], win).replace("%", "%%")
    override = os.environ.get("BASALT_COLAB_SSH_CMD")
    base = split_cmd(override, win) if override else [find_tool("ssh")]
    null = "NUL" if win else "/dev/null"
    return base + [
        "-N", "-F", null,
        "-o", "ProxyCommand=" + proxy,
        "-o", "User=root",
        "-i", str(ssh_key),
        "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=" + null,
        "-o", "LogLevel=ERROR",
        "-o", "BatchMode=yes",
        "-o", "ServerAliveInterval=20",
        "-o", "ServerAliveCountMax=3",
        "-o", "ExitOnForwardFailure=yes",
        "-L", f"127.0.0.1:{port}:127.0.0.1:{VM_PORT}",
        session,
    ]


def pick_port() -> int:
    base = int(os.environ.get("BASALT_COLAB_TUNNEL_PORT") or "0")
    for p in (range(base, base + 50) if base else [0]):
        s = socket.socket()
        try:
            s.bind(("127.0.0.1", p))
            return int(s.getsockname()[1])
        except OSError:
            continue
        finally:
            s.close()
    raise RuntimeError("no free local port for the SSH tunnel")


def http_call(
    port: int,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 10,
    host: str = "127.0.0.1",
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        return conn, conn.getresponse()
    except BaseException:
        conn.close()
        raise
