"""Colab CLI wrapper, SSH tunnel builder, process identity, lockfile, bundle builder, and logger."""
from __future__ import annotations

import http.client
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import tomllib
import urllib.parse
from pathlib import Path
from typing import Any

from basalt_colab.paths import IS_WIN, PACKAGE_DIR, Paths, atomic_write_text, get_paths

NO_WINDOW, DETACHED, NEW_GROUP, BREAKAWAY = 0x08000000, 0x00000008, 0x00000200, 0x01000000
CHILD_FLAGS = NO_WINDOW if IS_WIN else 0
VM_PORT = 18080
KEYRING_SHIM_DIR = PACKAGE_DIR / "keyring_shim"
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_CONTROL_PROXY_CACHE_LOCK = threading.Lock()
_CONTROL_PROXY_CACHE: tuple[str, int, int, str] | None = None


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


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if extra:
        env.update(extra)
    return env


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


def split_cmd(s: str, win: bool = IS_WIN) -> list[str]:
    if os.path.exists(s):
        return [s]
    if win:
        return [t[1:-1] if t.startswith('"') else t for t in re.findall(r'"[^"]*"|\S+', s)]
    return shlex.split(s)


def join_cmd(args: list[str], win: bool = IS_WIN) -> str:
    return subprocess.list2cmdline(args) if win else shlex.join(args)


def find_tool(name: str) -> str:
    if IS_WIN:
        p = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "OpenSSH", name + ".exe")
        if os.path.exists(p):
            return p
    return shutil.which(name) or name


def colab_cmd() -> list[str]:
    override = os.environ.get("BASALT_COLAB_CLI") or os.environ.get("LLM_COLAB")
    if override:
        return split_cmd(override) + ["--auth", "oauth2"]
    exe = shutil.which("colab") or os.path.join(
        os.path.expanduser("~"), ".local", "bin", "colab.exe" if IS_WIN else "colab"
    )
    return [exe, "--auth", "oauth2"]


def colab_present() -> bool:
    if os.environ.get("BASALT_COLAB_CLI") or os.environ.get("LLM_COLAB"):
        return True
    cmd0 = colab_cmd()[0]
    return os.path.exists(cmd0) or bool(shutil.which(cmd0))


def kill_tree(pid: int, hard: bool = False) -> None:
    try:
        if IS_WIN:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CHILD_FLAGS,
                timeout=30,
            )
        else:
            os.killpg(pid, signal.SIGKILL if hard else signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def run_cmd(
    cmd: list[str],
    timeout: float,
    input_text: str | None = None,
    env: dict[str, str] | None = None,
) -> tuple[int, str]:
    try:
        p = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL if input_text is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=child_env() if env is None else env,
            creationflags=CHILD_FLAGS,
            start_new_session=not IS_WIN,
        )
    except OSError as e:
        return 127, f"{cmd[0]}: {e}"
    try:
        out = p.communicate(None if input_text is None else input_text.encode(), timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        kill_tree(p.pid, hard=True)
        try:
            p.communicate(timeout=10)
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
        return 124, "timeout"
    return p.returncode, out.decode("utf-8", "replace")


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


_SESSION_LINE_RE = re.compile(r"^\s*\[([^\]]+)\]\s+(\S+)", re.M)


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


def _win_start(pid: int) -> str | None:
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(0x1000, False, pid)
    if not h:
        return "?" if ctypes.get_last_error() == 5 else None
    try:
        code, times = wintypes.DWORD(), [wintypes.FILETIME() for _ in range(4)]
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
            return "?"
        if code.value != 259:
            return None
        if not k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
            return "?"
        return str(times[0].dwHighDateTime << 32 | times[0].dwLowDateTime)
    finally:
        k32.CloseHandle(h)


def proc_start(pid: int | None) -> str | None:
    """Start-time token of a live process ('?' if alive but unknown), None if gone."""
    if not pid:
        return None
    if IS_WIN:
        try:
            return _win_start(pid)
        except Exception:
            try:
                out = subprocess.run(
                    ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
                    capture_output=True,
                    text=True,
                    creationflags=CHILD_FLAGS,
                    timeout=30,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                return "?"
            return "?" if f'"{pid}"' in out else None
    try:
        rest = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if rest[0] in ("Z", "X") else rest[19]
    except FileNotFoundError:
        if os.path.isdir("/proc"):
            return None
    except (OSError, IndexError):
        return None
    try:
        os.kill(pid, 0)
    except PermissionError:
        return "?"
    except OSError:
        return None
    return "?"


def me() -> dict[str, Any]:
    return {"pid": os.getpid(), "start": proc_start(os.getpid())}


def alive(rec: dict[str, Any] | None) -> bool:
    if not rec or not rec.get("pid"):
        return False
    st = proc_start(int(rec["pid"]))
    return st is not None and (st == "?" or rec.get("start") in (None, "?", st))


def kill_rec(rec: dict[str, Any] | None) -> None:
    if rec and alive(rec):
        kill_tree(int(rec["pid"]))


def remove_file(path: Path) -> None:
    for _ in range(30):
        try:
            path.unlink()
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.1)


def read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except OSError:
        return None


def read_api_key(paths: Paths) -> str:
    return paths.key_file.read_text(encoding="utf-8").strip()


_URL_CREDS_RE = re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s@]+)@", re.I)
_SENSITIVE_QUERY_RE = re.compile(r"([?&](?:token|access_token|secret|password|key|pbk|sid|spx)=)([^&\s#]+)", re.I)


def _redact_url_creds(match: re.Match[str]) -> str:
    scheme, userinfo = match.group(1), match.group(2)
    return f"{scheme}***:***@" if ":" in userinfo else f"{scheme}***@"


def redact(text: str, key: str = "") -> str:
    text = re.sub(r"(Bearer\s+)\S+", r"\1***", text, flags=re.I)
    if key:
        text = text.replace(key, "***")
    text = _URL_CREDS_RE.sub(_redact_url_creds, text)
    return _SENSITIVE_QUERY_RE.sub(r"\1***", text)


class Logger:
    def __init__(self, paths: Paths, echo: bool = True) -> None:
        self.paths = paths
        self.echo = echo
        self._lock = threading.Lock()

    def _key(self) -> str:
        try:
            return read_api_key(self.paths)
        except OSError:
            return ""

    def log(self, msg: str, echo: bool | None = None) -> None:
        clean = redact(msg, self._key())
        with self._lock:
            try:
                if self.paths.log_file.exists() and self.paths.log_file.stat().st_size > 1_000_000:
                    os.replace(self.paths.log_file, str(self.paths.log_file) + ".1")
            except OSError:
                pass
            try:
                self.paths.state_dir.mkdir(parents=True, exist_ok=True)
                with self.paths.log_file.open("a", encoding="utf-8") as f:
                    f.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + clean + "\n")
            except OSError:
                pass
        if self.echo if echo is None else echo:
            print(clean, flush=True)


_HELD_LOCKS: dict[Path, int] = {}
_LOCK_GUARD = threading.Lock()


def _try_kernel_lock(fd: int) -> bool:
    """Acquires a non-blocking exclusive OS kernel lock on fd (Unix flock / Windows msvcrt)."""
    if sys.platform == "win32":
        import msvcrt

        try:
            os.lseek(fd, 0, os.SEEK_SET)
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
                os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    import fcntl

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _release_kernel_lock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def is_lock_held(paths: Paths) -> bool:
    """Checks via OS kernel lock whether a live process currently owns serve.lck."""
    sentinel = paths.lock_sentinel.resolve()
    with _LOCK_GUARD:
        if sentinel in _HELD_LOCKS:
            return True
    if not paths.lock_sentinel.exists():
        # Legacy fallback when an older process wrote only serve.lock
        return alive(read_lock(paths))
    try:
        fd = os.open(str(paths.lock_sentinel), os.O_RDWR | getattr(os, "O_BINARY", 0))
    except OSError:
        return False
    try:
        if _try_kernel_lock(fd):
            _release_kernel_lock(fd)
            return False
        return True
    finally:
        try:
            os.close(fd)
        except OSError:
            pass


def read_lock(paths: Paths) -> dict[str, Any] | None:
    raw = read_bytes(paths.lock_file)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        try:
            young = time.time() - paths.lock_file.stat().st_mtime < 5
        except OSError:
            return None
        return {"pid": None, "busy": True} if young else {"pid": None}


def take_lock(paths: Paths, info: dict[str, Any]) -> dict[str, Any] | None:
    """Acquires OS kernel lock on serve.lck and atomically writes metadata to serve.lock."""
    paths.ensure_dirs()
    sentinel = paths.lock_sentinel.resolve()
    with _LOCK_GUARD:
        if sentinel in _HELD_LOCKS:
            return read_lock(paths) or me()
        fd = os.open(
            str(paths.lock_sentinel),
            os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0),
            0o600,
        )
        if not _try_kernel_lock(fd):
            os.close(fd)
            return read_lock(paths) or {"pid": None, "busy": True}
        _HELD_LOCKS[sentinel] = fd
    meta = dict(info, **me())
    try:
        atomic_write_text(paths.lock_file, json.dumps(meta))
    except OSError:
        release_lock(paths)
        raise
    return None


def update_lock(paths: Paths, updates: dict[str, Any]) -> None:
    """Atomically updates metadata in serve.lock when owned by the current process."""
    held = read_lock(paths)
    if not held or held.get("pid") != os.getpid():
        return
    held.update(updates)
    try:
        atomic_write_text(paths.lock_file, json.dumps(held))
    except OSError:
        pass


def release_lock(paths: Paths) -> None:
    held = read_lock(paths)
    if held and held.get("pid") == os.getpid():
        remove_file(paths.lock_file)
    sentinel = paths.lock_sentinel.resolve()
    with _LOCK_GUARD:
        fd = _HELD_LOCKS.pop(sentinel, None)
    if fd is not None:
        _release_kernel_lock(fd)
        try:
            os.close(fd)
        except OSError:
            pass


def serve_running(paths: Paths) -> dict[str, Any] | None:
    if not is_lock_held(paths):
        return None
    held = read_lock(paths)
    return held if held and held.get("port") else None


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
    scripts = ("boot.sh", "serve.sh", "build.sh", "wave_fetch.sh")
    for f in scripts:
        p = vm_dir / f
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            refs |= set(re.findall(r"(?:\$V|/content/vm)/([\w.-]+\.(?:py|sh|txt|c|json))\b", text))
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
    override = os.environ.get("BASALT_COLAB_SSH_CMD") or os.environ.get("LLM_SSH_CMD")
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
    base = int(os.environ.get("BASALT_COLAB_TUNNEL_PORT") or os.environ.get("LLM_TUNNEL_PORT") or "0")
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


def spawn_detached(args: list[str], out: Any = None, extra_env: dict[str, str] | None = None) -> subprocess.Popen[Any]:
    kw: dict[str, Any] = dict(
        stdin=subprocess.DEVNULL,
        stdout=out or subprocess.DEVNULL,
        stderr=subprocess.STDOUT if out else subprocess.DEVNULL,
        env=child_env(extra_env),
    )
    if not IS_WIN:
        return subprocess.Popen(args, start_new_session=True, **kw)
    try:
        return subprocess.Popen(args, creationflags=DETACHED | NEW_GROUP | NO_WINDOW | BREAKAWAY, **kw)
    except OSError:
        return subprocess.Popen(args, creationflags=DETACHED | NEW_GROUP | NO_WINDOW, **kw)
