"""Cross-platform process control, OS kernel lockfile, secret redaction, and rolling logger."""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from basalt_colab.paths import IS_WIN, Paths, atomic_write_text

NO_WINDOW, DETACHED, NEW_GROUP, BREAKAWAY = 0x08000000, 0x00000008, 0x00000200, 0x01000000
CHILD_FLAGS = NO_WINDOW if IS_WIN else 0

_URL_CREDS_RE = re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s@]+)@", re.I)
_SENSITIVE_QUERY_RE = re.compile(r"([?&](?:token|access_token|secret|password|key|pbk|sid|spx)=)([^&\s#]+)", re.I)

_HELD_LOCKS: dict[Path, int] = {}
_LOCK_GUARD = threading.Lock()


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if extra:
        env.update(extra)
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
