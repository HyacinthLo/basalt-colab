"""Colab G4 VM lifecycle manager, tunnel repair, watchdog, and cached Basalt telemetry."""
from __future__ import annotations

import hashlib
import http.client
import os
import random
import re
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from typing import Any

from basalt_colab.colab import (
    CHILD_FLAGS,
    Logger,
    alive,
    boot_cmd,
    build_bundle,
    check_control_proxy_tcp,
    cleanup_local,
    colab_env,
    colab_run,
    colab_usage,
    http_call,
    kill_rec,
    kill_tree,
    list_colab_sessions,
    load_session,
    me,
    missing_vm_files,
    pick_port,
    proc_start,
    read_api_key,
    redact,
    resolve_control_proxy,
    save_session,
    session_alive,
    spawn_detached,
    ssh_cmd,
    vm_timeline,
    vmx,
)
from basalt_colab.config import BasaltConfig, BootOverrides, Config, ConfigError, diff_hot_cold, load_config
from basalt_colab.diagnostics import (
    VM_ERROR_LINE_RE,
    BootTrace,
    build_alloc_diag,
    classify_error,
    should_probe_fast_precondition,
)
from basalt_colab.manifest import Manifest
from basalt_colab.mcp import (
    ColabCliBridge,
    ColabMcpClient,
    McpAuthError,
    McpError,
    McpErrorKind,
    McpUnavailableError,
    classify_mcp_error,
    ensure_mcp_runtime_deleted,
    prepare_mcp_client,
    refresh_mcp_session_token,
)
from basalt_colab.paths import IS_WIN, Paths
from basalt_colab.usage import UsageLedger

BOOT_TIMEOUT = 2100
FAIL_COOLDOWN = 60
KEEPALIVE_S = 5
UPSTREAM_TIMEOUT = 3600

# Permanent allocation errors that should abort --wait-gpu immediately.
# Use non-hex lookarounds around HTTP status codes so random Colab notebook hashes (e.g. nbh=..._403cf...) never false-match.
PERMANENT_ALLOC_ERR_RE = re.compile(
    r"control_proxy unreachable|proxyerror|cannot connect to proxy|tunnel connection failed|proxy authentication required|"
    r"not logged in|oauth|unauthenticated|unauthorized|(?<![0-9a-fA-F_])(?:401|403|407|411)(?![0-9a-fA-F_])|"
    r"forbidden|length required|insufficient.*compute|no compute units|rejected accelerator|unknown flag|invalid argument",
    re.I,
)

# Rate-limit / temporary capacity-throttle errors: back off 3-7 minutes to stay safely below Google anti-abuse thresholds.
RATE_LIMIT_ALLOC_ERR_RE = re.compile(
    r"too many requests|rate limit|(?<![0-9a-fA-F_])(?:429|412)(?![0-9a-fA-F_])|precondition failed|allocation refused|temporary usage",
    re.I,
)

# Precondition / quota-limit 412 responses: check `colab sessions` to spot active sessions or orphans.
PRECONDITION_ALLOC_ERR_RE = re.compile(
    r"(?<![0-9a-fA-F_])412(?![0-9a-fA-F_])|precondition failed|allocation refused",
    re.I,
)

# Uncertain POST outcomes where Google's backend may have provisioned a VM despite client timeout/gateway error (#263).
UNCERTAIN_ALLOC_ERR_RE = re.compile(
    r"readtimeout|read timed out|timed out|(?<![0-9a-fA-F_])(?:502|504)(?![0-9a-fA-F_])|bad gateway|gateway timeout",
    re.I,
)

# Real POST /tun/m/assign 503s hold ~30.15s server-side before Google's RPC deadline expires; >=25s confirms full server pacing.
SERVER_HOLD_THRESHOLD_S = 25.0


def brief_alloc_error(out: str, limit: int = 240) -> str:
    """Condenses `colab new` output without chopping the leading HTTP status on `[colab]` messages."""
    clean = " ".join(re.sub(r"[╭╮╰╯─│]+", " ", out).split())
    if len(clean) <= limit:
        return clean
    idx = clean.rfind("[colab]")
    if idx != -1:
        tail = clean[idx:]
        return tail if len(tail) <= limit else tail[: limit - 1].rstrip() + "…"
    return clean[-limit:]


def alloc_retry_delay(
    attempt: int,
    attempt_dt: float,
    *,
    rate_limited: bool,
    wait_gpu: bool,
    delay_scale: float = 1.0,
    consecutive_rate_limits: int = 0,
) -> float:
    """Computes jittered single-layer sleep between single-shot G4 allocation attempts.

    Applies to both Colab Remote MCP `create_runtime` and legacy `colab new`
    (`COLAB_CLI_ASSIGN_RETRIES=0`). Normal capacity failures (`FAILED_PRECONDITION` on MCP or
    503 on `POST /tun/m/assign`) often hold ~30s server-side before returning. When
    `attempt_dt >= 25s` confirms that full server hold, a short 3-6s jittered rest maximizes
    active server-window coverage (~83%) while staying strictly serialized. Fast failures (<25s)
    enforce a 42-52s cycle floor; rate-limit errors (429 / `RESOURCE_EXHAUSTED` / CLI 412)
    trigger an escalating 180-240s -> 300-420s cooldown.
    """
    scale = max(0.02, delay_scale)
    if rate_limited:
        if consecutive_rate_limits >= 2:
            return random.uniform(300.0, 420.0) * scale
        return random.uniform(180.0, 240.0) * scale
    if attempt_dt >= SERVER_HOLD_THRESHOLD_S:
        return random.uniform(3.0, 6.0) * scale
    if wait_gpu:
        target_cycle = random.uniform(42.0, 52.0)
        min_rest = random.uniform(15.0, 20.0)
        return max(min_rest, target_cycle - max(0.0, attempt_dt)) * scale
    base = min(20.0, 8.0 + 4.0 * max(0, attempt - 1))
    return random.uniform(base, base + 4.0) * scale

STEPS = (
    ("stage0", r"stage0: ", "fast local NVMe scratch detected"),
    ("plan", r"storage plan mode=", "storage layout planned"),
    ("patch", r"abliteration edit fetched", "abliteration edit downloaded"),
    ("engram_tail", r"engram tail done", "Engram SSD tail downloaded (parallel)"),
    ("model", r"backbone fetched \([^)]+\)", "model backbone downloaded"),
    ("flash_stage", r"flash staged \(", "Mistral 5 Flash staged (vfile/NVMe)"),
    ("build", r"basalt built", "Basalt built / ready"),
    ("abliterate", r"abliteration (?:applied|already applied)", "abliteration baked into weights"),
    ("engram_meta", r"engram meta patched ", "Engram meta prepared for full-RAM transcode"),
    ("wave1", r"wave fetch wave1 done", "Wave 1 VRAM experts streamed"),
    ("loaded", r"weights loaded", "model loaded onto GPU + RAM"),
    ("pinned", r"pin: ", "backbone storage punched & reclaimed"),
    ("engram_finalize", r"engram finalize ", "Engram RAM windows sized"),
    ("engram", r"engram (?:RAM windows )?done", "Engram table loaded"),
    ("engram_delta", r"engram tail delta done", "Engram SSD delta downloaded"),
    ("warm", r"first token", "warmup answer done"),
)
LATER = (
    ("loaded", "loading the model onto GPU + RAM"),
    ("pinned", "reclaiming backbone storage"),
    ("engram", "loading the Engram table"),
    ("warm", "warming up"),
)


class VmState(StrEnum):
    OFF = "off"
    STARTING = "starting"
    READY = "ready"
    STOPPING = "stopping"


class StartError(Exception):
    pass


def mmss(seconds: float) -> str:
    mins, secs = divmod(max(0, int(float(seconds))), 60)
    return f"{mins}:{secs:02d}"


def poll_interval() -> float:
    return float(os.environ.get("BASALT_COLAB_POLL_S") or os.environ.get("LLM_POLL_S") or "15")


def tunnel_health(paths: Paths, port: int, timeout: float = 10) -> bool:
    try:
        conn, r = http_call(port, "GET", "/health", headers={"Authorization": "Bearer " + read_api_key(paths)}, timeout=timeout)
        ok = r.status == 200 and b"ok" in r.read()
        conn.close()
        return ok
    except (OSError, http.client.HTTPException):
        return False


def spawn_watchdog(paths: Paths, session: str, t0: float, max_hours: float, idle_min: float) -> dict[str, Any]:
    deadline = t0 + max_hours * 3600 + min(120.0, max_hours * 180)
    args = [
        sys.executable, "-m", "basalt_colab", "_watchdog",
        session, repr(t0), repr(deadline), repr(idle_min), repr(max_hours),
    ]
    extra = {"BASALT_COLAB_HOME": str(paths.config_dir)} if os.environ.get("BASALT_COLAB_HOME") else None
    p = spawn_detached(args, extra_env=extra)
    return {"pid": p.pid, "start": proc_start(p.pid)}


def _teardown_needs_direct_fallback(paths: Paths, logger: Logger, configured: str | None = None) -> bool:
    """Returns True if a configured control_proxy is unreachable and teardown must fall back direct."""
    proxy = resolve_control_proxy(paths) if configured is None else configured
    if not proxy:
        return False
    ok, _, err = check_control_proxy_tcp(proxy, timeout=2.0)
    if ok:
        return False
    logger.log(
        f"teardown: control_proxy ({redact(proxy)}) unreachable ({err}); falling back direct to stop G4 safely"
    )
    return True


def run_watchdog(paths: Paths, session: str, t0: float, deadline: float, idle_min: float, max_hours: float) -> None:
    """Detached guard: stops the VM at hard deadline, or after idle_min once the proxy process dies."""
    logger = Logger(paths, echo=False)
    poll, orphan = max(1.0, min(30.0, idle_min * 6)), None
    while paths.session_file.exists():
        s = load_session(paths)
        if s is not None and (s.get("name") != session or abs(s.get("t0", 0) - t0) > 1e-3):
            return
        now, why = time.time(), None
        if now >= deadline:
            why = f"hard stop after {max_hours:.2f} h"
        elif s is not None:
            orphan = None if alive(s.get("serve")) else (orphan or now)
            if orphan and now - orphan >= idle_min * 60:
                why = f"proxy gone for {idle_min:.1f} min"
        if why:
            logger.log(f"watchdog {session}: {why}, stopping the VM")
            kill_rec((s or {}).get("tunnel"))
            direct = _teardown_needs_direct_fallback(paths, logger)
            for _ in range(3):
                rc_stop, _ = (
                    colab_run(["stop", "-s", session], 120, control_proxy="")
                    if direct
                    else colab_run(["stop", "-s", session], 120)
                )
                if rc_stop != 0 and not direct and resolve_control_proxy(paths):
                    logger.log(f"watchdog {session}: stop via control_proxy failed; retrying direct")
                    direct = True
                    colab_run(["stop", "-s", session], 120, control_proxy="")
                alive_now = session_alive(session, control_proxy="") if direct else session_alive(session)
                if not alive_now:
                    break
                time.sleep(5)
            mcp_still = (
                ensure_mcp_runtime_deleted(paths, s or {}, logger, proxy_url="")
                if direct
                else ensure_mcp_runtime_deleted(paths, s or {}, logger)
            )
            still_alive = (session_alive(session, control_proxy="") if direct else session_alive(session)) or mcp_still
            logger.log(f"watchdog {session}: session {'STILL ACTIVE' if still_alive else 'stopped'}")
            return
        time.sleep(max(0.2, min(poll, deadline - now)))


def drain_stderr(p: subprocess.Popen[Any], logger: Logger, on_create: Callable[[], None] | None = None) -> None:
    assert p.stderr is not None
    for raw in p.stderr:
        line = raw.decode("utf-8", "replace").strip()
        if line and not re.search(r"open failed: connect failed", line):
            logger.log("tunnel: " + line[-300:], echo=False)
            if on_create and re.search(r"\[colab\] Creating (runtime|session)", line):
                on_create()


def stop_cloud(
    paths: Paths,
    cfg: Config,
    manifest: Manifest,
    ledger: UsageLedger,
    logger: Logger,
    s: dict[str, Any] | None,
    reason: str,
    served: int = 0,
) -> tuple[bool, float | None, float | None]:
    """Kills tunnel, wipes VM secrets, stops Colab session (CLI + MCP fallback), records usage.jsonl."""
    session = (s or {}).get("name") or cfg.colab.session
    s = s or {"name": session}
    kill_rec(s.get("tunnel"))
    configured_proxy = cfg.colab.control_proxy or resolve_control_proxy(paths)
    direct = _teardown_needs_direct_fallback(paths, logger, configured=configured_proxy)
    if configured_proxy and not direct:
        rc_chk, named_chk, _ = list_colab_sessions(timeout=90)
        if rc_chk != 0:
            logger.log(
                f"down ({reason}): control_proxy ({redact(configured_proxy)}) failed during sessions check; "
                "falling back direct to stop G4 safely"
            )
            direct = True
            was_alive = session_alive(session, control_proxy="")
        else:
            was_alive = session in named_chk
    else:
        was_alive = session_alive(session, control_proxy="") if direct else session_alive(session)
    if was_alive:
        if direct:
            colab_run(
                ["exec", "-s", session, "--timeout", "50"],
                70,
                "import subprocess; subprocess.run('rm -rf /content/secrets; echo CLEANED', shell=True)",
                control_proxy="",
            )
        else:
            vmx(session, "rm -rf /content/secrets; echo CLEANED", 30)
        for _ in range(3):
            if direct:
                colab_run(["stop", "-s", session], 120, control_proxy="")
                if not session_alive(session, control_proxy=""):
                    break
            else:
                colab_run(["stop", "-s", session], 120)
                if not session_alive(session):
                    break
            time.sleep(5)
    still = session_alive(session, control_proxy="") if direct else session_alive(session)
    if s.get("mcp_runtime_name"):
        mcp_still = (
            ensure_mcp_runtime_deleted(paths, s, logger, proxy_url="")
            if direct
            else ensure_mcp_runtime_deleted(paths, s, logger)
        )
        still = still or mcp_still
    bal, _ = colab_usage(control_proxy="") if direct else colab_usage()
    alloc_t0 = s.get("allocated_ts") or s.get("t0")
    billed = was_alive or bool(s.get("mcp_runtime_name")) or (s.get("stages") or {}).get("allocated") is not None
    alloc_ts = float(alloc_t0) if (alloc_t0 is not None and billed) else None
    ran = max(0.0, time.time() - alloc_ts) if alloc_ts is not None else None
    cu = (ran / 3600.0 * manifest.g4_cu_per_hour) if ran is not None else None
    cost_str = f", ran {mmss(ran)}, about {cu:.2f} CU" if (ran is not None and cu is not None) else ""
    logger.log(
        f"down ({reason}): session {'STILL ACTIVE, run: basalt-colab down' if still else 'stopped'}, "
        f"balance {bal} CU{cost_str}"
    )
    if alloc_ts is not None and ran is not None and cu is not None:
        try:
            ledger.record(
                session=session,
                started_ts=alloc_ts,
                reason=reason,
                ran_s=ran,
                cu_est=cu,
                balance_start=s.get("balance_start"),
                balance_end=bal,
                model=s.get("model") or cfg.basalt.effective_model_alias,
                basalt_ref=s.get("basalt_ref") or cfg.basalt.ref or manifest.basalt_tag,
                served=served,
            )
        except OSError:
            pass
    if still:
        s["stopping"] = True
        save_session(paths, s)
    else:
        cleanup_local(paths, s)
    return still, cu, ran


def _file_stat_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def _env_fingerprint() -> str:
    pairs = sorted((k, v) for k, v in os.environ.items() if k.startswith("BASALT_COLAB_"))
    if not pairs:
        return ""
    raw = "\n".join(f"{k}={v}" for k, v in pairs).encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()[:16]


class Manager:
    """Colab G4 lifecycle manager inside serve: wake on demand, hold waiters, repair tunnel, auto-stop."""

    def __init__(self, paths: Paths, cfg: Config, manifest: Manifest, ledger: UsageLedger, logger: Logger) -> None:
        self.paths = paths
        self.cfg = cfg
        self.manifest = manifest
        self.ledger = ledger
        self.logger = logger
        self.cond = threading.Condition()
        self._rev = 0
        self.state: VmState = VmState.OFF
        self.steps: list[tuple[str, float, str | None]] = []
        self.attempt = 0
        self.errors: dict[int, str] = {}
        self.begun = 0.0
        self.fail_until = 0.0
        self.fail_msg = ""
        self.stop_reason: str | None = None
        self.active = 0
        self.last_activity = time.time()
        self.served = 0
        self.waiters = 0
        self.waiter_lost_at: float | None = None
        self.explicit_up = False
        self.alloc_note = ""
        self.tunnel: subprocess.Popen[Any] | None = None
        self.port: int | None = None
        self.tunnel_ok = False
        self.repairing = False
        self.sess: dict[str, Any] | None = None
        self.closing = False
        self.last_retry = 0.0
        self.tlock = threading.Lock()
        self.config_lock = threading.Lock()
        self.no_tunnel = False
        self.last_stop: dict[str, Any] | None = None
        self._last_stopped_pair: tuple[float | None, float | None] = (None, None)
        self._stats_lock = threading.Lock()
        self._stats_at = 0.0
        self._stats_cache: dict[str, Any] | None = None
        self._overrides: BootOverrides = BootOverrides()
        self._pending_basalt: BasaltConfig | None = None
        self.config_rev = 1
        self._config_stat = _file_stat_sig(paths.config_file)
        self._config_hash = _file_sha256(paths.config_file)
        self._disk_cfg_cache: tuple[tuple[int, int, str], Config | None] | None = None
        self._key_cache: tuple[tuple[int, int], str] = ((0, 0), "")
        self.restarting = False
        self._trace: BootTrace = BootTrace()

    def _bump(self) -> None:
        self._rev += 1
        self.cond.notify_all()

    def _api_key(self) -> str:
        sig = _file_stat_sig(self.paths.key_file)
        if sig == (0, 0):
            return ""
        if self._key_cache[0] == sig:
            return self._key_cache[1]
        try:
            key = read_api_key(self.paths)
        except OSError:
            return ""
        self._key_cache = (sig, key)
        return key

    def redact_text(self, text: str) -> str:
        return redact(text, self._api_key())

    def sync_config_rev(self, *, force_bump: bool = False) -> int:
        stat_sig = _file_stat_sig(self.paths.config_file)
        with self.cond:
            if not force_bump and stat_sig == self._config_stat:
                return self.config_rev
        digest = _file_sha256(self.paths.config_file)
        with self.cond:
            changed = force_bump or digest != self._config_hash
            self._config_stat = stat_sig
            if changed:
                self._config_hash = digest
                self._disk_cfg_cache = None
                self.config_rev += 1
                self._bump()
            return self.config_rev

    def _pending_cold_fields(self, running_cfg: Config, state: str, pending_basalt: BasaltConfig | None) -> list[str]:
        base = "ready" if state.startswith("ready") else state
        if base not in ("ready", "starting"):
            return []
        disk_cfg: Config | None = None
        if self.paths.config_file.is_file():
            stat_sig = _file_stat_sig(self.paths.config_file)
            cache_key = (stat_sig[0], stat_sig[1], _env_fingerprint())
            cached = self._disk_cfg_cache
            if cached is not None and cached[0] == cache_key:
                disk_cfg = cached[1]
            else:
                try:
                    disk_cfg = load_config(self.paths, apply_env=True)
                except (OSError, ConfigError):
                    disk_cfg = None
                self._disk_cfg_cache = (cache_key, disk_cfg)
        if disk_cfg is not None:
            if disk_cfg.cold_signature() == running_cfg.cold_signature():
                return []
            _, cold = diff_hot_cold(running_cfg, disk_cfg)
            return cold
        if pending_basalt is not None and pending_basalt != running_cfg.basalt:
            pending_cfg = running_cfg.clone()
            pending_cfg.basalt = pending_basalt
            _, cold = diff_hot_cold(running_cfg, pending_cfg)
            return cold
        return []

    def try_begin_restart(self) -> bool:
        with self.cond:
            if self.restarting:
                return False
            self.restarting = True
            self._bump()
            return True

    def end_restart(self) -> None:
        with self.cond:
            if self.restarting:
                self.restarting = False
                self._bump()

    def wait_event(self, last_rev: int, timeout: float) -> int:
        with self.cond:
            if self._rev == last_rev and not self.closing:
                self.cond.wait(timeout)
            return self._rev

    def ready(self) -> bool:
        return self.state is VmState.READY and self.tunnel_ok

    def enter(self) -> bool:
        with self.cond:
            if self.ready():
                self.active += 1
                self._bump()
                return True
        return False

    def leave(self, served: int = 1) -> None:
        with self.cond:
            self.active -= 1
            self.served += served
            self.last_activity = time.time()
            self._bump()

    def reload_config(self, new_cfg: Config, prev_cfg: Config | None = None) -> tuple[list[str], list[str]]:
        with self.cond:
            hot, cold = diff_hot_cold(prev_cfg or self.cfg, new_cfg)
            self.cfg.apply_hot_from(new_cfg)
            # If VM is off, cold basalt settings take effect immediately; while active, track exact pending delta.
            if self.state is VmState.OFF:
                self.cfg.basalt = new_cfg.clone().basalt
                self._pending_basalt = None
                cold = []
            else:
                self._pending_basalt = new_cfg.clone().basalt if new_cfg.basalt != self.cfg.basalt else None
            self._disk_cfg_cache = None
            self._bump()
        return hot, cold

    def acquire(
        self,
        on_tick: Callable[[int], None] | None = None,
        every: float = KEEPALIVE_S,
        explicit: bool = False,
        is_gone: Callable[[], bool] | None = None,
        overrides: BootOverrides | None = None,
        if_off: bool = False,
        from_restart: bool = False,
    ) -> str | None:
        t0 = time.time()
        tick, mine = t0 + every, None
        with self.cond:
            if if_off:
                if self.restarting:
                    return "ALREADY_RESTARTING"
                if self.state is not VmState.OFF:
                    return f"ALREADY_ACTIVE {self.state}"
                if self.closing:
                    return "proxy is shutting down"
                self.waiters += 1
                self.waiter_lost_at = None
                self.explicit_up = True
                self.fail_until = 0.0
                self._overrides = overrides or BootOverrides()
                self._begin(True, explicit=True)
                mine = self.attempt
            else:
                if explicit and self.restarting and not from_restart:
                    return "ALREADY_RESTARTING"
                self.waiters += 1
                self.waiter_lost_at = None
                if explicit:
                    self.explicit_up = True
        try:
            while True:
                if is_gone and is_gone():
                    return "client disconnected"
                with self.cond:
                    if self.ready():
                        self.active += 1
                        self._bump()
                        return None
                    if mine is not None and mine in self.errors:
                        return self.errors[mine]
                    if not explicit and mine is None and self.state in (VmState.OFF, VmState.STOPPING) and time.time() < self.fail_until:
                        return self.fail_msg
                    if self.state is VmState.OFF:
                        if self.closing:
                            return "proxy is shutting down"
                        if self.restarting and not from_restart:
                            if explicit:
                                return "ALREADY_RESTARTING"
                        else:
                            if explicit:
                                self.fail_until = 0.0
                            self._overrides = overrides or BootOverrides()
                            self._begin(True, explicit=explicit)
                    if self.state is VmState.STARTING:
                        mine = self.attempt
                        if explicit:
                            self.explicit_up = True
                    wait_s = max(0.05, tick - time.time())
                    self.cond.wait(min(0.5, wait_s) if is_gone else wait_s)
                if time.time() >= tick:
                    tick += every
                    if on_tick:
                        on_tick(int(time.time() - t0))
        finally:
            with self.cond:
                self.waiters = max(0, self.waiters - 1)
                if self.waiters == 0 and self.state is VmState.STARTING and not self.explicit_up:
                    self.waiter_lost_at = time.time()

    def wait_off(self, on_tick: Callable[[int], None] | None = None, limit: float = 900, every: float = KEEPALIVE_S) -> bool:
        t0 = time.time()
        tick = t0 + every
        while time.time() - t0 < limit:
            with self.cond:
                if self.state is VmState.OFF:
                    return self.paths.session_file.exists()
                self.cond.wait(max(0.05, tick - time.time()))
            if time.time() >= tick:
                tick += every
                if on_tick:
                    on_tick(int(time.time() - t0))
        return True

    def adopt(self) -> None:
        with self.cond:
            if self.state is VmState.OFF:
                self._begin(False, explicit=True)

    def _begin(self, new: bool, explicit: bool = False) -> None:
        self.attempt += 1
        self.state = VmState.STARTING
        if new:
            self.fail_msg = ""
        self.steps, self.stop_reason, self.no_tunnel, self.begun = [], None, False, time.time()
        self.explicit_up, self.waiter_lost_at, self.alloc_note = explicit, None, ""
        wgpu, wmin = self._overrides.resolve_wait_gpu(self.cfg)
        try:
            ab = self._overrides.resolve_alloc_backend(self.cfg)
        except ConfigError:
            ab = self.cfg.colab.alloc_backend
        self._trace = BootTrace(
            attempt=self.attempt,
            alloc_backend=ab,
            wait_gpu=wgpu,
            wait_gpu_min=wmin,
        )
        self._bump()
        threading.Thread(target=self._run_start, args=(self.attempt, new), daemon=True).start()

    def _run_fast_precondition_probe(self, attempt: int) -> None:
        try:
            rc, named, orphans = list_colab_sessions(timeout=15)
        except (OSError, RuntimeError, ValueError):
            return
        if rc != 0:
            return
        sessions = sorted(named) + [f"[?] {ep}" for ep in sorted(orphans)]
        with self.cond:
            if self.closing or self._trace.attempt != attempt:
                return
            self._trace.active_sessions = sessions
            self._trace.active_sessions_checked = True
            self._bump()

    def _check_stop(self) -> None:
        if self.stop_reason:
            raise StartError(f"start cancelled ({self.stop_reason})")

    def _run_start(self, attempt: int, new: bool) -> None:
        try:
            ok, err = self._start(new), None
        except (StartError, ConfigError) as e:
            ok, err = False, str(e)
        except Exception as e:
            ok, err = False, f"internal error: {e!r}"
        probe_needed = False
        safe_err = self.redact_text(err) if err is not None else None
        with self.cond:
            self.alloc_note = ""
            if ok and not self.stop_reason:
                self.state, self.tunnel_ok, self.last_activity, self.fail_msg = VmState.READY, True, time.time(), ""
                self._bump()
                return
            if ok:
                safe_err = f"start cancelled ({self.stop_reason})"
            if safe_err is None:
                self.state = VmState.OFF
                if self._pending_basalt is not None:
                    self.cfg.basalt = self._pending_basalt
                    self._pending_basalt = None
                self._bump()
                return
            self.errors[attempt], self.fail_msg, self.fail_until = safe_err, safe_err, time.time() + FAIL_COOLDOWN
            self.state = VmState.STOPPING
            probe_needed = self._trace.attempt == attempt and should_probe_fast_precondition(safe_err, self._trace)
            self._bump()
        self.logger.log("start failed: " + safe_err)
        self._stop("start failed")
        if probe_needed:
            threading.Thread(target=self._run_fast_precondition_probe, args=(attempt,), daemon=True).start()

    def request_stop(self, reason: str, only_idle: bool = False) -> None:
        with self.cond:
            if only_idle and not (
                self.state is VmState.READY
                and self.active == 0
                and time.time() - self.last_activity > self.cfg.colab.idle_min * 60
            ):
                return
            if self.state is VmState.STARTING:
                self.stop_reason = reason
                self._bump()
                return
            if self.state is VmState.STOPPING or (self.state is VmState.OFF and not self.paths.session_file.exists()):
                return
            self.state = VmState.STOPPING
            self._bump()
        self.logger.log(f"stopping the VM ({reason})")
        threading.Thread(target=self._stop, args=(reason,), daemon=True).start()

    def pop_last_stopped(self) -> tuple[float | None, float | None]:
        pair = self._last_stopped_pair
        self._last_stopped_pair = (None, None)
        return pair

    def _stop(self, reason: str) -> None:
        with self.tlock:
            self.no_tunnel = True
            self._kill_tunnel()
        try:
            _, cu, ran = stop_cloud(
                self.paths, self.cfg, self.manifest, self.ledger, self.logger,
                load_session(self.paths), reason, served=self.served,
            )
            self._last_stopped_pair = (cu, ran)
            self.last_stop = {"reason": reason, "cu": cu, "ran": ran, "at": time.time()}
        except Exception as e:
            self.logger.log(f"stop failed: {e!r}")
        with self.cond:
            self.state, self.tunnel_ok, self.sess, self.alloc_note = VmState.OFF, False, None, ""
            if self._pending_basalt is not None:
                self.cfg.basalt = self._pending_basalt
                self._pending_basalt = None
            self._stats_cache = None
            self._bump()

    def _stage(self, s: dict[str, Any], key: str, t0: float) -> None:
        s["stages"][key] = round(time.time() - t0, 1)
        save_session(self.paths, s)

    def activity(self) -> str:
        done = {key for key, _, _ in self.steps}
        if "allocated" not in done:
            return self.alloc_note or "allocating a G4 GPU"
        if "uploaded" not in done:
            return "uploading the boot files"
        is_m5 = self.cfg.basalt.is_mistral5 or ("flash_stage" in done)
        model_done = ("model" in done) or ("flash_stage" in done)
        todo: list[str] = []
        if not model_done:
            todo.append("staging Mistral 5 Flash" if is_m5 else "downloading the model")
        if "build" not in done:
            todo.append("preparing Basalt")
        later = [item for item in LATER if not (is_m5 and item[0] == "engram")]
        rest = [w for k, w in later if k not in done]
        todo = [] if len(rest) < len(later) else todo
        return " and ".join(todo) if todo else rest[0] if rest else "opening the endpoint"

    def _start(self, new: bool) -> bool:
        session = self.cfg.colab.session
        s = load_session(self.paths)
        rc_s, named_sessions, baseline_orphans = list_colab_sessions()
        if rc_s == 0 and session in named_sessions:
            self.logger.log(f"session {session} is running, adopting it")
            s = s or {
                "name": session,
                "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "t0": time.time(),
                "allocated_ts": time.time(),
                "stages": {},
            }
            s.pop("stopping", None)
            s["serve"] = me()
            if not alive(s.get("watchdog")):
                s["watchdog"] = spawn_watchdog(
                    self.paths, session, float(s["t0"]), self.cfg.colab.max_hours, self.cfg.colab.idle_min
                )
            save_session(self.paths, s)
            self.sess = s
            with self.cond:
                self.steps += [("allocated", time.time(), None), ("uploaded", time.time(), None)]
                self._bump()
            self._await_ready(s, adopted=True)
        elif not new:
            if s:
                cleanup_local(self.paths, s)
                self.logger.log(f"cleaned up state of the stopped session {session}")
            return False
        else:
            if s:
                cleanup_local(self.paths, s)
            s = self._launch(baseline_orphans=baseline_orphans)
            self._await_ready(s, adopted=False)
        return True

    def _sleep_cancelable(self, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            self._check_stop()
            time.sleep(min(0.5, max(0.05, end - time.time())))

    def _handover_mcp_runtime(
        self,
        *,
        client: ColabMcpClient,
        bridge: ColabCliBridge,
        quota_project: str,
        session: str,
        rt: dict[str, Any],
        s: dict[str, Any],
        baseline_endpoints: set[str],
    ) -> None:
        """Registers an MCP-allocated G4 runtime in google-colab-cli and verifies native CLI takeover."""
        if not rt.get("connectionInfo") and rt.get("name"):
            g_res = client.get_runtime(quota_project, str(rt["name"]), timeout=30.0)
            if g_res.http_status == 200 and not g_res.is_error and g_res.structured.get("connectionInfo"):
                rt = g_res.structured
        rt_name = str(rt.get("name") or "")
        s["alloc_backend"] = "mcp"
        s["mcp_runtime_name"] = rt_name
        s["mcp_quota_project"] = quota_project
        save_session(self.paths, s)

        def _cleanup_on_abort() -> None:
            colab_run(["stop", "-s", session], 60)
            if rt_name:
                client.delete_runtime(quota_project, rt_name, timeout=30.0)

        try:
            self._check_stop()
            info = bridge.register_session(
                session,
                rt,
                accelerator="G4",
                shape="SHAPE_STANDARD",
                baseline_endpoints=sorted(baseline_endpoints),
            )
            s["mcp_endpoint"] = info["endpoint"]
            s["mcp_token_expires_at"] = info.get("expire_time", "")
            save_session(self.paths, s)
            self._check_stop()
            rc, out = colab_run(["exec", "-s", session, "--timeout", "45"], 60, "print('CLI_TAKEOVER_OK')")
            if rc != 0 or "CLI_TAKEOVER_OK" not in out:
                raise StartError(f"colab CLI takeover check failed after MCP allocation (rc={rc}): {out.strip()[-200:]}")
            self.logger.log(
                f"MCP G4 allocated ({rt_name}, endpoint={info['endpoint']}) and handed over to colab CLI [{session}]"
            )
        except BaseException:
            _cleanup_on_abort()
            raise

    def _alloc_via_mcp(
        self,
        *,
        cfg: Config,
        session: str,
        s: dict[str, Any],
        alloc_backend: str,
        wait_gpu: bool,
        wait_limit_min: float,
        alloc_start: float,
        deadline: float | None,
        max_attempts: int | None,
        delay_scale: float,
        baseline_endpoints: set[str],
        control_proxy: str | None = None,
    ) -> bool:
        """Allocates a G4 via Colab Remote MCP and hands over natively to google-colab-cli.

        Returns True on success, False to fall back to legacy `colab new` (only in `auto` mode),
        or raises StartError on permanent/exhausted/orphan/cancelled failures.
        """
        try:
            client, bridge, quota_project, _ = (
                prepare_mcp_client(self.paths, cfg, proxy_url=control_proxy)
                if control_proxy is not None
                else prepare_mcp_client(self.paths, cfg)
            )
        except (McpUnavailableError, McpAuthError, McpError) as exc:
            if alloc_backend == "auto":
                self.logger.log(f"MCP allocator unavailable ({exc}); falling back to colab CLI")
                return False
            raise StartError(f"MCP allocation unavailable: {exc}") from exc

        self.logger.log(f"allocating G4 via Colab Remote MCP (quota_project={quota_project})")
        with self.cond:
            self._trace.channel = "mcp"
        ok_base, base_rts, _ = client.list_runtimes(quota_project, timeout=30.0)
        baseline_names = {str(r.get("name")) for r in base_rts if r.get("name")} if ok_base else set()

        attempt = 0
        consecutive_rl = 0
        pending_request_id = ""
        while True:
            self._check_stop()
            req_id = pending_request_id or str(uuid.uuid4())
            res = client.create_runtime(
                quota_project,
                request_id=req_id,
                accelerator="G4",
                shape="SHAPE_STANDARD",
                timeout=120.0,
            )
            kind = classify_mcp_error(res)
            if kind is McpErrorKind.OK and (res.structured.get("connectionInfo") or res.structured.get("name")):
                self._handover_mcp_runtime(
                    client=client,
                    bridge=bridge,
                    quota_project=quota_project,
                    session=session,
                    rt=res.structured,
                    s=s,
                    baseline_endpoints=baseline_endpoints,
                )
                with self.cond:
                    self.alloc_note = ""
                    self._bump()
                return True

            attempt += 1
            brief = " ".join(res.text.split())[-240:] or f"HTTP {res.http_status}"
            if kind is McpErrorKind.UNAVAILABLE_BACKEND:
                if alloc_backend == "auto":
                    self.logger.log(f"MCP create_runtime unavailable ({brief}); falling back to colab CLI")
                    return False
                api_key = self._api_key()
                with self.cond:
                    self._trace.record_alloc_failure(
                        channel="mcp",
                        elapsed_s=res.elapsed_s,
                        kind=str(kind),
                        brief=brief,
                        api_key=api_key,
                    )
                    self._bump()
                raise StartError(f"MCP allocation rejected ({brief})")

            rate_limited = kind is McpErrorKind.RATE_LIMIT
            if kind is McpErrorKind.DEADLINE:
                # Preserve the exact requestId so retry waits on the in-flight creation without duplicating it.
                pending_request_id = req_id
                consecutive_rl = 0
            else:
                pending_request_id = ""
                consecutive_rl = consecutive_rl + 1 if rate_limited else 0

            api_key = self._api_key()
            with self.cond:
                self._trace.record_alloc_failure(
                    channel="mcp",
                    elapsed_s=res.elapsed_s,
                    kind=str(kind),
                    brief=brief,
                    api_key=api_key,
                )
                self._bump()
            self.logger.log(
                f"MCP allocation attempt {attempt} failed in {res.elapsed_s:.1f}s ({kind}"
                f"{f', rate-limit cooldown #{consecutive_rl}' if rate_limited else ''}): {brief}"
            )
            self._check_stop()

            if kind in (McpErrorKind.DEADLINE, McpErrorKind.UNCERTAIN):
                ok_chk, rts_now, _ = client.list_runtimes(quota_project, timeout=30.0)
                if ok_chk:
                    new_rts = [r for r in rts_now if str(r.get("name") or "") not in baseline_names]
                    for rt in new_rts:
                        spec = rt.get("runtimeSpec") or {}
                        if spec.get("accelerator") == "G4":
                            self.logger.log(
                                f"MCP allocation attempt {attempt} reconciled via list_runtimes: {rt.get('name')}"
                            )
                            self._handover_mcp_runtime(
                                client=client,
                                bridge=bridge,
                                quota_project=quota_project,
                                session=session,
                                rt=rt,
                                s=s,
                                baseline_endpoints=baseline_endpoints,
                            )
                            with self.cond:
                                self.alloc_note = ""
                                self._bump()
                            return True
                    if new_rts:
                        names = ", ".join(str(r.get("name") or "?") for r in new_rts)
                        raise StartError(
                            f"MCP allocation timed out or failed after provisioning unexpected runtime(s) {names} "
                            "(aborting to avoid leaking compute units)"
                        )

            is_permanent = kind in (McpErrorKind.PERMANENT, McpErrorKind.AUTH)
            hit_attempts = max_attempts is not None and attempt >= max_attempts
            hit_deadline = deadline is not None and time.time() >= deadline
            if is_permanent or hit_attempts or hit_deadline:
                raise StartError("no G4 GPU from Colab MCP (none free, or plan has no compute units): " + brief[-200:])

            wait_s = alloc_retry_delay(
                attempt,
                res.elapsed_s,
                rate_limited=rate_limited,
                wait_gpu=wait_gpu,
                delay_scale=delay_scale,
                consecutive_rate_limits=consecutive_rl,
            )
            elapsed_s = time.time() - alloc_start
            cap_note = f" / {wait_limit_min:g}m" if (wait_gpu and wait_limit_min > 0) else ""
            rl_note = ", cooldown" if rate_limited else ""
            with self.cond:
                self.alloc_note = (
                    f"waiting for G4 GPU via MCP (attempt {attempt + 1}, elapsed {mmss(elapsed_s)}{cap_note}{rl_note}, retry in {max(1, int(wait_s))}s)"
                )
                self._bump()
            self._sleep_cancelable(wait_s)

    def _launch(self, *, baseline_orphans: set[str] | None = None) -> dict[str, Any]:
        with self.cond:
            if self._pending_basalt is not None:
                self.cfg.basalt = self._pending_basalt
                self._pending_basalt = None
        cfg = self.cfg
        session = cfg.colab.session
        try:
            applied = self._overrides.apply_to(cfg, manifest=self.manifest)
            cfg.basalt = applied.basalt
            env_vars = cfg.boot_vars(manifest=self.manifest)
            alloc_backend = self._overrides.resolve_alloc_backend(cfg)
            control_proxy = self._overrides.resolve_control_proxy(cfg)
        except ConfigError as e:
            raise StartError(str(e)) from e
        proxy_ov: str | None = control_proxy if self._overrides.control_proxy is not None else None
        if control_proxy:
            ok_p, _, err_p = check_control_proxy_tcp(control_proxy, timeout=3.0)
            if not ok_p:
                raise StartError(f"control_proxy unreachable ({redact(control_proxy)}): {err_p}")
        try:
            missing = missing_vm_files(self.paths.vm_dir)
        except OSError as e:
            raise StartError(f"cannot read vm/ ({self.paths.vm_dir}): {e}") from e
        if missing:
            raise StartError("vm/ is incomplete, missing: " + ", ".join(missing))
        for p in (self.paths.key_file, self.paths.ssh_key):
            if not p.exists():
                raise StartError(f"missing {p}; run: basalt-colab setup")
        bal, _ = colab_usage(control_proxy=proxy_ov) if proxy_ov is not None else colab_usage()
        if bal is None:
            raise StartError("the Colab CLI cannot read your balance (login expired?); run: basalt-colab setup")
        wait_gpu, wait_limit_min = self._overrides.resolve_wait_gpu(cfg)
        with self.cond:
            self._trace.balance_cu = bal
            self._trace.alloc_backend = alloc_backend
            self._trace.wait_gpu = wait_gpu
            self._trace.wait_gpu_min = wait_limit_min
        if bal < cfg.colab.min_balance:
            raise StartError(f"Colab balance {bal:.2f} compute units is below min_balance {cfg.colab.min_balance:.0f}")
        self._check_stop()
        t0 = time.time()
        model_id = cfg.basalt.effective_model_alias
        s: dict[str, Any] = {
            "name": session,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "balance_start": bal,
            "t0": t0,
            "stages": {},
            "serve": me(),
            "model": model_id,
            "quant": cfg.basalt.quant,
            "basalt_ref": env_vars.get("BASALT_REF") or self.manifest.basalt_tag,
            "alloc_backend": alloc_backend,
            "cold_signature": cfg.cold_signature(),
        }
        save_session(self.paths, s)
        s["watchdog"] = spawn_watchdog(self.paths, session, t0, cfg.colab.max_hours, cfg.colab.idle_min)
        save_session(self.paths, s)
        self.sess = s
        proxy_note = f", proxy {redact(control_proxy)}" if control_proxy else ""
        self.logger.log(
            f"up: {model_id} ({cfg.describe_engine()}, {cfg.describe_uncensor()}), balance {bal:.2f} CU, "
            f"alloc {alloc_backend}{proxy_note}, hard stop {cfg.colab.max_hours:.1f} h, idle stop {cfg.colab.idle_min:.1f} min"
        )
        alloc_start = time.time()
        if wait_gpu:
            deadline = None if wait_limit_min <= 0 else alloc_start + wait_limit_min * 60.0
            max_attempts = None
        else:
            deadline = alloc_start + 300.0
            max_attempts = 4
        delay_scale = min(1.0, poll_interval() / 15.0)
        known_orphans = set(baseline_orphans or ())

        allocated_via_mcp = False
        if alloc_backend in ("auto", "mcp"):
            allocated_via_mcp = self._alloc_via_mcp(
                cfg=cfg,
                session=session,
                s=s,
                alloc_backend=alloc_backend,
                wait_gpu=wait_gpu,
                wait_limit_min=wait_limit_min,
                alloc_start=alloc_start,
                deadline=deadline,
                max_attempts=max_attempts,
                delay_scale=delay_scale,
                baseline_endpoints=known_orphans,
                control_proxy=proxy_ov,
            )

        if not allocated_via_mcp:
            s["alloc_backend"] = "cli"
            save_session(self.paths, s)
            with self.cond:
                self._trace.channel = "cli"
            alloc_env = {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "90"}
            out = ""
            attempt = 0
            consecutive_rl = 0
            while True:
                att_t0 = time.monotonic()
                rc, out = (
                    colab_run(["new", "-s", session, "--gpu", "G4"], 120, extra_env=alloc_env, control_proxy=proxy_ov)
                    if proxy_ov is not None
                    else colab_run(["new", "-s", session, "--gpu", "G4"], 120, extra_env=alloc_env)
                )
                attempt_dt = time.monotonic() - att_t0
                if rc == 0 and "READY" in out:
                    with self.cond:
                        self.alloc_note = ""
                        self._bump()
                    break
                attempt += 1
                rate_limited = bool(RATE_LIMIT_ALLOC_ERR_RE.search(out))
                is_precond = bool(PRECONDITION_ALLOC_ERR_RE.search(out))
                is_uncertain = rc == 124 or bool(UNCERTAIN_ALLOC_ERR_RE.search(out))
                is_permanent = bool(PERMANENT_ALLOC_ERR_RE.search(out))
                consecutive_rl = consecutive_rl + 1 if rate_limited else 0
                if rate_limited:
                    cli_kind = "rate_limit"
                elif is_precond:
                    cli_kind = "precondition"
                elif is_uncertain:
                    cli_kind = "uncertain"
                elif is_permanent:
                    cli_kind = "permanent"
                else:
                    cli_kind = "capacity"
                brief_short = brief_alloc_error(out, 240)
                api_key = self._api_key()
                with self.cond:
                    self._trace.record_alloc_failure(
                        channel="cli",
                        elapsed_s=attempt_dt,
                        kind=cli_kind,
                        brief=brief_short,
                        api_key=api_key,
                    )
                    self._bump()
                self.logger.log(
                    f"allocation attempt {attempt} failed in {attempt_dt:.1f}s"
                    f"{f' (rate-limit cooldown #{consecutive_rl})' if rate_limited else ''}: {brief_alloc_error(out, 360)}"
                )
                self._check_stop()
                if is_uncertain or is_precond:
                    rc_chk, named_now, orphans_now = list_colab_sessions(timeout=30)
                    if rc_chk == 0:
                        if session in named_now:
                            self.logger.log(f"allocation attempt {attempt} reconciled via colab sessions: [{session}] is active")
                            with self.cond:
                                self.alloc_note = ""
                                self._bump()
                            break
                        new_orphans = sorted(orphans_now - known_orphans)
                        if new_orphans:
                            ep_hint = (
                                f"`colab stop -s {new_orphans[0]}`"
                                if len(new_orphans) == 1
                                else "`colab sessions` / `colab stop -s <endpoint>`"
                            )
                            raise StartError(
                                "Colab allocation timed out or failed after provisioning an unmanaged orphan runtime "
                                f"[?] {', '.join(new_orphans)} (aborting to avoid leaking compute units; "
                                f"check `colab sessions`, stop via {ep_hint}, or terminate it in https://colab.research.google.com/)"
                            )
                        if is_precond:
                            all_active = sorted(named_now) + [f"[?] {ep}" for ep in sorted(orphans_now)]
                            with self.cond:
                                self._trace.active_sessions = all_active
                                self._trace.active_sessions_checked = True
                                self._bump()
                            if named_now:
                                self.logger.log(
                                    f"412 precondition failed while other Colab session(s) are active: {', '.join(sorted(named_now))}"
                                )
                if attempt == 3 and not rate_limited and not is_uncertain:
                    self.logger.log(
                        "hint: repeated 503s usually mean regional G4 capacity is full; if this is a brand-new or "
                        "newly entitled Colab account, open https://colab.research.google.com/ once in a browser to accept TOS"
                    )
                hit_attempts = max_attempts is not None and attempt >= max_attempts
                hit_deadline = deadline is not None and time.time() >= deadline
                if is_permanent or hit_attempts or hit_deadline:
                    raise StartError("no G4 GPU from Colab (none free, or plan has no compute units): " + brief_short)
                wait_s = alloc_retry_delay(
                    attempt,
                    attempt_dt,
                    rate_limited=rate_limited,
                    wait_gpu=wait_gpu,
                    delay_scale=delay_scale,
                    consecutive_rate_limits=consecutive_rl,
                )
                elapsed_s = time.time() - alloc_start
                cap_note = f" / {wait_limit_min:g}m" if (wait_gpu and wait_limit_min > 0) else ""
                rl_note = ", cooldown" if rate_limited else ""
                with self.cond:
                    self.alloc_note = (
                        f"waiting for G4 GPU (attempt {attempt + 1}, elapsed {mmss(elapsed_s)}{cap_note}{rl_note}, retry in {max(1, int(wait_s))}s)"
                    )
                    self._bump()
                self._sleep_cancelable(wait_s)
        s["allocated_ts"] = time.time()
        self._stage(s, "allocated", t0)
        via_str = " via MCP" if allocated_via_mcp else ""
        self.logger.log(f"G4 allocated{via_str} after {s['stages']['allocated']:.0f} s")
        with self.cond:
            self.steps.append(("allocated", time.time(), f"G4 GPU allocated{via_str}"))
            self._bump()
        bundle = self.paths.state_dir / "bundle.tgz"
        try:
            build_bundle(self.paths, bundle)
            rc, out = colab_run(["upload", "-s", session, str(bundle), "/content/bundle.tgz"], 120)
        finally:
            try:
                bundle.unlink()
            except OSError:
                pass
        if rc != 0 or "Upload failed" in out:
            raise StartError("bundle upload failed: " + out.strip()[-200:])
        self._check_stop()
        rc, out = vmx(session, boot_cmd(env_vars), 60)
        if "BOOT_STARTED" not in out:
            raise StartError("boot start failed: " + out.strip()[-300:])
        self._stage(s, "boot_started", t0)
        with self.cond:
            self.steps.append(("uploaded", time.time(), None))
            self._bump()
        self.logger.log(f"boot started on GPU VM after {s['stages']['boot_started']:.0f} s; ready in ~2-3 minutes")
        return s

    def _await_ready(self, s: dict[str, Any], adopted: bool) -> None:
        session = self.cfg.colab.session
        poll_s = poll_interval()
        health_s = min(1.0, poll_s)
        t0, seen, fails, spawns, next_tl = time.time(), 0, 0, 0, time.time()
        box: list[tuple[int, str]] | None = None
        base = float(s.get("t0", t0)) + float(s.get("stages", {}).get("boot_started", 0))
        kill_rec(s.get("tunnel"))
        while time.time() - t0 < BOOT_TIMEOUT:
            if box is None and time.time() >= next_tl:
                next_tl, box = time.time() + poll_s, []
                threading.Thread(target=lambda b=box: b.append(vm_timeline(session)), daemon=True).start()
            if box:
                (rc, out), box = box[0], None
                if rc != 0:
                    self.logger.log(f"vm timeline read failed (rc {rc})", echo=False)
                lines = [ln for ln in out.splitlines() if re.match(r"^\d+s ", ln)]
                if adopted and rc == 0 and not lines:
                    raise StartError(f"running session {session} has no boot timeline")
                adopted, fails = False, (0 if rc == 0 else fails + 1)
                if fails >= 5 and not session_alive(session):
                    raise StartError("the VM disappeared during boot")
                seen = self._take(lines, seen, base)
                bad = [ln for ln in lines if re.search(r"FAILED|died|GUARD|\[PATCH FAIL\]", ln)]
                if bad:
                    raise StartError("boot failed on VM: " + bad[0])
            if self.tunnel is None or self.tunnel.poll() is not None:
                if spawns and (spawns >= 5 or not session_alive(session)):
                    raise StartError("tunnel kept failing or the VM disappeared during boot")
                self._kill_tunnel()
                self._spawn_tunnel(s)
                spawns += 1
            elif self.port is not None and tunnel_health(self.paths, self.port, timeout=5):
                rc, out = vm_timeline(session)
                self._take([ln for ln in out.splitlines() if re.match(r"^\d+s ", ln)], seen, base)
                self._stage(s, "endpoint_ready", float(s.get("t0", t0)))
                self.logger.log(f"READY after {time.time() - float(s.get('t0', t0)):.0f} s (stages {s['stages']})")
                return
            self._check_stop()
            time.sleep(health_s)
        raise StartError(f"boot did not finish in {BOOT_TIMEOUT // 60} min")

    def _take(self, lines: list[str], seen: int, base: float) -> int:
        added = False
        for ln in lines[seen:]:
            self.logger.log("  vm " + ln)
            if VM_ERROR_LINE_RE.search(ln):
                api_key = self._api_key()
                with self.cond:
                    self._trace.record_vm_error(ln, api_key=api_key)
            m = re.match(r"^(\d+)s \S+ (.*)$", ln)
            if m is None:
                continue
            for key, rx, label in STEPS:
                if re.match(rx, m.group(2)):
                    with self.cond:
                        self.steps.append((key, min(base + int(m.group(1)), time.time()), label))
                    added = True
        if added:
            with self.cond:
                self._bump()
        return max(seen, len(lines))

    def _spawn_tunnel(self, s: dict[str, Any]) -> None:
        port = pick_port()
        with self.tlock:
            if self.no_tunnel:
                raise StartError("stop in progress")
            try:
                p = subprocess.Popen(
                    ssh_cmd(self.cfg.colab.session, self.paths.ssh_key, port),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    env=colab_env(include_proxy=False),
                    creationflags=CHILD_FLAGS,
                    start_new_session=not IS_WIN,
                )
            except OSError as e:
                raise StartError(f"cannot run ssh: {e}") from e
            self.tunnel, self.port = p, port
        threading.Thread(target=drain_stderr, args=(p, self.logger, self._auto_created), daemon=True).start()
        s["tunnel"] = {"pid": p.pid, "start": proc_start(p.pid), "port": port}
        save_session(self.paths, s)

    def _auto_created(self) -> None:
        session = self.cfg.colab.session
        self.logger.log(f"ALERT: colab ssh --proxy-mode created a new session {session}; stopping it")
        threading.Thread(target=colab_run, args=(["stop", "-s", session], 120), daemon=True).start()
        self.request_stop("tunnel created a session")

    def _kill_tunnel(self) -> None:
        p, self.tunnel = self.tunnel, None
        if p and p.poll() is None:
            kill_tree(p.pid)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                kill_tree(p.pid, hard=True)

    def _tunnel_up(self, s: dict[str, Any]) -> bool:
        self._spawn_tunnel(s)
        t1 = time.time()
        while time.time() - t1 < 60:
            if self.port is not None and tunnel_health(self.paths, self.port):
                return True
            if self.tunnel is None or self.tunnel.poll() is not None:
                break
            self._check_stop()
            time.sleep(1)
        self._kill_tunnel()
        return False

    def _repair(self) -> None:
        try:
            self.logger.log("tunnel exited, checking the session")
            session = self.cfg.colab.session
            s = self.sess or load_session(self.paths) or {"name": session}
            if s.get("mcp_runtime_name"):
                if refresh_mcp_session_token(self.paths, s, self.logger):
                    save_session(self.paths, s)
            reason = "session gone"
            if session_alive(session):
                reason = "tunnel failed 3 times"
                for _ in range(3):
                    if self.state is not VmState.READY:
                        return
                    if self._tunnel_up(s):
                        with self.cond:
                            self.tunnel_ok = True
                            self._bump()
                        self.logger.log("tunnel restored")
                        return
            self.logger.log(f"gpu vm unreachable ({reason})")
            self.request_stop(reason)
        except Exception as e:
            self.logger.log(f"tunnel repair failed: {e!r}")
            self.request_stop("tunnel repair failed")
        finally:
            self.repairing = False

    def tunnel_failed(self) -> bool:
        p = self.tunnel
        if p is None or p.poll() is None:
            return False
        self._start_repair()
        t0 = time.time()
        with self.cond:
            while self.state is VmState.READY and not self.tunnel_ok and time.time() - t0 < 90:
                self.cond.wait(1)
            return self.ready()

    def _start_repair(self) -> None:
        with self.cond:
            if self.state is not VmState.READY or self.repairing:
                return
            self.repairing, self.tunnel_ok = True, False
            self._bump()
        threading.Thread(target=self._repair, daemon=True).start()

    def event_rev(self) -> int:
        with self.cond:
            return self._rev

    def monitor(self) -> None:
        while True:
            time.sleep(0.5)
            now = time.time()
            with self.cond:
                st, s, p = self.state, self.sess, self.tunnel
                max_h = self.cfg.colab.max_hours
                idle_m = self.cfg.colab.idle_min
                orphan_s = self.cfg.colab.orphan_boot_s
                orphan_boot = (
                    st is VmState.STARTING
                    and not self.explicit_up
                    and self.waiters == 0
                    and self.waiter_lost_at is not None
                    and now - self.waiter_lost_at > orphan_s
                )
            if st in (VmState.STARTING, VmState.READY) and s and now > float(s.get("t0", now)) + max_h * 3600:
                self.request_stop(f"hard stop after {max_h:.2f} h")
            elif orphan_boot:
                self.request_stop("all waiting clients disconnected")
            elif st is VmState.READY:
                self.request_stop(f"idle {idle_m:.1f} min", only_idle=True)
                if p is not None and p.poll() is not None:
                    self._start_repair()
            elif st is VmState.OFF and self.paths.session_file.exists() and now - self.last_retry > 60:
                self.last_retry = now
                self.request_stop("retrying the stop")

    def shutdown(self) -> None:
        with self.cond:
            self.closing = True
            self._bump()
            busy = self.state is not VmState.OFF or self.paths.session_file.exists()
        if busy:
            self.logger.log("proxy exiting: stopping the VM first (Ctrl+C again leaves it to the watchdog)")
            self.request_stop("proxy exit")
            self.wait_off()

    def basalt_stats(self) -> dict[str, Any] | None:
        """Cached live snapshot from Basalt /status and /metrics (never blocks inference lock)."""
        if not self.ready() or not self.port:
            return None
        with self._stats_lock:
            now = time.time()
            if self._stats_cache is not None and now - self._stats_at < 0.8:
                return self._stats_cache
            port = self.port
            key = self._api_key()
            if not key:
                return None
            hdrs = {"Authorization": "Bearer " + key}
            out: dict[str, Any] = {}
            for ep in ("/status", "/metrics"):
                try:
                    conn, r = http_call(port, "GET", ep, headers=hdrs, timeout=1.2)
                    raw = r.read() if r.status == 200 else b""
                    conn.close()
                    if raw:
                        import json

                        data = json.loads(raw)
                        if ep == "/status" and isinstance(data, dict):
                            out["busy"] = bool(data.get("busy"))
                            if data.get("tokens_per_s") is not None:
                                out["live_tok_s"] = data["tokens_per_s"]
                            elif data.get("tokens_per_s_mean") is not None:
                                out["live_tok_s"] = data["tokens_per_s_mean"]
                        elif ep == "/metrics" and isinstance(data, dict):
                            live = data.get("live") or {}
                            if live.get("queued") is not None:
                                out["queued"] = live["queued"]
                            reqs = data.get("requests") or []
                            last = next(
                                (x for x in reqs if isinstance(x, dict) and x.get("decode_tok_s") is not None),
                                None,
                            )
                            if last:
                                out["last_tok_s"] = last.get("decode_tok_s")
                                out["hit_rate"] = last.get("hit_rate")
                                out["pcie_share"] = last.get("pcie_share")
                                out["draft_len"] = last.get("draft_len")
                except (OSError, ValueError, http.client.HTTPException):
                    pass
            self._stats_at = time.time()
            self._stats_cache = out or None
            return self._stats_cache

    def status(self) -> dict[str, Any]:
        cfg_rev = self.sync_config_rev()
        basalt = self.basalt_stats()
        api_key = self._api_key()
        with self.cond:
            s = self.sess or {}
            state: str = "ready (tunnel reconnecting)" if self.state is VmState.READY and not self.tunnel_ok else str(self.state)
            alloc_ts = s.get("allocated_ts")
            ran = (time.time() - float(alloc_ts)) if (alloc_ts and self.state is not VmState.OFF) else None
            cu = (ran / 3600.0 * self.manifest.g4_cu_per_hour) if ran is not None else None
            steps_view = [
                {"key": k, "elapsed_s": max(0, int(at - self.begun)), "label": lbl}
                for k, at, lbl in self.steps
                if lbl
            ]
            running_cfg = self.cfg.clone()
            pending_basalt = self._pending_basalt
            trace_snap = self._trace.snapshot()
            fail_msg = self.fail_msg
            is_pre_alloc = self.state is VmState.STARTING and not any(k == "allocated" for k, _, _ in self.steps)
            res: dict[str, Any] = {
                "state": state,
                "stage": self.activity() if self.state is VmState.STARTING else "",
                "steps": steps_view,
                "session": running_cfg.colab.session,
                "model_family": running_cfg.basalt.model,
                "model": running_cfg.basalt.effective_model_alias,
                "quant": running_cfg.basalt.quant,
                "max_context": running_cfg.basalt.max_context,
                "kv": running_cfg.basalt.kv,
                "kv_resident": running_cfg.basalt.effective_kv_resident,
                "vision": running_cfg.basalt.vision,
                "max_running": running_cfg.basalt.max_running,
                "routing_mode": running_cfg.basalt.routing_mode,
                "answer_room": running_cfg.basalt.answer_room,
                "vram_reserve_mib": running_cfg.basalt.vram_reserve_mib,
                "uncensor_scale": running_cfg.basalt.uncensor_scale,
                "uncensor": running_cfg.describe_uncensor(),
                "basalt_ref": running_cfg.basalt.ref or self.manifest.basalt_tag,
                "engine_summary": running_cfg.describe_engine(),
                "active": self.active,
                "served": self.served,
                "ran": ran,
                "cu": cu,
                "g4_cu_per_hour": self.manifest.g4_cu_per_hour,
                "last_stop": self.last_stop,
                "idle_s": round(time.time() - self.last_activity),
                "idle_stop_min": running_cfg.colab.idle_min,
                "max_hours": running_cfg.colab.max_hours,
                "effort": running_cfg.basalt.effort,
                "wait_gpu": running_cfg.colab.wait_gpu,
                "wait_gpu_min": running_cfg.colab.wait_gpu_min,
                "alloc_backend": s.get("alloc_backend") or running_cfg.colab.alloc_backend,
                "control_proxy": redact(running_cfg.colab.control_proxy) or None,
                "mcp_runtime_name": s.get("mcp_runtime_name"),
                "mcp_quota_project": s.get("mcp_quota_project"),
                "strict_model": running_cfg.proxy.strict_model,
                "started": s.get("started"),
                "stages": s.get("stages"),
                "last_error": fail_msg or None,
                "config_rev": cfg_rev,
                "restarting": self.restarting,
                "pid": os.getpid(),
                "basalt": basalt,
            }
        pending_cold = self._pending_cold_fields(running_cfg, state, pending_basalt)
        res["config_restart_required"] = bool(pending_cold)
        res["pending_cold_fields"] = pending_cold
        res["alloc_diag"] = build_alloc_diag(trace_snap) if is_pre_alloc else None
        res["last_error_info"] = (
            classify_error(
                fail_msg,
                trace_snap,
                alloc_backend=running_cfg.colab.alloc_backend,
                wait_gpu=trace_snap.wait_gpu if trace_snap.attempt > 0 else running_cfg.colab.wait_gpu,
                wait_gpu_min=trace_snap.wait_gpu_min if trace_snap.attempt > 0 else running_cfg.colab.wait_gpu_min,
                api_key=api_key,
            )
            if fail_msg
            else None
        )
        return res

    def usage_summary(self, days: int = 30) -> dict[str, Any]:
        with self.cond:
            s = self.sess or {}
            alloc_ts = s.get("allocated_ts")
            ran = (time.time() - float(alloc_ts)) if (alloc_ts and self.state is not VmState.OFF) else None
            cu = (ran / 3600.0 * self.manifest.g4_cu_per_hour) if ran is not None else None
        return self.ledger.summary(days=days, active_ran_s=ran, active_cu=cu)
