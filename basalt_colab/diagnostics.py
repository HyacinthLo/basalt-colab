"""Native structured failure attribution, error redaction, and pending cold-config diff.

Zero third-party dependencies. Operates directly on in-memory `BootTrace` snapshots
populated by `Manager` (no log-file scraping) so `/_control/status` and `/_control/events`
expose accurate, actionable diagnostics and safe redacted errors.
"""
from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from basalt_colab.colab import read_api_key, redact
from basalt_colab.config import Config, ConfigError, diff_hot_cold, load_config
from basalt_colab.paths import Paths

# Colab backend holds regional capacity requests ~30-38s before timing out.
SERVER_HOLD_THRESHOLD_S = 25.0
FAST_REJECT_THRESHOLD_S = 10.0

_MAX_CACHE_ENTRIES = 16

VM_ERROR_LINE_RE = re.compile(
    r"FAILED|died|GUARD|\[PATCH FAIL\]|stall report|No space left|Out of memory|\bOOM\b|\bKilled\b",
    re.I,
)

# Use (?![0-9a-zA-Z_]) so durations like `412s` / `503ms` and hex hashes never false-match status codes.
_PRECOND_RE = re.compile(
    r"FAILED_PRECONDITION|Precondition check failed|HTTP 412|(?<![0-9a-fA-F_])412(?![0-9a-zA-Z_])|precondition|allocation refused",
    re.I,
)
_HTTP_503_RE = re.compile(r"HTTP 503|(?<![0-9a-fA-F_])503(?![0-9a-zA-Z_])|UNAVAILABLE", re.I)
_RATE_LIMIT_RE = re.compile(
    r"HTTP 429|(?<![0-9a-fA-F_])429(?![0-9a-zA-Z_])|RESOURCE_EXHAUSTED|rate.?limit|too many requests",
    re.I,
)
_AUTH_RE = re.compile(
    r"cannot read your balance|login expired|not logged in|\boauth\b|unauthenticated|unauthorized|forbidden|HTTP 40[13]|(?<![0-9a-fA-F_])40[13](?![0-9a-zA-Z_])",
    re.I,
)
_ALLOC_WRAPPER_RE = re.compile(r"^no G4 GPU from Colab(?:\s+MCP)?[^:]*:\s*", re.I)
_NON_PRECOND_PROBE_GUARD_RE = re.compile(
    r"start cancelled|boot failed on VM:|boot did not finish|tunnel kept failing|VM disappeared|"
    r"CLI takeover check failed|MCP allocation unavailable|MCP allocation rejected|"
    r"stop in progress|below min_balance|orphan runtime|unexpected runtime",
    re.I,
)
_URL_CREDS_RE = re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s@]+)@", re.I)
_SENSITIVE_QUERY_RE = re.compile(r"([?&](?:pbk|sid|spx|password|token|secret)=)([^&\s#]+)", re.I)


def _redact_url_creds(match: re.Match[str]) -> str:
    scheme, userinfo = match.group(1), match.group(2)
    return f"{scheme}***:***@" if ":" in userinfo else f"{scheme}***@"


@dataclass(slots=True)
class BootTrace:
    """In-memory telemetry for a single Manager boot attempt."""

    attempt: int = 0
    channel: str = ""  # "mcp" | "cli" | ""
    alloc_backend: str = "auto"
    wait_gpu: bool = False
    wait_gpu_min: float = 0.0
    balance_cu: float | None = None
    alloc_attempts: int = 0
    attempt_durations_s: list[float] = field(default_factory=list)
    last_attempt_kind: str = ""
    last_attempt_brief: str = ""
    active_sessions: list[str] = field(default_factory=list)
    active_sessions_checked: bool = False
    vm_error_lines: list[str] = field(default_factory=list)

    def snapshot(self) -> BootTrace:
        return BootTrace(
            attempt=self.attempt,
            channel=self.channel,
            alloc_backend=self.alloc_backend,
            wait_gpu=self.wait_gpu,
            wait_gpu_min=self.wait_gpu_min,
            balance_cu=self.balance_cu,
            alloc_attempts=self.alloc_attempts,
            attempt_durations_s=list(self.attempt_durations_s),
            last_attempt_kind=self.last_attempt_kind,
            last_attempt_brief=self.last_attempt_brief,
            active_sessions=list(self.active_sessions),
            active_sessions_checked=self.active_sessions_checked,
            vm_error_lines=list(self.vm_error_lines),
        )

    def record_alloc_failure(
        self,
        *,
        channel: str,
        elapsed_s: float,
        kind: str,
        brief: str,
    ) -> None:
        self.channel = channel
        self.alloc_attempts += 1
        self.attempt_durations_s.append(round(max(0.0, float(elapsed_s)), 1))
        if len(self.attempt_durations_s) > 32:
            del self.attempt_durations_s[:-32]
        self.last_attempt_kind = kind
        self.last_attempt_brief = brief[:240]

    def record_vm_error(self, line: str) -> None:
        clean = line.strip()
        if clean and clean not in self.vm_error_lines:
            self.vm_error_lines.append(clean)
            if len(self.vm_error_lines) > 5:
                del self.vm_error_lines[:-5]

    @property
    def avg_attempt_s(self) -> float | None:
        if not self.attempt_durations_s:
            return None
        return round(sum(self.attempt_durations_s) / len(self.attempt_durations_s), 1)

    @property
    def last_attempt_s(self) -> float | None:
        if not self.attempt_durations_s:
            return None
        return self.attempt_durations_s[-1]


_CACHE_LOCK = threading.Lock()
_CFG_CACHE: OrderedDict[str, tuple[tuple[int, int, int, str], Config]] = OrderedDict()


def _file_sig(path: Path) -> tuple[int, int]:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return (0, 0)


def _env_fingerprint() -> str:
    pairs = sorted((k, v) for k, v in os.environ.items() if k.startswith("BASALT_COLAB_"))
    if not pairs:
        return ""
    raw = "\n".join(f"{k}={v}" for k, v in pairs).encode("utf-8", "replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def _load_cached_disk_config(paths: Paths, config_rev: int = 0) -> Config | None:
    if not paths.config_file.exists():
        return None
    key = str(paths.config_file)
    mtime_ns, size = _file_sig(paths.config_file)
    sig = (mtime_ns, size, int(config_rev), _env_fingerprint())
    with _CACHE_LOCK:
        cached = _CFG_CACHE.get(key)
        if cached is not None and cached[0] == sig:
            _CFG_CACHE.move_to_end(key)
            return cached[1]
    try:
        cfg = load_config(paths, apply_env=True)
    except (OSError, ConfigError):
        return None
    with _CACHE_LOCK:
        _CFG_CACHE[key] = (sig, cfg)
        _CFG_CACHE.move_to_end(key)
        while len(_CFG_CACHE) > _MAX_CACHE_ENTRIES:
            _CFG_CACHE.popitem(last=False)
    return cfg


def redact_error(text: str, paths: Paths | None = None) -> str:
    """Redacts API keys, Bearer tokens, and embedded URL credentials from error strings."""
    key = ""
    if paths is not None:
        try:
            key = read_api_key(paths)
        except OSError:
            key = ""
    cleaned = redact(text, key)
    cleaned = _URL_CREDS_RE.sub(_redact_url_creds, cleaned)
    return _SENSITIVE_QUERY_RE.sub(r"\1***", cleaned)


def should_probe_fast_precondition(raw_error: str, trace: BootTrace) -> bool:
    """Returns True when a fast Precondition failure warrants a single 0-CU session check."""
    text = str(raw_error or "").strip()
    if not text or _NON_PRECOND_PROBE_GUARD_RE.search(text):
        return False
    brief = _ALLOC_WRAPPER_RE.sub("", text).strip()
    if not _PRECOND_RE.search(brief):
        return False
    if trace.active_sessions_checked or trace.active_sessions:
        return False
    avg_s = trace.avg_attempt_s
    last_s = trace.last_attempt_s
    if (last_s is not None and last_s >= SERVER_HOLD_THRESHOLD_S) or (
        avg_s is not None and avg_s >= SERVER_HOLD_THRESHOLD_S
    ):
        return False
    return True


def _classify_vm_subkind(raw: str, vm_error_lines: list[str]) -> str:
    combined = " ".join([raw, *vm_error_lines])
    low = combined.lower()
    if "[patch fail]" in low or "abliterat" in low:
        return "patch"
    if "stall report" in low or re.search(r"\bstate d\b", low) or "__iomap_dio_rw" in low or "blk_mq" in low:
        return "disk_stall"
    if "no space left" in low or "enospc" in low:
        return "disk_full"
    if re.search(r"out of memory|\boom\b|\bkilled\b", low):
        return "oom"
    if any(k in low for k in ("download", "fetch", "curl", "aria2", "huggingface", "backbone", "engram")):
        return "download"
    if any(k in low for k in ("build", "cargo", "rustc", "compile")):
        return "build"
    return "engine"


def classify_error(
    raw_error: str,
    trace: BootTrace | None = None,
    *,
    alloc_backend: str | None = None,
    wait_gpu: bool | None = None,
    wait_gpu_min: float | None = None,
    paths: Paths | None = None,
) -> dict[str, Any]:
    """Builds a structured, actionable diagnostic payload for a failed boot."""
    t = trace or BootTrace()
    text = str(raw_error or "").strip()
    has_wrapper = bool(_ALLOC_WRAPPER_RE.match(text))
    brief = _ALLOC_WRAPPER_RE.sub("", text).strip() if has_wrapper else text
    # Redact BEFORE truncating so credentials crossing index 240 cannot leak prefixes.
    brief_clip = redact_error(brief, paths)[:240]

    eff_backend = t.alloc_backend if alloc_backend is None else alloc_backend
    eff_wait_gpu = t.wait_gpu if wait_gpu is None else wait_gpu
    eff_wait_min = t.wait_gpu_min if wait_gpu_min is None else wait_gpu_min

    channel = t.channel
    if not channel:
        if "Colab MCP" in text or "MCP" in text:
            channel = "mcp"
        elif has_wrapper:
            channel = "cli"

    attempts = t.alloc_attempts
    avg_s = t.avg_attempt_s
    last_s = t.last_attempt_s
    active_sessions = list(t.active_sessions)
    checked_sessions = bool(t.active_sessions_checked or active_sessions)

    kind = "unknown"
    vm_subkind = ""
    recovery_action = ""

    if re.search(r"start cancelled", text, re.I):
        kind = "cancelled"
    elif re.search(r"boot failed on VM:", text, re.I):
        kind = "vm_boot_failed"
        vm_subkind = _classify_vm_subkind(text, t.vm_error_lines)
    elif re.search(r"boot did not finish", text, re.I):
        kind = "boot_timeout"
    elif re.search(r"tunnel kept failing|VM disappeared", text, re.I):
        kind = "tunnel_lost"
    elif re.search(r"CLI takeover check failed after MCP allocation", text, re.I):
        kind = "cli_takeover_failed"
    elif re.search(r"MCP allocation unavailable|MCP allocation rejected", text, re.I):
        kind = "mcp_unavailable"
        if str(eff_backend or "").lower() == "mcp":
            recovery_action = "switch_alloc_auto"
    elif re.search(r"stop in progress", text, re.I):
        kind = "stop_in_progress"
    elif re.search(r"below min_balance", text, re.I) or re.search(r"insufficient.*compute|no compute units", brief, re.I):
        kind = "low_balance"
    elif re.search(r"orphan runtime|unexpected runtime", text, re.I):
        kind = "orphan_runtime"
    elif _RATE_LIMIT_RE.search(brief):
        kind = "rate_limit"
    elif re.search(r"DEADLINE_EXCEEDED", brief, re.I):
        kind = "deadline"
    elif _AUTH_RE.search(brief):
        kind = "auth"
    elif _PRECOND_RE.search(brief) or _HTTP_503_RE.search(brief):
        is_slow_hold = (last_s is not None and last_s >= SERVER_HOLD_THRESHOLD_S) or (
            avg_s is not None and avg_s >= SERVER_HOLD_THRESHOLD_S
        )
        is_fast_reject = (
            last_s is not None
            and last_s < FAST_REJECT_THRESHOLD_S
            and (avg_s is None or avg_s < FAST_REJECT_THRESHOLD_S)
        )
        if active_sessions:
            kind = "concurrency_conflict"
        elif is_slow_hold:
            kind = "regional_stockout"
            if not eff_wait_gpu:
                recovery_action = "retry_with_wait"
        elif is_fast_reject and _PRECOND_RE.search(brief):
            kind = "precondition_fast_reject"
        elif _HTTP_503_RE.search(brief):
            kind = "regional_stockout"
            if not eff_wait_gpu:
                recovery_action = "retry_with_wait"
        else:
            kind = "precondition_unknown"
            if not eff_wait_gpu:
                recovery_action = "retry_with_wait"
    elif has_wrapper:
        kind = "alloc_failed"

    return {
        "kind": kind,
        "channel": channel,
        "attempts": attempts,
        "avg_attempt_s": avg_s,
        "last_attempt_s": last_s,
        "balance_cu": t.balance_cu,
        "wait_gpu": bool(eff_wait_gpu),
        "wait_gpu_min": float(eff_wait_min),
        "active_sessions": active_sessions,
        "active_sessions_checked": checked_sessions,
        "vm_subkind": vm_subkind,
        "recovery_action": recovery_action,
        "raw": brief_clip,
    }


def build_alloc_diag(trace: BootTrace) -> dict[str, Any]:
    """Builds live pre-allocation diagnostic metadata during G4 retry loops."""
    attempts = trace.alloc_attempts
    avg_s = trace.avg_attempt_s
    last_s = trace.last_attempt_s
    raw_kind = trace.last_attempt_kind
    last_brief = trace.last_attempt_brief
    active_sessions = list(trace.active_sessions)

    diag_kind = ""
    if attempts > 0:
        if active_sessions:
            diag_kind = "concurrency_conflict"
        elif raw_kind == "rate_limit" or _RATE_LIMIT_RE.search(last_brief):
            diag_kind = "rate_limit"
        elif raw_kind == "deadline" or "DEADLINE_EXCEEDED" in last_brief.upper():
            diag_kind = "deadline"
        elif last_s is not None and last_s >= SERVER_HOLD_THRESHOLD_S:
            diag_kind = "regional_stockout"
        elif last_s is not None and last_s < FAST_REJECT_THRESHOLD_S and _PRECOND_RE.search(last_brief):
            diag_kind = "precondition_fast_reject"
        elif raw_kind == "capacity" or _HTTP_503_RE.search(last_brief):
            diag_kind = "regional_stockout"

    return {
        "channel": trace.channel,
        "attempts_failed": attempts,
        "avg_attempt_s": avg_s,
        "last_attempt_s": last_s,
        "last_kind": diag_kind,
        "balance_cu": trace.balance_cu,
        "active_sessions": active_sessions,
    }


def compute_pending_cold_fields(
    paths: Paths,
    running_cfg: Config | None,
    state: str,
    *,
    config_rev: int = 0,
) -> list[str]:
    """Returns cold config keys that changed on disk compared to the running G4 VM."""
    if running_cfg is None:
        return []
    base = "ready" if state.startswith("ready") else state
    if base not in ("ready", "starting"):
        return []
    disk_cfg = _load_cached_disk_config(paths, config_rev=config_rev)
    if disk_cfg is None:
        return []
    if disk_cfg.cold_signature() == running_cfg.cold_signature():
        return []
    _, cold = diff_hot_cold(running_cfg, disk_cfg)
    return cold
