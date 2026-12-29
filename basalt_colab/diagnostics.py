"""Pure, zero-dependency structured failure attribution and allocation diagnostics.

Operates on in-memory `BootTrace` snapshots populated directly by `Manager` (no log-file
scraping, no disk I/O, no global mutable caches) so `/_control/status` and `/_control/events`
expose accurate, redacted, actionable diagnostics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from basalt_colab.colab import redact
from basalt_colab.proxy_nodes import ProxyNodeManager

# Colab backend holds regional G4 stockout requests ~30-38s before returning 412/503;
# concurrency/account rejections typically fail in <10s.
SERVER_HOLD_THRESHOLD_S = 25.0
FAST_REJECT_THRESHOLD_S = 10.0

VM_ERROR_LINE_RE = re.compile(
    r"FAILED|died|GUARD|\[PATCH FAIL\]|PLAN ERROR|stall report|No space left|Out of memory|\bOOM\b|\bKilled\b",
    re.I,
)

# Non-alphanumeric lookarounds prevent matching durations (412s, 503ms) or hex notebook hashes.
_PRECOND_RE = re.compile(
    r"FAILED_PRECONDITION|Precondition check failed|HTTP 412|(?<![0-9a-fA-F_])412(?![0-9a-zA-Z_])|precondition|allocation refused",
    re.I,
)
_HTTP_503_RE = re.compile(r"HTTP 503|(?<![0-9a-fA-F_])503(?![0-9a-zA-Z_])|UNAVAILABLE", re.I)
_RATE_LIMIT_RE = re.compile(
    r"HTTP 429|(?<![0-9a-fA-F_])429(?![0-9a-zA-Z_])|RESOURCE_EXHAUSTED|rate.?limit|too many requests",
    re.I,
)
_EXPLICIT_AUTH_RE = re.compile(
    r"not logged in|\boauth\b|unauthenticated|unauthorized|forbidden|"
    r"HTTP 40[13]|(?<![0-9a-fA-F_])40[13](?![0-9a-zA-Z_])",
    re.I,
)
_AUTH_RE = re.compile(
    r"cannot read your balance|login expired|not logged in|\boauth\b|unauthenticated|unauthorized|forbidden|"
    r"HTTP 40[13]|(?<![0-9a-fA-F_])40[13](?![0-9a-zA-Z_])",
    re.I,
)
_PROXY_NET_RE = re.compile(
    r"proxy node (?:error|not ready)|proxyerror|tunnel connection failed|unable to connect to proxy|"
    r"connection refused|socks|readtimeout|name or service not known|failed to establish a new connection",
    re.I,
)
_ALLOC_WRAPPER_RE = re.compile(r"^no G4 GPU from Colab(?:\s+MCP)?[^:]*:\s*", re.I)
_NON_PRECOND_PROBE_GUARD_RE = re.compile(
    r"start cancelled|boot failed on VM:|boot did not finish|tunnel kept failing|VM disappeared|"
    r"CLI takeover check failed|MCP allocation unavailable|MCP allocation rejected|"
    r"stop in progress|below min_balance|orphan runtime|unexpected runtime|^proxy node (?:error|not ready)\b",
    re.I,
)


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
    exit_node_id: str = ""
    exit_node: str = "direct"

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
            exit_node_id=self.exit_node_id,
            exit_node=self.exit_node,
        )

    def record_alloc_failure(
        self,
        *,
        channel: str,
        elapsed_s: float,
        kind: str,
        brief: str,
        api_key: str = "",
    ) -> None:
        self.channel = channel
        self.alloc_attempts += 1
        self.attempt_durations_s.append(round(max(0.0, float(elapsed_s)), 1))
        if len(self.attempt_durations_s) > 32:
            del self.attempt_durations_s[:-32]
        self.last_attempt_kind = kind
        # Redact before clipping so embedded secrets crossing index 240 cannot leak prefixes.
        self.last_attempt_brief = redact(brief, api_key)[:240]

    def record_vm_error(self, line: str, *, api_key: str = "") -> None:
        clean = redact(line.strip(), api_key)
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


def preflight_proxy_check_summary(summary: dict[str, Any] | None) -> str | None:
    """Checks an exit proxy summary snapshot before launching G4."""
    if not summary:
        return None
    node_id = str(summary.get("id") or "").strip()
    name = str(summary.get("name") or node_id or "proxy").strip()
    err = str(summary.get("error") or "").strip()
    if err:
        return f"proxy node error ({name}): {err}"
    if not node_id:
        return None
    if summary.get("core_installing"):
        return f"proxy node not ready ({name}): proxy core is still installing; please retry in a few seconds"
    kind = str(summary.get("kind") or "").lower()
    if kind == "vless" and not summary.get("running"):
        return (
            f"proxy node not ready ({name}): local VLESS proxy process is not running; "
            "re-select the node or switch to direct"
        )
    return None


def preflight_proxy_check(proxy_nodes: ProxyNodeManager | None) -> str | None:
    """Checks whether the currently selected exit proxy node is ready before launching G4."""
    if proxy_nodes is None:
        return None
    return preflight_proxy_check_summary(proxy_nodes.summary())


def should_probe_fast_precondition(raw_error: str, trace: BootTrace) -> bool:
    """Returns True when a fast 412/precondition failure warrants a single 0-CU session check."""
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
    if "plan error" in low or "exceeds zero-ssd-expert" in low:
        return "plan"
    if any(k in low for k in ("download", "fetch", "curl", "huggingface", "backbone", "engram", "stage_flash")):
        return "download"
    if any(k in low for k in ("build", "cmake", "nvcc", "ninja", "gcc", "g++", "compile", "prebuilt")):
        return "build"
    return "engine"


def classify_error(
    raw_error: str,
    trace: BootTrace | None = None,
    *,
    alloc_backend: str | None = None,
    wait_gpu: bool | None = None,
    wait_gpu_min: float | None = None,
    proxy_summary: dict[str, Any] | None = None,
    api_key: str = "",
) -> dict[str, Any]:
    """Builds a structured, redacted, actionable diagnostic payload for a failed boot."""
    t = trace or BootTrace()
    text = str(raw_error or "").strip()
    has_wrapper = bool(_ALLOC_WRAPPER_RE.match(text))
    brief = _ALLOC_WRAPPER_RE.sub("", text).strip() if has_wrapper else text
    brief_clip = redact(brief, api_key)[:240]

    eff_backend = t.alloc_backend if alloc_backend is None else alloc_backend
    eff_wait_gpu = t.wait_gpu if wait_gpu is None else wait_gpu
    eff_wait_min = t.wait_gpu_min if wait_gpu_min is None else wait_gpu_min

    p_sum = proxy_summary if isinstance(proxy_summary, dict) else {}
    cur_node_id = str(p_sum.get("id") or "").strip()
    cur_node_name = str(p_sum.get("name") or "direct").strip() if cur_node_id else "direct"
    cur_node_error = redact(str(p_sum.get("error") or "").strip(), api_key)[:160]

    if trace is not None and (trace.attempt > 0 or trace.exit_node_id):
        exit_node_id = trace.exit_node_id.strip()
        exit_node = str(trace.exit_node or exit_node_id).strip() if exit_node_id else "direct"
    else:
        exit_node_id = cur_node_id
        exit_node = cur_node_name

    exit_node_error = cur_node_error if (exit_node_id and exit_node_id == cur_node_id) else ""
    switched_to_direct = bool(exit_node_id and not cur_node_id)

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
    elif re.match(r"^proxy node (?:error|not ready)\b", text, re.I):
        kind = "proxy_node_error"
        recovery_action = "" if switched_to_direct else "switch_direct"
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
    elif exit_node_id and _PROXY_NET_RE.search(brief):
        kind = "proxy_node_error"
        recovery_action = "" if switched_to_direct else "switch_direct"
    elif _EXPLICIT_AUTH_RE.search(brief):
        kind = "auth"
    elif exit_node_id and re.search(r"cannot read your balance", text, re.I):
        kind = "proxy_node_error"
        recovery_action = "" if switched_to_direct else "switch_direct"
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
        "exit_node": exit_node,
        "exit_node_id": exit_node_id,
        "exit_node_error": exit_node_error,
        "switched_to_direct": switched_to_direct,
        "active_sessions": active_sessions,
        "active_sessions_checked": checked_sessions,
        "vm_subkind": vm_subkind,
        "recovery_action": recovery_action,
        "raw": brief_clip,
    }


def build_alloc_diag(
    trace: BootTrace,
    *,
    proxy_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds live pre-allocation diagnostic metadata during G4 retry loops."""
    attempts = trace.alloc_attempts
    avg_s = trace.avg_attempt_s
    last_s = trace.last_attempt_s
    raw_kind = trace.last_attempt_kind
    last_brief = trace.last_attempt_brief
    active_sessions = list(trace.active_sessions)

    if trace.exit_node_id:
        exit_node_id = trace.exit_node_id.strip()
        exit_node = str(trace.exit_node or exit_node_id).strip()
    else:
        p_sum = proxy_summary if isinstance(proxy_summary, dict) else {}
        exit_node_id = str(p_sum.get("id") or "").strip()
        exit_node = str(p_sum.get("name") or "direct").strip() if exit_node_id else "direct"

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
        elif last_s is not None and last_s < FAST_REJECT_THRESHOLD_S and (
            raw_kind == "precondition" or _PRECOND_RE.search(last_brief)
        ):
            diag_kind = "precondition_fast_reject"
        elif raw_kind in ("capacity", "precondition") or _HTTP_503_RE.search(last_brief):
            diag_kind = "regional_stockout"

    return {
        "channel": trace.channel,
        "attempts_failed": attempts,
        "avg_attempt_s": avg_s,
        "last_attempt_s": last_s,
        "last_kind": diag_kind,
        "balance_cu": trace.balance_cu,
        "exit_node": exit_node,
        "exit_node_id": exit_node_id,
        "active_sessions": active_sessions,
    }
