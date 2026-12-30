"""Colab G4 GPU allocation (MCP + CLI), retry pacing, watchdog, and cloud teardown."""
from __future__ import annotations

import os
import random
import re
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from basalt_colab.colab import (
    check_control_proxy_tcp,
    cleanup_local,
    colab_run,
    colab_usage,
    list_colab_sessions,
    load_session,
    resolve_control_proxy,
    save_session,
    session_alive,
    vmx,
)
from basalt_colab.config import Config
from basalt_colab.diagnostics import (
    PERMANENT_ALLOC_ERR_RE,
    PRECONDITION_ALLOC_ERR_RE,
    RATE_LIMIT_ALLOC_ERR_RE,
    SERVER_HOLD_THRESHOLD_S,
    UNCERTAIN_ALLOC_ERR_RE,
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
)
from basalt_colab.paths import Paths
from basalt_colab.proc import Logger, alive, kill_rec, proc_start, redact, spawn_detached
from basalt_colab.usage import UsageLedger


class StartError(Exception):
    pass


def mmss(seconds: float) -> str:
    mins, secs = divmod(max(0, int(float(seconds))), 60)
    return f"{mins}:{secs:02d}"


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


@dataclass(slots=True)
class AllocHooks:
    """Lifecycle callbacks decoupling allocation retry loops from Manager locking/state."""

    check_stop: Callable[[], None]
    sleep_cancelable: Callable[[float], None]
    set_channel: Callable[[str], None]
    set_alloc_note: Callable[[str], None]
    record_failure: Callable[[str, float, str, str], None]
    set_active_sessions: Callable[[list[str]], None]


def handover_mcp_runtime(
    *,
    paths: Paths,
    logger: Logger,
    check_stop: Callable[[], None],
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
    s.setdefault("allocated_ts", time.time())
    save_session(paths, s)

    def _cleanup_on_abort() -> None:
        colab_run(["stop", "-s", session], 60)
        if rt_name:
            client.delete_runtime(quota_project, rt_name, timeout=30.0)

    try:
        check_stop()
        info: dict[str, Any] | None = None
        last_reg_err: Exception | None = None
        for reg_attempt in range(2):
            try:
                info = bridge.register_session(
                    session,
                    rt,
                    accelerator="G4",
                    shape="SHAPE_STANDARD",
                    baseline_endpoints=sorted(baseline_endpoints),
                )
                break
            except McpUnavailableError as exc:
                last_reg_err = exc
                if reg_attempt == 0:
                    time.sleep(1.0)
        if info is None:
            assert last_reg_err is not None
            raise last_reg_err
        s["mcp_endpoint"] = info["endpoint"]
        s["mcp_token_expires_at"] = info.get("expire_time", "")
        save_session(paths, s)
        check_stop()
        rc, out = -1, ""
        for exec_attempt in range(2):
            rc, out = colab_run(["exec", "-s", session, "--timeout", "45"], 60, "print('CLI_TAKEOVER_OK')")
            if rc == 0 and "CLI_TAKEOVER_OK" in out:
                break
            if exec_attempt == 0:
                time.sleep(2.0)
        if rc != 0 or "CLI_TAKEOVER_OK" not in out:
            raise StartError(f"colab CLI takeover check failed after MCP allocation (rc={rc}): {out.strip()[-200:]}")
        logger.log(
            f"MCP G4 allocated ({rt_name}, endpoint={info['endpoint']}) and handed over to colab CLI [{session}]"
        )
    except BaseException:
        _cleanup_on_abort()
        raise


def alloc_via_mcp(
    *,
    paths: Paths,
    logger: Logger,
    hooks: AllocHooks,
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
            prepare_mcp_client(paths, cfg, proxy_url=control_proxy)
            if control_proxy is not None
            else prepare_mcp_client(paths, cfg)
        )
    except (McpUnavailableError, McpAuthError, McpError) as exc:
        if alloc_backend == "auto":
            logger.log(f"MCP allocator unavailable ({exc}); falling back to colab CLI")
            return False
        raise StartError(f"MCP allocation unavailable: {exc}") from exc

    logger.log(f"allocating G4 via Colab Remote MCP (quota_project={quota_project})")
    hooks.set_channel("mcp")
    ok_base, base_rts, _ = client.list_runtimes(quota_project, timeout=30.0)
    baseline_names = {str(r.get("name")) for r in base_rts if r.get("name")} if ok_base else set()

    attempt = 0
    consecutive_rl = 0
    consecutive_bridge_err = 0
    pending_request_id = ""
    while True:
        hooks.check_stop()
        req_id = pending_request_id or str(uuid.uuid4())
        try:
            res = client.create_runtime(
                quota_project,
                request_id=req_id,
                accelerator="G4",
                shape="SHAPE_STANDARD",
                timeout=120.0,
            )
        except McpUnavailableError as exc:
            attempt += 1
            consecutive_bridge_err += 1
            brief = str(exc)[-240:]
            hooks.record_failure("mcp", 0.0, "bridge_transient", brief)
            logger.log(
                f"MCP allocation attempt {attempt} hit transient bridge/auth error "
                f"(#{consecutive_bridge_err}): {brief}"
            )
            if consecutive_bridge_err >= 4:
                if alloc_backend == "auto":
                    logger.log("MCP bridge repeatedly unavailable; falling back to colab CLI")
                    return False
                raise StartError(f"MCP allocation unavailable after retries: {brief}") from exc
            if (max_attempts is not None and attempt >= max_attempts) or (deadline is not None and time.time() >= deadline):
                raise StartError(f"no G4 GPU from Colab MCP (bridge/auth error): {brief}") from exc
            hooks.sleep_cancelable(random.uniform(5.0, 10.0) * max(0.02, delay_scale))
            continue
        consecutive_bridge_err = 0
        kind = classify_mcp_error(res)
        if kind is McpErrorKind.OK and (res.structured.get("connectionInfo") or res.structured.get("name")):
            handover_mcp_runtime(
                paths=paths,
                logger=logger,
                check_stop=hooks.check_stop,
                client=client,
                bridge=bridge,
                quota_project=quota_project,
                session=session,
                rt=res.structured,
                s=s,
                baseline_endpoints=baseline_endpoints,
            )
            hooks.set_alloc_note("")
            return True

        attempt += 1
        brief = " ".join(res.text.split())[-240:] or f"HTTP {res.http_status}"
        if kind is McpErrorKind.UNAVAILABLE_BACKEND:
            if alloc_backend == "auto":
                logger.log(f"MCP create_runtime unavailable ({brief}); falling back to colab CLI")
                return False
            hooks.record_failure("mcp", res.elapsed_s, str(kind), brief)
            raise StartError(f"MCP allocation rejected ({brief})")

        rate_limited = kind is McpErrorKind.RATE_LIMIT
        if kind is McpErrorKind.DEADLINE:
            # Preserve the exact requestId so retry waits on the in-flight creation without duplicating it.
            pending_request_id = req_id
            consecutive_rl = 0
        else:
            pending_request_id = ""
            consecutive_rl = consecutive_rl + 1 if rate_limited else 0

        hooks.record_failure("mcp", res.elapsed_s, str(kind), brief)
        logger.log(
            f"MCP allocation attempt {attempt} failed in {res.elapsed_s:.1f}s ({kind}"
            f"{f', rate-limit cooldown #{consecutive_rl}' if rate_limited else ''}): {brief}"
        )
        hooks.check_stop()

        if kind in (McpErrorKind.DEADLINE, McpErrorKind.UNCERTAIN):
            ok_chk, rts_now, _ = client.list_runtimes(quota_project, timeout=30.0)
            if ok_chk:
                new_rts = [r for r in rts_now if str(r.get("name") or "") not in baseline_names]
                for rt in new_rts:
                    spec = rt.get("runtimeSpec") or {}
                    if spec.get("accelerator") == "G4":
                        logger.log(
                            f"MCP allocation attempt {attempt} reconciled via list_runtimes: {rt.get('name')}"
                        )
                        handover_mcp_runtime(
                            paths=paths,
                            logger=logger,
                            check_stop=hooks.check_stop,
                            client=client,
                            bridge=bridge,
                            quota_project=quota_project,
                            session=session,
                            rt=rt,
                            s=s,
                            baseline_endpoints=baseline_endpoints,
                        )
                        hooks.set_alloc_note("")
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
        hooks.set_alloc_note(
            f"waiting for G4 GPU via MCP (attempt {attempt + 1}, elapsed {mmss(elapsed_s)}{cap_note}{rl_note}, retry in {max(1, int(wait_s))}s)"
        )
        hooks.sleep_cancelable(wait_s)


def alloc_via_cli(
    *,
    paths: Paths,
    logger: Logger,
    hooks: AllocHooks,
    session: str,
    s: dict[str, Any],
    wait_gpu: bool,
    wait_limit_min: float,
    alloc_start: float,
    deadline: float | None,
    max_attempts: int | None,
    delay_scale: float,
    known_orphans: set[str],
    control_proxy: str | None = None,
) -> None:
    """Allocates a G4 via single-shot `colab new` with orphan-runtime guards and retry pacing."""
    s["alloc_backend"] = "cli"
    save_session(paths, s)
    hooks.set_channel("cli")
    alloc_env = {"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "90"}
    attempt = 0
    consecutive_rl = 0
    while True:
        att_t0 = time.monotonic()
        rc, out = (
            colab_run(["new", "-s", session, "--gpu", "G4"], 120, extra_env=alloc_env, control_proxy=control_proxy)
            if control_proxy is not None
            else colab_run(["new", "-s", session, "--gpu", "G4"], 120, extra_env=alloc_env)
        )
        attempt_dt = time.monotonic() - att_t0
        if rc == 0 and "READY" in out:
            hooks.set_alloc_note("")
            return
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
        hooks.record_failure("cli", attempt_dt, cli_kind, brief_short)
        logger.log(
            f"allocation attempt {attempt} failed in {attempt_dt:.1f}s"
            f"{f' (rate-limit cooldown #{consecutive_rl})' if rate_limited else ''}: {brief_alloc_error(out, 360)}"
        )
        hooks.check_stop()
        if is_uncertain or is_precond:
            rc_chk, named_now, orphans_now = list_colab_sessions(timeout=30)
            if rc_chk == 0:
                if session in named_now:
                    logger.log(f"allocation attempt {attempt} reconciled via colab sessions: [{session}] is active")
                    hooks.set_alloc_note("")
                    return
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
                    hooks.set_active_sessions(all_active)
                    if named_now:
                        logger.log(
                            f"412 precondition failed while other Colab session(s) are active: {', '.join(sorted(named_now))}"
                        )
        if attempt == 3 and not rate_limited and not is_uncertain:
            logger.log(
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
        hooks.set_alloc_note(
            f"waiting for G4 GPU (attempt {attempt + 1}, elapsed {mmss(elapsed_s)}{cap_note}{rl_note}, retry in {max(1, int(wait_s))}s)"
        )
        hooks.sleep_cancelable(wait_s)
