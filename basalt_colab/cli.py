"""CLI entrypoint and command dispatch for basalt-colab."""
from __future__ import annotations

import argparse
import http.client
import json
import os
import shlex
import shutil
import socket
import sys
import time
import urllib.parse
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from basalt_colab import __version__
from basalt_colab.allocator import mmss, run_watchdog, stop_cloud
from basalt_colab.clients import (
    VALID_CLIENTS,
    all_client_bundles,
    client_bundle,
    env_vars,
    format_env_lines,
    resolve_client,
)
from basalt_colab.colab import (
    check_control_proxy_tcp,
    colab_cmd,
    colab_present,
    colab_usage,
    colab_version,
    load_session,
    missing_vm_files,
    session_alive,
    vm_logs,
)
from basalt_colab.config import (
    HOT_FIELDS,
    BootOverrides,
    Config,
    ConfigError,
    dump_toml,
    effort_value,
    get_config_value,
    load_config,
    save_config,
    set_config_value,
)
from basalt_colab.manifest import Manifest, load_manifest
from basalt_colab.mcp import mcp_doctor_status
from basalt_colab.paths import IS_WIN, Paths, get_paths
from basalt_colab.proc import (
    Logger,
    alive,
    find_tool,
    kill_tree,
    read_api_key,
    read_bytes,
    redact,
    release_lock,
    serve_running,
    take_lock,
)
from basalt_colab.proxy import serve, write_opencode_config
from basalt_colab.term import TTY, cli_name, glyph, init_console, minutes, paint, ring_bell, units
from basalt_colab.tui import (
    control_call as control_call,
)
from basalt_colab.tui import (
    endpoint_info,
    ensure_detached_proxy,
    fetch_live_endpoint,
    follow,
    format_telemetry,
    interactive_config_wizard,
    run_ask,
    stopped_note,
    watch_loop,
)
from basalt_colab.tui import (
    ensure_setup as ensure_setup,
)
from basalt_colab.tui import (
    fetch_live_status as fetch_live_status,
)
from basalt_colab.tui import (
    pick_colab_installer as pick_colab_installer,
)
from basalt_colab.tui import (
    watch_event as watch_event,
)
from basalt_colab.usage import UsageLedger

USAGE = f"""basalt-colab {__version__} — DeepSeek-V4.1-Flash & Mistral 5 Flash on Google Colab G4 (Basalt v0.12.0 + fork/mistral5-flash)

usage: basalt-colab COMMAND [options]
  up [opts]                            start G4 (~1.5-2 min DS4.1 / ~2.5-4 min M5F), print endpoints & live status
     -d, --detach, --no-watch          return immediately after G4 is ready (skip watch view)
     --model M                         deepseek41 (default) | mistral5
     --quant Q                         stq-1.75 (default) | ud-iq1_m | mxfp4 (mistral5) | custom
     --pack-url URL                    override .basalt URL (required for custom)
     --kv-resident M                   auto (default: host RAM on mistral5) | host | 0 (VRAM)
     --profile P                       exact (default, lossless) | solo (1 slot, 400M res) | balanced (opt-in lossy)
     --routing-mode M                  exact (default, lossless) | balanced (opt-in lossy: route-prior 0.1 + tail-skip 5)
     --max-running N                   max concurrent slots (0=engine default 1; 2..64 concurrent)
     --uncensor-scale S                refusal-removal multiplier (0.0=off, 1.0=default, 1.15-1.25=stronger)
     --alloc-backend B                 auto (default: Colab MCP + CLI takeover, CLI fallback) | mcp | cli
     --control-proxy URL               optional HTTP(S) proxy for Colab control-plane (SSH tunnel stays direct; 'direct' to clear)
     --wait-gpu [MIN]                  retry G4 allocation (default 120m; 0 = unlimited; fail-fast on auth/quota errors)
     --no-notify                       disable terminal bell on ready/failure
     --basalt-ref REF                  build an upstream Basalt tag/branch/SHA from source
  restart [up opts]                    stop current G4, reload saved config.toml, and boot fresh (keeps proxy)
  down [--all]                         stop G4, wipe VM secrets, record CU ledger, stop detached proxy
  status                               Control Console & Web UI URLs, Basalt telemetry, billing ledger, Colab balance
  watch                                live terminal status bar (tok/s, VRAM hit %, idle countdown, CU cost)
  console [--no-open]                  ensure local proxy is running and open the Control Console (/_console)
  config [show|path|wizard|get|set|profile]
                                       inspect or update config.toml (hot-reloads live!)
  connect [CLIENT] [opts]              generate config for dsh | claude | codex | opencode | openai
                                       (--raw | --json | --sh | --powershell | --write)
  env [--sh|--powershell|--json]       print live-synced OPENAI_*, ANTHROPIC_*, BASALT_API_KEY exports
  ask [opts] TEXT                      one-shot stream (--effort VAL, --max, --no-think, --hide-think, --max-tokens N, --image PATH)
  logs [-f|--follow] [--local|--vm]    local proxy log (-f live tail) plus VM boot timeline, Basalt server & engine logs
  doctor                               diagnose Python, OpenSSH, Colab CLI, OAuth balance, Colab MCP, config.toml, VM payload & port
  setup                                install Colab CLI, complete Google OAuth & create keys
  serve [--detached]                   run the local proxy in the foreground (Ctrl+C stops the GPU too)

env: BASALT_COLAB_HOME, BASALT_COLAB_PORT, BASALT_COLAB_BIND, BASALT_COLAB_MODEL, BASALT_COLAB_QUANT,
     BASALT_COLAB_PACK_URL, BASALT_COLAB_PROFILE, BASALT_COLAB_ROUTING_MODE, BASALT_COLAB_ANSWER_ROOM (auto|0..65536),
     BASALT_COLAB_UNCENSOR, BASALT_COLAB_UNCENSOR_SCALE, BASALT_COLAB_IDLE_MIN, BASALT_COLAB_MAX_HOURS,
     BASALT_COLAB_ALLOC_BACKEND (auto|mcp|cli), BASALT_COLAB_MCP_QUOTA_PROJECT, BASALT_COLAB_CONTROL_PROXY,
     BASALT_COLAB_WAIT_GPU, BASALT_COLAB_WAIT_GPU_MIN, BASALT_COLAB_NO_NOTIFY, BASALT_COLAB_REF,
     BASALT_COLAB_MAX_CONTEXT (32K..1M), BASALT_COLAB_MAX_RUNNING (0..64), BASALT_COLAB_KV (fp8|fp16|int8),
     BASALT_COLAB_KV_RESIDENT (auto|host|0), BASALT_COLAB_EFFORT, BASALT_COLAB_STRICT_MODEL, HF_TOKEN, BASALT_COLAB_YES=1"""


def cmd_setup(paths: Paths, cfg: Config, manifest: Manifest) -> None:
    bal = ensure_setup(paths, cfg, manifest)
    print(f"Setup done. Config: {paths.config_file}")
    print(f"Colab balance: {bal:.1f} compute units (~{bal / manifest.g4_cu_per_hour:.1f} GPU hours at {manifest.g4_cu_per_hour:g} CU/hr).")
    print(f"Next: {cli_name()} up   (or {cli_name()} console)")


def cmd_up(
    paths: Paths,
    cfg: Config,
    manifest: Manifest,
    overrides: BootOverrides | None = None,
    *,
    detach: bool = False,
    do_notify: bool = True,
    restart: bool = False,
) -> None:
    ov = overrides or BootOverrides()
    try:
        want_cfg = ov.apply_to(cfg, manifest=manifest)
    except ConfigError as e:
        sys.exit(f"config error: {e}")
    ref_label = want_cfg.basalt.ref or manifest.basalt_tag
    print(paint(f"basalt-colab {__version__} · {want_cfg.basalt.effective_model_alias} (Basalt {ref_label})", "bold") + "\n")
    bal = ensure_setup(paths, want_cfg, manifest)
    held = serve_running(paths)
    if not restart and held and held.get("cold_signature") and held["cold_signature"] != want_cfg.cold_signature():
        have = held.get("engine_summary") or "different engine settings"
        sys.exit(f"The endpoint runs with {have}. To apply new engine settings, run: {cli_name()} restart")
    if bal < want_cfg.colab.min_balance and not (held and load_session(paths)):
        sys.exit(f"Colab balance {bal:.2f} compute units is below min_balance {want_cfg.colab.min_balance:.0f}")
    if not held:
        held = ensure_detached_proxy(paths)
    endpoint_path = "/_control/restart" if restart else "/_control/up"
    eta_hint = (
        " · ~2.5-4 minutes (228 GiB dual-stream vfile + RAM overlay)"
        if want_cfg.basalt.is_mistral5
        else (
            " · ~1.5-2 minutes (prebuilt + streaming Q5_K Engram)"
            if want_cfg.basalt.effective_quant == "stq-1.75"
            else " · ~1.5-2 minutes (prebuilt binary)"
        )
    )
    header = (
        paint("Restarting Colab G4 GPU", "bold")
        if restart
        else paint("Starting a Colab G4 GPU", "bold")
    ) + paint(eta_hint, "dim")
    conn, r = control_call(paths, want_cfg, held["port"], endpoint_path, ov.to_dict(), 120)
    kind, rest = follow(r, header)
    conn.close()
    if kind == "ALREADY_RESTARTING":
        sys.exit(f"A restart is already in progress; wait for it to finish or run: {cli_name()} status")
    if kind == "ALREADY_ACTIVE":
        sys.exit(f"The GPU is already {rest or 'active'}; run: {cli_name()} status (or {cli_name()} restart)")
    if kind != "READY":
        err_msg = rest or "the local endpoint closed the connection"
        ring_bell(do_notify)
        print(paint("Start failed: " + err_msg, "red"))
        sys.exit(f"Details: {cli_name()} logs")
    secs = int(rest or 0)
    ready_line = f"{glyph('●', '*')} The GPU is already running" if secs < 2 else f"\n{glyph('✓', '+')} Ready after {mmss(secs)}"
    print(paint(ready_line, "bold", "green"))
    if secs >= 2:
        ring_bell(do_notify)
    endpoint_info(paths, want_cfg, manifest, held["port"], bal)
    if not detach:
        watch_loop(paths, want_cfg, held["port"])


def cmd_down(paths: Paths, cfg: Config, manifest: Manifest, everything: bool = False) -> None:
    held = serve_running(paths)
    if held:
        leave = everything or bool(held.get("detached"))
        try:
            conn, r = control_call(paths, cfg, held["port"], "/_control/down", {"exit": leave}, 120)
            kind, rest = follow(r)
            conn.close()
            t0 = time.time()
            while leave and alive(held) and time.time() - t0 < 30:
                time.sleep(0.3)
            if leave and alive(held):
                kill_tree(int(held["pid"]), hard=True)
            return stopped_note(kind, rest)
        except (OSError, http.client.HTTPException) as e:
            Logger(paths).log(f"endpoint pid {held['pid']} did not answer ({e.__class__.__name__}); killing and stopping directly")
            kill_tree(int(held["pid"]), hard=True)
            time.sleep(1)
    held = take_lock(paths, {"port": 0})
    if held:
        sys.exit(f"Another basalt-colab command holds the lock (pid {held.get('pid')}).")
    try:
        still, cu, ran = stop_cloud(
            paths, cfg, manifest, UsageLedger(paths.usage_file), Logger(paths), load_session(paths), "down"
        )
    finally:
        release_lock(paths)
    stopped_note("STILL" if still else "STOPPED", f"{cu} {ran}")


def cmd_status(paths: Paths, cfg: Config) -> None:
    held = serve_running(paths)
    rows: list[tuple[str, str]] = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_usage = pool.submit(colab_usage)
        f_alive = pool.submit(session_alive, cfg.colab.session)
        if held:
            try:
                conn, r = control_call(paths, cfg, held["port"], "/_control/status", None, 10)
                st = json.loads(r.read())
                conn.close()
                gpu = {"off": "off, starts on the next request", "starting": "starting: " + st["stage"]}.get(st["state"], st["state"])
                if st["state"].startswith("ready"):
                    gpu = (
                        f"{st['state']}, idle {mmss(st['idle_s'])} of {minutes(st['idle_stop_min'])}, "
                        f"{st['served']} request{'' if st['served'] == 1 else 's'} served, "
                        f"ran {mmss(st['ran'] or 0)}, {units(st['cu'] or 0)}"
                    )
                rows += [
                    ("Console", f"http://{cfg.proxy.host}:{held['port']}/_console"),
                    ("Web UI", f"http://{cfg.proxy.host}:{held['port']}/"),
                    ("Endpoint", f"http://{cfg.proxy.host}:{held['port']}/v1 · {st.get('engine_summary') or ''}"),
                    ("Model", f"{st.get('model') or cfg.basalt.effective_model_alias} (effort {st.get('effort', cfg.basalt.effort)}, {st.get('uncensor', cfg.describe_uncensor())}, ref {st.get('basalt_ref', 'pinned')})"),
                    ("GPU", gpu),
                ]
                perf = format_telemetry(st.get("basalt"))
                if perf:
                    rows.append(("Telemetry", perf))
                if st.get("control_proxy"):
                    rows.append(("Proxy", f"{st['control_proxy']} (control-plane only; SSH direct)"))
                if st.get("last_error"):
                    rows.append(("Last error", st["last_error"]))
            except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
                rows.append(("Endpoint", f"pid {held['pid']} not answering ({e.__class__.__name__})"))
        else:
            rows.append(("Endpoint", f"not running (start it: {cli_name()} up)"))
        ledger = UsageLedger(paths.usage_file).summary(days=30)
        if ledger["sessions_count"]:
            rows.append(("Ledger", f"today {ledger['today_cu']:.2f} CU · month {ledger['month_cu']:.2f} CU · {ledger['sessions_count']} sessions"))
        bal, _ = f_usage.result()
        is_alive = f_alive.result()
    rows.append((
        "Colab",
        f"session {cfg.colab.session} {'running' if is_alive else 'not running'}, "
        f"balance {f'{bal:.1f}' if bal is not None else 'unknown'} compute units",
    ))
    if held and paths.key_file.exists():
        rows.append(("API key", read_api_key(paths)))
    for name, value in rows:
        print(f"  {name:<10} {value}")


def cmd_console(paths: Paths, cfg: Config, manifest: Manifest, no_open: bool = False) -> None:
    if not paths.key_file.exists():
        ensure_setup(paths, cfg, manifest)
    held = ensure_detached_proxy(paths)
    url = f"http://{cfg.proxy.host}:{held['port']}/_console#key={urllib.parse.quote(read_api_key(paths))}"
    clean_url = f"http://{cfg.proxy.host}:{held['port']}/_console"
    print(f"  {paint('Console', 'bold')}  {clean_url}")
    if not no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass


def _reload_proxy_if_running(paths: Paths, cfg: Config) -> None:
    held = serve_running(paths)
    if not held:
        return
    try:
        conn, r = control_call(paths, cfg, held["port"], "/_control/reload", {}, 10)
        res = json.loads(r.read())
        conn.close()
        ap = res.get("applied") or {}
        print(f"  {paint(glyph('✓', '+'), 'green')} Applied live (effort {ap.get('effort')} · idle {ap.get('idle_min')} min · cap {ap.get('max_hours')} h)")
        if res.get("restart_required"):
            print(paint(f"  Cold engine changes ({', '.join(res.get('cold_changed', []))}) apply on restart: {cli_name()} restart", "dim"))
    except (OSError, ValueError, http.client.HTTPException) as e:
        print(paint(f"  Saved to disk, but live reload failed ({e}).", "red"))


def cmd_config(paths: Paths, cfg: Config, args: list[str]) -> None:
    sub = args[0] if args else ("wizard" if (sys.stdin and sys.stdin.isatty()) else "show")
    if sub == "path":
        print(paths.config_file)
        return
    if sub == "show":
        print(dump_toml(cfg), end="")
        return
    if sub == "get":
        if len(args) < 2:
            sys.exit(f"usage: {cli_name()} config get <key>")
        try:
            canonical, val = get_config_value(cfg, args[1])
        except ConfigError as e:
            sys.exit(f"config error: {e}")
        print(f"{canonical} = {val}")
        return
    if sub == "set":
        if len(args) < 3:
            sys.exit(f"usage: {cli_name()} config set <key> <value>")
        disk_cfg = load_config(paths, apply_env=False)
        try:
            updated, canonical, val = set_config_value(disk_cfg, args[1], " ".join(args[2:]))
            save_config(updated, paths)
        except ConfigError as e:
            sys.exit(f"config error: {e}")
        tag = "live" if canonical in HOT_FIELDS else "restart required if G4 running"
        print(f"  {paint(glyph('✓', '+'), 'green')} {canonical} = {val}  {paint(f'({tag})', 'dim')}")
        _reload_proxy_if_running(paths, updated)
        return
    if sub == "profile":
        if len(args) < 2:
            sys.exit(f"usage: {cli_name()} config profile <exact|solo|balanced>")
        disk_cfg = load_config(paths, apply_env=False)
        try:
            disk_cfg.apply_profile(args[1])
            save_config(disk_cfg, paths)
        except ConfigError as e:
            sys.exit(f"config error: {e}")
        print(f"  {paint(glyph('✓', '+'), 'green')} Applied profile {args[1]} -> {disk_cfg.describe_engine()}")
        _reload_proxy_if_running(paths, disk_cfg)
        return
    if sub != "wizard":
        sys.exit(f"unknown config subcommand {sub!r} (use: show, path, wizard, get, set, profile)")
    if not (sys.stdin and sys.stdin.isatty()):
        sys.exit(f"Config: {cfg.summary()}\nEdit {paths.config_file} or run '{cli_name()} config' in a terminal.")
    wizard_cfg = interactive_config_wizard(paths, cfg)
    if wizard_cfg:
        _reload_proxy_if_running(paths, wizard_cfg)


def cmd_logs(
    paths: Paths,
    cfg: Config,
    *,
    follow_mode: bool = False,
    only_local: bool = False,
    only_vm: bool = False,
) -> None:
    key = read_api_key(paths) if paths.key_file.exists() else ""
    if not only_vm:
        raw = read_bytes(paths.log_file)
        print(redact(raw.decode("utf-8", "replace")[-4000:], key) if raw is not None else "(no local log)")
    if not only_local and not follow_mode and session_alive(cfg.colab.session):
        _, out = vm_logs(cfg.colab.session)
        print(redact(out, key))
    if follow_mode:
        print(paint("--- following local log (Ctrl+C to stop) ---", "dim"), flush=True)
        pos = paths.log_file.stat().st_size if paths.log_file.exists() else 0
        try:
            while True:
                if paths.log_file.exists():
                    size = paths.log_file.stat().st_size
                    if size < pos:
                        pos = 0
                    if size > pos:
                        with paths.log_file.open("rb") as f:
                            f.seek(pos)
                            chunk = f.read(size - pos)
                            pos = size
                        sys.stdout.write(redact(chunk.decode("utf-8", "replace"), key))
                        sys.stdout.flush()
                time.sleep(0.4)
        except KeyboardInterrupt:
            print()


def cmd_watch(paths: Paths, cfg: Config) -> None:
    held = serve_running(paths)
    if not held:
        sys.exit(f"The endpoint is not running. Start it first: {cli_name()} up")
    if not TTY[0]:
        sys.exit(f'watch needs a terminal; use "{cli_name()} status" for a snapshot')
    watch_loop(paths, cfg, held["port"])


def cmd_ask(paths: Paths, cfg: Config, opts: dict[str, Any]) -> None:
    run_ask(paths, cfg, opts)


def cmd_connect(
    paths: Paths,
    cfg: Config,
    target: str | None,
    *,
    as_json: bool = False,
    raw_only: bool = False,
    sh: bool = False,
    powershell: bool = False,
    do_write: bool = False,
) -> None:
    ep, running = fetch_live_endpoint(paths, cfg)
    me_cmd = cli_name()
    want_ps = powershell or (IS_WIN and not sh)
    only_env = sh or powershell

    if not target:
        if as_json:
            print(json.dumps(all_client_bundles(ep), indent=2))
            return
        state_note = "live proxy" if running else "from config.toml (proxy not running)"
        print(paint(f"basalt-colab Client Integration ({state_note})", "bold"))
        print(f"  Base URL   {paint(ep.openai_base_url, 'cyan')}")
        print(f"  Model      {paint(ep.model, 'bold')}")
        print(f"  Effort     {ep.effort}  ·  Vision: {'dynamic' if ep.vision_enabled else 'off'}\n")
        for cid in VALID_CLIENTS:
            b = client_bundle(ep, cid)
            print(f"  {paint(f'{me_cmd} connect {cid:<9}', 'cyan')}  {b['label']:<17} {paint(b['file_hint'], 'dim')}")
        print(f"\n  {paint('Tip:', 'dim')} add {paint('--raw', 'cyan')} to print only the snippet for piping, or open {paint(f'{me_cmd} console', 'cyan')} for 1-click Copy.")
        return

    resolved = resolve_client(target)
    if resolved is None:
        sys.exit(f"unknown client {target!r} (supported: {', '.join(VALID_CLIENTS)})")
    bundle = client_bundle(ep, resolved)

    if do_write:
        if resolved == "opencode":
            write_opencode_config(paths, cfg, ep.port)
            print(f"  {paint(glyph('✓', '+'), 'green')} Wrote {paths.opencode_file}")
            print(f"  Run: {paint(f'OPENCODE_CONFIG={shlex.quote(str(paths.opencode_file))} opencode', 'cyan')}")
            return
        sys.exit(f"--write is supported for opencode; for {resolved}, copy or pipe `{me_cmd} connect {resolved} --raw` into {bundle['file_hint']}")

    if as_json:
        print(json.dumps(bundle, indent=2))
        return
    if raw_only:
        sys.stdout.write(bundle["snippet"])
        return
    if only_env:
        print(bundle["env_ps"] if want_ps else bundle["env_sh"])
        return

    print(paint(f"{bundle['label']} — {bundle['subtitle']}", "bold"))
    print(f"  Target: {paint(bundle['file_hint'], 'cyan')}")
    print(f"  Model:  {ep.model}  ({ep.openai_base_url})\n")
    print(bundle["snippet"].rstrip("\n"))
    print(paint("\n# Environment:", "dim"))
    print(bundle["env_ps"] if want_ps else bundle["env_sh"])
    if bundle.get("run_hint"):
        print(paint("\n# Quick start:", "dim"))
        print("  " + paint(bundle["run_hint"], "cyan"))
    if bundle.get("notes"):
        print("\n" + paint(bundle["notes"], "dim"))


def cmd_env(
    paths: Paths,
    cfg: Config,
    *,
    as_json: bool = False,
    sh: bool = False,
    powershell: bool = False,
    client: str | None = None,
) -> None:
    ep, _ = fetch_live_endpoint(paths, cfg)
    if as_json:
        print(json.dumps(dict(env_vars(ep)), indent=2))
        return
    ps = powershell or (IS_WIN and not sh)
    if client:
        b = client_bundle(ep, client)
        print(b["env_ps"] if ps else b["env_sh"])
        return
    print(format_env_lines(env_vars(ep), powershell=ps))


def cmd_doctor(paths: Paths, cfg: Config, manifest: Manifest) -> None:
    ok_all = True

    def check(label: str, ok: bool, detail: str) -> None:
        nonlocal ok_all
        if not ok:
            ok_all = False
        mark = paint(glyph("✓", "+"), "green") if ok else paint(glyph("✗", "!"), "red")
        print(f"  {mark}  {label:<18} {detail}")

    def warn(label: str, detail: str) -> None:
        mark = paint("!", "yellow")
        print(f"  {mark}  {label:<18} {detail}")

    print(paint(f"basalt-colab {__version__} doctor", "bold") + "\n")
    check("Python", sys.version_info >= (3, 11), f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    ssh_ok = all(shutil.which(t) or os.path.exists(find_tool(t)) for t in ("ssh", "ssh-keygen"))
    check("OpenSSH", ssh_ok, "ssh + ssh-keygen found" if ssh_ok else "missing ssh or ssh-keygen")
    c_ok = colab_present()
    if not c_ok:
        check("Colab CLI", False, f"not installed (run {cli_name()} setup -> installs {manifest.colab_cli})")
    else:
        c_ver = colab_version()
        pinned = manifest.colab_cli_pinned_version()
        if c_ver is None:
            check("Colab CLI", True, f"{colab_cmd()[0]} (version unknown)")
        elif manifest.is_colab_cli_supported(c_ver):
            if pinned and c_ver != pinned:
                check("Colab CLI", True, f"{colab_cmd()[0]} (v{c_ver}, supported; latest verified: v{pinned})")
            else:
                check("Colab CLI", True, f"{colab_cmd()[0]} (v{c_ver}, verified)")
        else:
            supported_str = ", ".join(f"v{v}" for v in manifest.colab_cli_supported) or manifest.colab_cli
            warn(
                "Colab CLI",
                f"{colab_cmd()[0]} (v{c_ver}, unverified; supported: {supported_str}; switch: uv tool install --force {manifest.colab_cli})",
            )
    if cfg.colab.control_proxy:
        p_ok, p_ms, p_err = check_control_proxy_tcp(cfg.colab.control_proxy, timeout=3.0)
        safe_p = redact(cfg.colab.control_proxy)
        check(
            "Control proxy",
            p_ok,
            f"{safe_p} (reachable, {p_ms:.0f} ms; SSH tunnel direct)" if (p_ok and p_ms is not None) else f"{safe_p} (unreachable: {p_err})",
        )
    else:
        check("Control proxy", True, "direct (set colab.control_proxy to route Colab APIs via an HTTP(S) proxy)")
    if c_ok:
        bal, _ = colab_usage()
        check("Colab OAuth", bal is not None, f"balance {bal:.1f} CU" if bal is not None else f"not logged in (run {cli_name()} setup)")
        if bal is not None:
            if cfg.colab.alloc_backend == "cli":
                check("Colab MCP", True, "disabled (colab.alloc_backend = cli)")
            else:
                mcp_ok, mcp_detail = mcp_doctor_status(paths, cfg, colab_exe=colab_cmd()[0])
                if mcp_ok:
                    check("Colab MCP", True, mcp_detail)
                elif cfg.colab.alloc_backend == "auto":
                    warn("Colab MCP", f"unavailable ({mcp_detail}); will fall back to colab CLI")
                else:
                    check("Colab MCP", False, f"unavailable ({mcp_detail})")
    missing_vm = missing_vm_files(paths.vm_dir)
    check("VM payload", not missing_vm, f"{paths.vm_dir} (Basalt {manifest.basalt_tag})" if not missing_vm else f"missing: {', '.join(missing_vm)}")
    check("Config", True, f"{paths.config_file} ({'saved' if paths.config_file.exists() else 'defaults'}) · {cfg.describe_engine()}")
    check("Credentials", paths.key_file.exists() and paths.ssh_key.exists(), str(paths.state_dir))
    held = serve_running(paths)
    if held:
        check("Local port", True, f"proxy already running on {cfg.proxy.host}:{held['port']} (pid {held['pid']})")
    else:
        s = socket.socket()
        try:
            s.bind((cfg.proxy.bind, cfg.proxy.port))
            port_free = True
        except OSError:
            port_free = False
        finally:
            s.close()
        check("Local port", port_free, f"{cfg.proxy.bind}:{cfg.proxy.port} available" if port_free else f"{cfg.proxy.bind}:{cfg.proxy.port} in use")
    if not ok_all:
        sys.exit(1)


_WAIT_GPU_DEFAULT = object()


def _wait_gpu_min_type(raw: str) -> float:
    try:
        val = float(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid --wait-gpu minutes {raw!r} (expected number >= 0)") from e
    if val < 0 or val > 1440:
        raise argparse.ArgumentTypeError("--wait-gpu minutes must be 0 (unlimited) or 0.1..1440")
    return val


def _positive_int_type(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"invalid integer {raw!r}") from e
    if val <= 0:
        raise argparse.ArgumentTypeError("expected positive integer")
    return val


def _ask_effort_type(raw: str) -> str:
    low = raw.strip().lower()
    if low in ("none", "off"):
        return "none"
    val = effort_value(low)
    if not val:
        raise argparse.ArgumentTypeError(f"invalid --effort {raw!r} (use 1-100, low, high, max, none)")
    return val


def _add_up_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("-d", "--detach", "--no-watch", dest="detach", action="store_true", help="return immediately after G4 is ready")
    p.add_argument("--model", help="deepseek41 (default) | mistral5")
    p.add_argument("--quant", help="stq-1.75 (1214 STQ default) | ud-iq1_m (1214 fast boot) | mxfp4 | custom")
    p.add_argument("--pack-url", dest="pack_url", help="override .basalt URL (required for custom)")
    p.add_argument("--kv-resident", dest="kv_resident", help="auto (host RAM on mistral5) | host | 0 (VRAM)")
    p.add_argument("--profile", help="exact (default: 4 slots, lossless) | solo (1 slot, lossless) | balanced (4 slots, opt-in lossy)")
    p.add_argument("--routing-mode", dest="routing_mode", help="exact (default, lossless) | balanced (opt-in lossy)")
    p.add_argument("--max-running", dest="max_running", type=int, help="max concurrent slots (default 4; 1=solo, 0=engine default 1, 1-64)")
    p.add_argument("--uncensor-scale", dest="uncensor_scale", type=float, help="refusal-removal multiplier (0.0-2.0)")
    p.add_argument("--alloc-backend", dest="alloc_backend", help="auto (default: MCP first + CLI fallback) | mcp | cli")
    p.add_argument(
        "--control-proxy",
        dest="control_proxy",
        help="optional HTTP(S) proxy URL for Colab control-plane APIs (SSH tunnel stays direct; 'direct' to clear)",
    )
    p.add_argument(
        "--wait-gpu",
        dest="wait_gpu",
        nargs="?",
        const=_WAIT_GPU_DEFAULT,
        default=None,
        type=_wait_gpu_min_type,
        metavar="MIN",
        help="retry G4 allocation (default 120m; 0 = unlimited)",
    )
    p.add_argument("--no-notify", dest="no_notify", action="store_true", help="disable terminal bell on ready/failure")
    p.add_argument("--basalt-ref", dest="basalt_ref", help="build an upstream Basalt tag/branch/SHA from source")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="basalt-colab",
        description=f"basalt-colab {__version__} — DeepSeek-V4.1-Flash & Mistral 5 Flash on Google Colab G4 via Basalt",
        add_help=True,
    )
    parser.add_argument("-V", "--version", action="version", version=f"basalt-colab {__version__}")
    sub = parser.add_subparsers(dest="cmd", metavar="COMMAND")

    p_up = sub.add_parser("up", help="start G4 (~1.5-2 min DS4.1 / ~2.5-4 min M5F), print endpoints & live status")
    _add_up_flags(p_up)

    p_restart = sub.add_parser("restart", help="stop current G4, reload config.toml, and boot fresh")
    _add_up_flags(p_restart)

    p_down = sub.add_parser("down", help="stop G4, wipe VM secrets, record CU ledger, stop detached proxy")
    p_down.add_argument("--all", dest="everything", action="store_true", help="also stop foreground serve process")

    sub.add_parser("status", help="Console & Web UI URLs, Basalt telemetry, billing ledger, Colab balance")
    sub.add_parser("watch", help="live terminal status bar (SSE push)")

    p_console = sub.add_parser("console", help="ensure local proxy is running and open /_console")
    p_console.add_argument("--no-open", dest="no_open", action="store_true", help="print URL without opening browser")

    p_cfg = sub.add_parser("config", help="inspect or update config.toml (hot-reloads live)")
    cfg_sub = p_cfg.add_subparsers(dest="config_cmd", metavar="ACTION")
    cfg_sub.add_parser("show", help="print resolved config.toml")
    cfg_sub.add_parser("path", help="print config.toml path")
    cfg_sub.add_parser("wizard", help="interactive terminal configuration wizard")
    p_cfg_get = cfg_sub.add_parser("get", help="read a config value")
    p_cfg_get.add_argument("key", help="config key (e.g. effort, idle_min, basalt.quant)")
    p_cfg_set = cfg_sub.add_parser("set", help="update a config value and hot-reload proxy")
    p_cfg_set.add_argument("key", help="config key")
    p_cfg_set.add_argument("value", nargs="+", help="new value")
    p_cfg_prof = cfg_sub.add_parser("profile", help="apply exact | solo | balanced preset")
    p_cfg_prof.add_argument("name", help="exact | solo | balanced")

    p_conn = sub.add_parser("connect", help="generate config for dsh | claude | codex | opencode | openai")
    p_conn.add_argument("target", nargs="?", default=None, help="dsh | claude | codex | opencode | openai")
    p_conn.add_argument("--raw", action="store_true", help="print raw config snippet only")
    p_conn.add_argument("--json", dest="as_json", action="store_true", help="print JSON bundle")
    p_conn.add_argument("--sh", action="store_true", help="print POSIX shell exports")
    p_conn.add_argument("--powershell", action="store_true", help="print PowerShell exports")
    p_conn.add_argument("--write", action="store_true", help="write config file (opencode)")

    p_env = sub.add_parser("env", help="print live-synced OPENAI_*, ANTHROPIC_*, BASALT_API_KEY exports")
    p_env.add_argument("--sh", action="store_true", help="POSIX shell exports")
    p_env.add_argument("--powershell", action="store_true", help="PowerShell exports")
    p_env.add_argument("--json", dest="as_json", action="store_true", help="JSON dictionary")
    p_env.add_argument("--dsh", action="store_true", help="DeepSeek Harness env vars")
    p_env.add_argument("--claude", action="store_true", help="Claude Code env vars")
    p_env.add_argument("--codex", action="store_true", help="Codex CLI env vars")
    p_env.add_argument("--opencode", action="store_true", help="OpenCode env vars")

    p_ask = sub.add_parser("ask", help="one-shot streaming chat request")
    p_ask.add_argument("--effort", type=_ask_effort_type, default=None, help="1-100, low, high, max, none")
    p_ask.add_argument("--max", dest="effort_max", action="store_true", help="shortcut for --effort max")
    p_ask.add_argument("--no-think", dest="no_think", action="store_true", help="disable reasoning (--effort none)")
    p_ask.add_argument("--hide-think", dest="hide_think", action="store_true", help="suppress reasoning block output")
    p_ask.add_argument("--max-tokens", dest="max_tokens", type=_positive_int_type, default=None, help="max completion tokens")
    p_ask.add_argument("--system", default=None, help="optional system prompt")
    p_ask.add_argument("--image", dest="images", action="append", default=[], help="attach image path (repeatable)")
    p_ask.add_argument("prompt", nargs="*", help="prompt text")

    p_logs = sub.add_parser("logs", help="show local proxy log and VM boot/Basalt logs")
    p_logs.add_argument("-f", "--follow", action="store_true", help="live-tail local proxy log")
    p_logs.add_argument("--local", action="store_true", help="local proxy log only")
    p_logs.add_argument("--vm", action="store_true", help="VM logs only")

    sub.add_parser("doctor", help="diagnose Python, OpenSSH, Colab CLI, OAuth balance, Colab MCP, config, VM payload & port")
    sub.add_parser("setup", help="install Colab CLI, complete Google OAuth & create keys")

    p_serve = sub.add_parser("serve", help="run the local proxy in the foreground")
    p_serve.add_argument("--detached", action="store_true", help="run detached without echoing logs to stdout")

    sub.add_parser("help", help="show full command summary")
    return parser


def main(argv: list[str] | None = None) -> None:
    if sys.version_info < (3, 11):  # noqa: UP036
        sys.exit(f"basalt-colab needs Python 3.11+ (this is {sys.version_info.major}.{sys.version_info.minor})")
    if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    args = list(sys.argv[1:] if argv is None else argv)
    init_console()

    paths = get_paths()
    if args and args[0] == "_watchdog" and len(args) == 6:
        run_watchdog(paths, args[1], float(args[2]), float(args[3]), float(args[4]), float(args[5]))
        return
    if not args or args in (["help"], ["-h"], ["--help"]):
        print(USAGE)
        return

    parser = build_parser()
    ns = parser.parse_args(args)
    cmd = ns.cmd
    if cmd in (None, "help"):
        print(USAGE)
        return

    try:
        manifest = load_manifest(paths.vm_dir)
        cfg = load_config(paths)
    except (OSError, ConfigError, KeyError, ValueError) as e:
        sys.exit(f"config/manifest error: {e}")

    try:
        if cmd == "serve":
            serve(paths, cfg, manifest, detached=ns.detached)
        elif cmd == "setup":
            cmd_setup(paths, cfg, manifest)
        elif cmd in ("up", "restart"):
            overrides = BootOverrides(
                wait_gpu=True if ns.wait_gpu is not None else None,
                wait_gpu_min=None if ns.wait_gpu in (None, _WAIT_GPU_DEFAULT) else float(ns.wait_gpu),
                alloc_backend=ns.alloc_backend,
                control_proxy=ns.control_proxy,
                basalt_ref=ns.basalt_ref,
                model=ns.model,
                quant=ns.quant,
                pack_url=ns.pack_url,
                kv_resident=ns.kv_resident,
                uncensor_scale=ns.uncensor_scale,
                profile=ns.profile,
                routing_mode=ns.routing_mode,
                max_running=ns.max_running,
            )
            cmd_up(
                paths,
                cfg,
                manifest,
                overrides,
                detach=ns.detach,
                do_notify=not ns.no_notify,
                restart=(cmd == "restart"),
            )
        elif cmd == "down":
            cmd_down(paths, cfg, manifest, everything=ns.everything)
        elif cmd == "status":
            cmd_status(paths, cfg)
        elif cmd == "watch":
            cmd_watch(paths, cfg)
        elif cmd == "console":
            cmd_console(paths, cfg, manifest, no_open=ns.no_open)
        elif cmd == "config":
            if ns.config_cmd is None:
                cfg_args: list[str] = []
            elif ns.config_cmd == "get":
                cfg_args = ["get", ns.key]
            elif ns.config_cmd == "set":
                cfg_args = ["set", ns.key, *ns.value]
            elif ns.config_cmd == "profile":
                cfg_args = ["profile", ns.name]
            else:
                cfg_args = [ns.config_cmd]
            cmd_config(paths, cfg, cfg_args)
        elif cmd == "logs":
            cmd_logs(paths, cfg, follow_mode=ns.follow, only_local=ns.local, only_vm=ns.vm)
        elif cmd == "ask":
            effort = "none" if ns.no_think else ("max" if ns.effort_max else ns.effort)
            ask_opts: dict[str, Any] = {
                "effort": effort,
                "images": list(ns.images),
                "prompt": " ".join(ns.prompt).strip(),
                "max_tokens": ns.max_tokens,
                "system": ns.system,
                "no_think": ns.no_think or effort == "none",
                "hide_think": ns.hide_think,
            }
            cmd_ask(paths, cfg, ask_opts)
        elif cmd == "connect":
            cmd_connect(
                paths,
                cfg,
                ns.target,
                as_json=ns.as_json,
                raw_only=ns.raw,
                sh=ns.sh,
                powershell=ns.powershell,
                do_write=ns.write,
            )
        elif cmd == "env":
            env_client = next(
                (cid for cid, on in (("dsh", ns.dsh), ("claude", ns.claude), ("codex", ns.codex), ("opencode", ns.opencode)) if on),
                None,
            )
            cmd_env(paths, cfg, as_json=ns.as_json, sh=ns.sh, powershell=ns.powershell, client=env_client)
        elif cmd == "doctor":
            cmd_doctor(paths, cfg, manifest)
    except KeyboardInterrupt:
        print()
        if cmd in ("up", "restart") and serve_running(paths):
            print(f"Interrupted. The GPU may keep starting in the background. Stop it with: {cli_name()} down")
        sys.exit(130)
