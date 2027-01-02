"""Interactive terminal UI: setup/OAuth, SSE watch loop, config wizard, and streaming ask client."""
from __future__ import annotations

import base64
import http.client
import json
import mimetypes
import os
import re
import secrets
import select
import shutil
import subprocess
import sys
import time
from typing import Any

from basalt_colab.allocator import mmss
from basalt_colab.clients import ClientEndpoint
from basalt_colab.colab import colab_cmd, colab_env, colab_present, colab_usage, http_call
from basalt_colab.config import (
    DEEPSEEK_QUANTS,
    DEFAULT_QUANT,
    MISTRAL5_QUANTS,
    Config,
    answer_room_value,
    context_value,
    effort_value,
    kv_resident_value,
    model_value,
    quant_value,
    routing_mode_value,
    save_config,
    short_context,
)
from basalt_colab.lifecycle import UPSTREAM_TIMEOUT
from basalt_colab.manifest import Manifest
from basalt_colab.paths import IS_WIN, Paths
from basalt_colab.proc import find_tool, read_api_key, read_bytes, run_cmd, serve_running, spawn_detached
from basalt_colab.proxy import write_opencode_config
from basalt_colab.term import TTY, Live, cli_name, confirm, glyph, minutes, paint, pick, units


def control_call(
    paths: Paths, cfg: Config, port: int, path: str, body: dict[str, Any] | None, timeout: float
) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
    data = None if body is None else json.dumps(body).encode()
    return http_call(
        port,
        "GET" if body is None else "POST",
        path,
        data,
        {"Authorization": "Bearer " + read_api_key(paths), "Content-Type": "application/json"},
        timeout,
        cfg.proxy.host,
    )


def fetch_live_status(paths: Paths, cfg: Config, port: int, timeout: float = 2.5) -> dict[str, Any] | None:
    try:
        conn, r = control_call(paths, cfg, port, "/_control/status", None, timeout)
        data = json.loads(r.read()) if r.status == 200 else None
        conn.close()
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, http.client.HTTPException):
        return None


def fetch_live_endpoint(paths: Paths, cfg: Config) -> tuple[ClientEndpoint, bool]:
    """Builds ClientEndpoint synced with the running proxy when active, else falls back to config.toml."""
    if not paths.key_file.exists():
        sys.exit(f"missing {paths.key_file}; run: {cli_name()} setup")
    held = serve_running(paths)
    port = int(held["port"]) if held else cfg.proxy.port
    live = fetch_live_status(paths, cfg, port) if held else None
    ep = ClientEndpoint.from_config(cfg, read_api_key(paths), port=port, live_status=live, paths=paths)
    return ep, bool(held)


def follow(resp: http.client.HTTPResponse, header: str | None = None) -> tuple[str, str]:
    live = Live()
    for raw in resp:
        kind, _, rest = raw.decode("utf-8", "replace").strip().partition(" ")
        if kind in ("step", "wait"):
            if header:
                print(header + "\n", flush=True)
                header = None
            when, _, text = rest.partition(" ")
            if kind == "step":
                live.line(f"  {paint(f'{mmss(float(when)):>5}', 'dim')}  {paint(glyph('✓', '+'), 'green')}  {text}")
            else:
                live.show(mmss(float(when)), text)
        elif kind:
            live.clear()
            return kind, rest
    live.clear()
    return "", ""


def pick_colab_installer(uv: str | None, pipx: str | None, py_ver: tuple[int, int] | None = None) -> str:
    """Choose uv or pipx for installing google-colab-cli (which requires Python >= 3.12)."""
    ver = (sys.version_info.major, sys.version_info.minor) if py_ver is None else py_ver
    if uv:
        return "uv"
    # pipx reuses the host Python, which fails on Python 3.11; uv auto-provisions Python 3.12+.
    if ver < (3, 12):
        return "uv"
    return "pipx" if pipx else "uv"


def install_colab(manifest: Manifest) -> bool:
    home = os.path.expanduser("~")
    uv_name = "uv.exe" if IS_WIN else "uv"
    uv_candidates = (
        os.path.join(home, ".local", "bin", uv_name),
        os.path.join(home, ".cargo", "bin", uv_name),
    )
    uv = shutil.which("uv") or next((p for p in uv_candidates if os.path.exists(p)), None)
    pipx = shutil.which("pipx")
    tool = pick_colab_installer(uv, pipx)
    print("Google's Colab CLI is not installed yet. basalt-colab uses it to start and stop the G4 GPU.", flush=True)
    if not confirm(f"Install {manifest.colab_cli} with {tool}{' (installs uv first)' if tool == 'uv' and not uv else ''}?"):
        return False
    print("Installing...", end=" ", flush=True)
    if tool == "uv" and not uv:
        rc, out = run_cmd(
            ["powershell", "-ExecutionPolicy", "ByPass", "-c", "irm https://astral.sh/uv/install.ps1 | iex"]
            if IS_WIN
            else ["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"],
            900,
        )
        if rc != 0:
            print("failed:\n" + out[-2000:], flush=True)
            return False
        uv = shutil.which("uv") or next((p for p in uv_candidates if os.path.exists(p)), uv_candidates[0])
    assert uv or pipx
    rc, out = run_cmd([uv, "tool", "install", manifest.colab_cli] if tool == "uv" and uv else [pipx or "pipx", "install", manifest.colab_cli], 900)
    print("done." if rc == 0 else "failed:\n" + out[-2000:], flush=True)
    return rc == 0


def colab_login() -> None:
    hide = (b"Current balance", b"Usage rate", b"Active assignments")
    p = subprocess.Popen(colab_cmd() + ["usage"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=colab_env({"PYTHONUNBUFFERED": "1"}))
    assert p.stdout is not None
    buf = b""
    while True:
        chunk = os.read(p.stdout.fileno(), 4096)
        if not chunk:
            break
        *lines, buf = (buf + chunk).split(b"\n")
        keep = [ln + b"\n" for ln in lines if not ln.lstrip().startswith(hide)]
        if buf and not any(h.startswith(buf.lstrip()) for h in hide):
            keep, buf = keep + [buf], b""
        sys.stdout.flush()
        sys.stdout.buffer.write(b"".join(keep))
        sys.stdout.buffer.flush()
    p.wait()


def ensure_setup(paths: Paths, cfg: Config, manifest: Manifest) -> float:
    paths.ensure_dirs()
    missing = [t for t in ("ssh", "ssh-keygen") if not (shutil.which(t) or os.path.exists(find_tool(t)))]
    if missing:
        sys.exit(f"Missing {' and '.join(missing)}. Install an OpenSSH client and run again.")
    if not colab_present():
        if not install_colab(manifest):
            sys.exit(f'The Colab CLI is needed. Install it with "uv tool install {manifest.colab_cli}" (or pipx), then run again.')
        if not colab_present():
            sys.exit('Installed, but "colab" is not on PATH yet. Open a new terminal and run again.')
    bal, _ = colab_usage()
    if bal is None:
        if not (sys.stdin and sys.stdin.isatty()):
            sys.exit(f"The Colab CLI is installed but not logged in yet. Run in a terminal: {cli_name()} setup")
        print(f"\n{paint('Google login (only once)', 'bold')}: open the link below, sign in and paste the code here.", flush=True)
        colab_login()
        bal, _ = colab_usage()
        if bal is None:
            sys.exit(f"The login did not work. Try again: {cli_name()} setup")
        print(f"{paint('Logged in.', 'bold', 'green')} Colab balance: {bal:.1f} compute units.\n", flush=True)
    if not paths.key_file.exists():
        fd = os.open(str(paths.key_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(("sk-basalt-" + secrets.token_hex(24) + "\n").encode())
    if not paths.ssh_key.exists():
        rc, out = run_cmd([find_tool("ssh-keygen"), "-q", "-t", "ed25519", "-N", "", "-C", "basalt-colab", "-f", str(paths.ssh_key)], 30)
        if rc:
            sys.exit("ssh-keygen failed: " + out)
    if not paths.config_file.exists():
        save_config(cfg, paths)
    write_opencode_config(paths, cfg, cfg.proxy.port)
    return bal


def ensure_detached_proxy(paths: Paths) -> dict[str, Any]:
    held = serve_running(paths)
    if held:
        return held
    paths.ensure_dirs()
    extra = {"BASALT_COLAB_HOME": str(paths.config_dir)} if os.environ.get("BASALT_COLAB_HOME") else None
    with paths.serve_out_file.open("wb") as out:
        p = spawn_detached([sys.executable, "-m", "basalt_colab", "serve", "--detached"], out, extra_env=extra)
    t0 = time.time()
    while not held:
        if p.poll() is not None or time.time() - t0 > 30:
            raw = (read_bytes(paths.serve_out_file) or b"").decode("utf-8", "replace")
            sys.exit(f"The local endpoint did not start: {raw}")
        time.sleep(0.3)
        held = serve_running(paths)
    return held


def format_telemetry(b: dict[str, Any] | None) -> str:
    if not isinstance(b, dict):
        return ""
    parts: list[str] = []
    if b.get("busy") and b.get("live_tok_s") is not None:
        parts.append(f"{b['live_tok_s']:.1f} tok/s")
    elif b.get("last_tok_s") is not None:
        parts.append(f"{b['last_tok_s']:.1f} tok/s")
    if b.get("hit_rate") is not None:
        parts.append(f"hit {b['hit_rate'] * 100:.0f}%")
    if b.get("pcie_share") is not None:
        parts.append(f"pcie {b['pcie_share'] * 100:.1f}%")
    return " · ".join(parts)


def endpoint_info(paths: Paths, cfg: Config, manifest: Manifest, port: int, bal: float | None = None) -> None:
    me_cmd = cli_name()
    host = cfg.proxy.host
    ms = manifest.model(cfg.basalt.model) if cfg.basalt.is_mistral5 else None
    pack = manifest.pack(cfg.basalt.quant)
    est_speed = (
        ms.estimated_speed_tok_s
        if ms and ms.estimated_speed_tok_s > 0
        else (pack.estimated_speed_tok_s if pack else manifest.estimated_speed_tok_s)
    )
    rows = (
        ("Console", f"http://{host}:{port}/_console"),
        ("Web UI", f"http://{host}:{port}/"),
        ("Base URL", f"http://{host}:{port}/v1"),
        ("API key", read_api_key(paths)),
        ("Model", f"{cfg.basalt.effective_model_alias} (effort {cfg.basalt.effort}, {cfg.describe_uncensor()})"),
        ("Engine", f"{cfg.describe_engine()} · ~{est_speed:.0f} tok/s"),
    )
    print()
    for name, value in rows:
        print(f"  {name:<10} {paint(value, 'bold')}")
    print()
    shell_hint = (
        f"{me_cmd} env --powershell | Out-String | Invoke-Expression"
        if IS_WIN
        else f'eval "$({me_cmd} env)"'
    )
    for name, value in (
        ("Try it", f'{me_cmd} ask "Hello!"'),
        ("Console", f"{me_cmd} console"),
        ("Agents", f"{me_cmd} connect [dsh|claude|codex|opencode|openai]"),
        ("Shell env", shell_hint),
        ("Stop", f"{me_cmd} down"),
    ):
        print(f"  {name:<10} {paint(value, 'cyan')}")
    bal_str = f" · balance {bal:.1f}" if bal is not None else ""
    print("\n" + paint(f"  About {manifest.g4_cu_per_hour:g} compute units/hr{bal_str} · stops after {minutes(cfg.colab.idle_min)} idle", "dim"))


def stopped_note(kind: str, rest: str) -> None:
    if kind != "STOPPED":
        sys.exit(f"The GPU may still be running. Run this again: {cli_name()} down")
    cu, ran = (rest.split() + ["None", "None"])[:2]
    done = paint(glyph("✓", "+") + " Stopped", "bold", "green")
    if cu != "None" and ran != "None":
        print(f"{done} · the GPU ran {mmss(float(ran))} · {units(float(cu))}")
    else:
        print(f"{done} · nothing is running or billed now")


def watch_event(prev: str, state: str, st: dict[str, Any]) -> str:
    stop = st.get("last_stop") or {}
    if state in ("stopping", "off") and prev in ("ready", "starting"):
        if st.get("last_error") and prev == "starting":
            return paint("start failed: " + st["last_error"], "red")
        cost = f": ran {mmss(stop['ran'])}, {units(stop['cu'])}" if stop.get("ran") is not None else ""
        why = (
            f"after {minutes(st['idle_stop_min'])} without requests"
            if stop.get("reason", "").startswith("idle")
            else stop.get("reason", "")
        )
        return f"GPU stopped {why}{cost}"
    if state == "starting":
        return "GPU starting for a new request"
    if state == "ready":
        return paint("GPU ready", "green")
    return "GPU " + state


def _render_watch_frame(
    st: dict[str, Any], live: Live, prev: str | None, dots: tuple[str, str, str]
) -> str:
    state = "ready" if st["state"].startswith("ready") else st["state"]
    if prev and state != prev:
        live.line(f"  {paint(time.strftime('%H:%M'), 'dim')}  {watch_event(prev, state, st)}")
    spent = f"ran {mmss(st['ran'])} · {units(st['cu'])}" if st.get("ran") is not None else ""
    if state == "ready":
        left = min(st["idle_stop_min"] * 60 - st["idle_s"], st["max_hours"] * 3600 - (st["ran"] or 0))
        doing = (
            f"answering {st['active']} request{'' if st['active'] == 1 else 's'}"
            if st["active"]
            else f"idle {mmss(st['idle_s'])} · stops in {mmss(left)}"
        )
        perf = format_telemetry(st.get("basalt"))
        tail = " · ".join(p for p in (perf, spent) if p)
        live.put([("  ", ()), (dots[0] + " GPU running", ("green", "bold")), ("   " + doing + "   ", ()), (tail, ("dim",))])
    elif state in ("starting", "stopping"):
        what = "starting · " + st["stage"] if state == "starting" else "stopping"
        live.put([("  ", ()), (dots[1] + " GPU " + what, ("cyan",)), ("   " + spent, ("dim",))])
    else:
        live.put([("  ", ()), (dots[2] + " GPU off", ("bold",)), ("   starts on the next request (~2-3 min)", ("dim",))])
    return state


def watch_loop(paths: Paths, cfg: Config, port: int) -> None:
    if not TTY[0]:
        return
    print(paint("\n  Ctrl+C closes this view; the endpoint keeps running.\n", "dim"))
    live, prev, dots = Live(), None, (glyph("●", "*"), glyph("◌", "~"), glyph("○", "o"))
    conn: http.client.HTTPConnection | None = None
    try:
        while True:
            try:
                conn, r = control_call(paths, cfg, port, "/_control/events", None, 30)
                if r.status != 200:
                    conn.close()
                    conn = None
                    raise OSError(f"HTTP {r.status}")
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data: "):
                        continue
                    st = json.loads(line[6:])
                    if isinstance(st, dict) and "state" in st:
                        prev = _render_watch_frame(st, live, prev, dots)
                conn.close()
                conn = None
            except (OSError, ValueError, http.client.HTTPException):
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
                    conn = None
            if fetch_live_status(paths, cfg, port, timeout=1.5) is None:
                live.line(f"  {paint(time.strftime('%H:%M'), 'dim')}  the endpoint has stopped")
                return
            time.sleep(0.5)
    except KeyboardInterrupt:
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
        live.clear()
        me_cmd = cli_name()
        print(
            f"\n  Closed live view; endpoint keeps running.\n"
            f"  {paint('Live view', 'dim')} {paint(me_cmd + ' watch', 'cyan')}   "
            f"{paint('Console', 'dim')} {paint(me_cmd + ' console', 'cyan')}   "
            f"{paint('Stop', 'dim')} {paint(me_cmd + ' down', 'cyan')}"
        )


def _parse_num(text: str, low: float, high: float) -> int | float | None:
    try:
        v = float(text)
    except ValueError:
        return None
    return (int(v) if v == int(v) else v) if low <= v <= high else None


def _parse_yes_no(text: str) -> bool | None:
    return {"y": True, "yes": True, "true": True, "n": False, "no": False, "false": False}.get(text.lower())


def interactive_config_wizard(paths: Paths, cfg: Config) -> Config | None:
    if not (sys.stdin and sys.stdin.isatty()):
        return None
    print(f"{paint('Configuration', 'bold')}  {paint('Enter keeps the value in brackets', 'dim')}\n")
    new = cfg.clone()
    new.basalt.model = pick("Model family", "deepseek41 (default) | mistral5", cfg.basalt.model, model_value)
    if new.basalt.is_mistral5:
        default_q = cfg.basalt.quant if cfg.basalt.quant in MISTRAL5_QUANTS else "mxfp4"
        new.basalt.quant = pick(
            "Quant pack",
            "mxfp4 (Mistral 5 Flash 422B) | custom",
            default_q,
            lambda t: q if (q := quant_value(t)) in MISTRAL5_QUANTS else None,
        )
        if new.basalt.spec == 6 and not cfg.basalt.is_mistral5:
            new.basalt.spec = 4
    else:
        default_q = cfg.basalt.quant if cfg.basalt.quant in DEEPSEEK_QUANTS else DEFAULT_QUANT
        new.basalt.quant = pick(
            "Quant pack",
            "stq-1.75 (1214 STQ default) | ud-iq1_m (1214 fast boot) | custom",
            default_q,
            lambda t: q if (q := quant_value(t)) in DEEPSEEK_QUANTS else None,
        )
        if new.basalt.spec == 4 and cfg.basalt.is_mistral5:
            new.basalt.spec = 6
    if new.basalt.quant == "custom":
        new.basalt.pack_url = pick(
            "Pack URL",
            "https://.../model.basalt",
            cfg.basalt.pack_url or "",
            lambda t: t.strip() if re.match(r"^https?://", t.strip()) and "'" not in t else None,
        )
    else:
        new.basalt.pack_url = ""
    new.basalt.max_context = pick("Context/slot", "32K..1M (shared KV pool)", short_context(cfg.basalt.max_context), context_value)
    new.basalt.max_running = int(
        pick("Max running", "1..64 slots (default 4; 0=engine default 1)", cfg.basalt.max_running, lambda t: int(t) if t.isdigit() and 0 <= int(t) <= 64 else None)
    )
    if new.basalt.is_mistral5:
        new.basalt.routing_mode = "exact"
        default_kv = cfg.basalt.kv if cfg.basalt.kv in ("fp8", "int8") else "fp8"
        new.basalt.kv = pick("KV precision", "fp8 or int8", default_kv, lambda t: t.lower() if t.lower() in ("fp8", "int8") else None)
        new.basalt.kv_resident = pick("KV residency", "auto (host RAM) | host | 0 (VRAM)", cfg.basalt.kv_resident, kv_resident_value)
    else:
        new.basalt.routing_mode = pick("Routing", "exact (lossless) | balanced (lossy)", cfg.basalt.routing_mode, routing_mode_value)
        default_kv = cfg.basalt.kv if cfg.basalt.kv in ("fp8", "fp16") else "fp8"
        new.basalt.kv = pick("KV precision", "fp8 (0.97G@1M) or fp16", default_kv, lambda t: t.lower() if t.lower() in ("fp8", "fp16") else None)
        if new.basalt.kv_resident == "host":
            new.basalt.kv_resident = "auto"
    new.basalt.answer_room = pick("Answer room", "auto (anti-trunc) or 0..65536", cfg.basalt.answer_room, answer_room_value)
    new.basalt.effort = pick("Effort", "none, low, high, max, or 1-100 (live)", cfg.basalt.effort, effort_value)
    new.colab.idle_min = float(pick("Idle stop", "minutes 1-120 (live)", f"{cfg.colab.idle_min:g}", lambda t: _parse_num(t, 1, 120)))
    new.colab.max_hours = float(pick("Hard stop", "hours 1-24 (live)", f"{cfg.colab.max_hours:g}", lambda t: _parse_num(t, 1, 24)))
    new.basalt.uncensor = bool(pick("Uncensored", "mrfakename in-place abliteration, y/n", "y" if cfg.basalt.uncensor else "n", _parse_yes_no))
    if new.basalt.uncensor:
        new.basalt.uncensor_scale = float(pick("Uncensor scale", "0.5-2.0 (1.0=std, 1.2=stronger)", f"{cfg.basalt.uncensor_scale:g}", lambda t: _parse_num(t, 0.0, 2.0)))
    new.basalt.ref = pick("Basalt ref", "blank=pinned, or tag/branch", cfg.basalt.ref or "-", lambda t: "" if t in ("-", "pinned", "") else t)
    save_config(new, paths)
    print(f"\n  {paint(glyph('✓', '+'), 'green')} Saved {paint(str(paths.config_file), 'dim')}\n")
    return new


def encode_image_url(path: str) -> str:
    if not os.path.isfile(path):
        sys.exit(f"image file not found: {path}")
    mime = mimetypes.guess_type(path)[0] or "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def read_piped_stdin(has_prompt: bool) -> str:
    if not sys.stdin or sys.stdin.isatty():
        return ""
    if has_prompt:
        if IS_WIN:
            return ""
        try:
            rlist, _, _ = select.select([sys.stdin], [], [], 0.05)
            if not rlist:
                return ""
        except (OSError, ValueError):
            return ""
    return sys.stdin.read().strip()


def run_ask(paths: Paths, cfg: Config, opts: dict[str, Any]) -> None:
    held = serve_running(paths)
    if not held:
        sys.exit(f"The endpoint is not running. Start it first: {cli_name()} up")
    port = int(held["port"])
    live_st = fetch_live_status(paths, cfg, port)
    model = str((live_st or {}).get("model") or cfg.basalt.effective_model_alias)
    prompt = opts["prompt"]
    images = opts["images"]
    piped = read_piped_stdin(bool(prompt or images))
    if piped and prompt:
        prompt = piped + "\n\n" + prompt
    elif piped:
        prompt = piped
    elif not prompt:
        prompt = "Describe this image." if images else "Hello!"
    content: Any = (
        [{"type": "text", "text": prompt}] + [{"type": "image_url", "image_url": {"url": encode_image_url(p)}} for p in images]
        if images
        else prompt
    )
    messages: list[dict[str, Any]] = []
    if opts["system"]:
        messages.append({"role": "system", "content": opts["system"]})
    messages.append({"role": "user", "content": content})
    body: dict[str, Any] = {
        "model": model,
        "stream": True,
        "stream_options": {"include_usage": True},
        "messages": messages,
    }
    if opts["effort"]:
        body["reasoning_effort"] = opts["effort"]
    if opts["max_tokens"] is not None:
        body["max_tokens"] = opts["max_tokens"]

    t_req = time.time()
    conn, r = http_call(
        port,
        "POST",
        "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Authorization": "Bearer " + read_api_key(paths), "Content-Type": "application/json"},
        UPSTREAM_TIMEOUT,
        cfg.proxy.host,
    )
    if r.status != 200:
        err_body = r.read()[:500].decode("utf-8", "replace")
        conn.close()
        sys.exit(f"HTTP {r.status}: {err_body}")

    live, part, timings, usage_obj, t_first = Live(), None, None, None, None
    got_answer, got_think = False, False
    show_think = TTY[0] and not opts["hide_think"]

    for raw in r:
        line = raw.decode("utf-8", "replace").strip()
        wait = re.match(r": starting gpu vm \((\d+) s\)(?: - (.*))?", line)
        if wait:
            live.show(mmss(float(wait.group(1))), wait.group(2) or "starting the GPU (~1.5-2 min)")
        if not line.startswith("data: {"):
            continue
        event = json.loads(line[6:])
        if event.get("error"):
            live.clear()
            conn.close()
            sys.exit(f"\nerror: {event['error'].get('message', event['error'])}")
        timings = event.get("timings") or timings
        if event.get("usage"):
            usage_obj = event["usage"]
        for ch in event.get("choices", []):
            delta = ch.get("delta") or {}
            for kind, text in (("think", delta.get("reasoning_content")), ("say", delta.get("content"))):
                if not text:
                    continue
                if t_first is None:
                    t_first = time.time()
                if kind == "think":
                    got_think = True
                    if not show_think:
                        continue
                else:
                    got_answer = True
                live.clear()
                if kind == "think" and part is None:
                    sys.stdout.write(paint(f"{glyph('╭─', '---')} thinking\n", "dim"))
                elif kind == "say" and part == "think":
                    sys.stdout.write(paint(f"\n{glyph('╰─', '---')}\n\n", "dim"))
                part = kind
                sys.stdout.write(paint(text, "dim") if kind == "think" else text)
                sys.stdout.flush()
    t_end = time.time()
    conn.close()
    live.clear()
    if part == "think" and show_think:
        sys.stdout.write(paint(f"\n{glyph('╰─', '---')}", "dim"))
    print()
    if not got_answer and got_think and TTY[0]:
        print(paint("  (thinking finished without final answer — try a larger --max-tokens or --no-think)", "yellow"))
    if TTY[0]:
        if timings and timings.get("predicted_n"):
            print(paint(f"  {model}: {timings['predicted_n']} tokens at {timings.get('predicted_per_second', 0):.1f} tok/s", "dim"))
        elif usage_obj and usage_obj.get("completion_tokens") and t_first is not None:
            n = int(usage_obj["completion_tokens"])
            dec_s = max(0.001, t_end - t_first)
            ttft = max(0.0, t_first - t_req)
            print(paint(f"  {model}: {n} tokens · TTFT {ttft:.2f}s · {n / dec_s:.1f} tok/s", "dim"))
