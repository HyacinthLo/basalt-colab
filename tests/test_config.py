"""Unit tests for basalt_colab config, paths, manifest, usage ledger, clients, CLI, and colab helpers."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basalt_colab import colab, config, manifest, paths, proxy, usage  # noqa: E402


class ConfigAndUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="bcolab-unit-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.p = paths.get_paths(home_override=self.tmp, vm_override=ROOT / "basalt_colab" / "vm")
        self.p.ensure_dirs()
        self.p.key_file.write_text("sk-ds41-" + "a" * 48 + "\n", encoding="utf-8")

    def test_manifest_and_vm_files_in_sync(self) -> None:
        m = manifest.load_manifest(self.p.vm_dir)
        self.assertEqual(m.basalt_tag, "v0.12.0-r2")
        self.assertEqual(m.basalt_models, "deepseek41,mistral5")
        self.assertEqual(m.pack_model_id, config.DEFAULT_MODEL_ALIAS)
        self.assertEqual(m.pack_model_id, "DeepSeek-V4.1-Flash-1214-STQ-1.75")
        self.assertEqual(m.estimated_speed_tok_s, 160.6)
        self.assertIsNotNone(m.pack("stq-1.75"))
        self.assertIsNotNone(m.pack("ud-iq1_m"))
        self.assertIsNotNone(m.pack("mxfp4"))
        self.assertIsNone(m.pack("ud-iq2_xxs"))
        self.assertIsNone(m.pack("1017-ud-iq1_m"))
        self.assertIsNone(m.pack("ud-q2_k_xl"))
        self.assertIn("STQ-1.750bpw-v2.basalt", m.pack("stq-1.75").url)
        self.assertIn("1214-UD-IQ1_M.basalt", m.pack("ud-iq1_m").url)
        # Per-model and per-pack abliteration lookup
        u1214, s1214 = m.abliteration_for("ud-iq1_m")
        u_stq, s_stq = m.abliteration_for("stq-1.75")
        u_cust, s_cust = m.abliteration_for("custom", "https://example.test/DeepSeek-V4.1-Flash-1214-X.basalt")
        u_m5, s_m5 = m.abliteration_for("mxfp4", model="mistral5")
        self.assertIn("1214-abliterated", u1214)
        self.assertRegex(s1214, r"^[0-9a-f]{64}$")
        self.assertEqual((u_stq, s_stq), (u1214, s1214))
        self.assertEqual((u_cust, s_cust), (u1214, s1214))
        self.assertIn("NemoChonk-Flash-422B-A24B-Preview-abliterated", u_m5)
        self.assertEqual(s_m5, "c57797460a8a8229e6cb97138a71fc9e827e0146d67c134e0183dd3a32b9e9a7")
        self.assertNotEqual(s1214, s_m5)
        self.assertEqual(colab.missing_vm_files(self.p.vm_dir), [])

    def test_config_toml_roundtrip_validation_and_hot_cold_diff(self) -> None:
        cfg = config.Config()
        cfg.basalt.quant = "ud-iq1_m"
        cfg.basalt.max_context = 1048576
        cfg.basalt.max_running = 8
        cfg.basalt.kv = "fp16"
        cfg.basalt.effort = "high"
        cfg.basalt.uncensor_scale = 1.2
        cfg.basalt.ref = "main"
        cfg.basalt.sampling.temperature = 0.7
        cfg.basalt.sampling.top_p = 0.95
        config.save_config(cfg, self.p)

        loaded = config.load_config(self.p, apply_env=False)
        self.assertEqual(loaded.to_dict(), cfg.to_dict())
        self.assertEqual(loaded.basalt.effective_model_alias, "DeepSeek-V4.1-Flash-1214-UD-IQ1_M")
        self.assertEqual(loaded.basalt.max_context, 1048576)
        self.assertEqual(loaded.basalt.sampling.to_basalt_dict(), {"temperature": 0.7, "top-p": 0.95})
        self.assertEqual(loaded.describe_uncensor(), "uncensored ×1.2")

        # Hot vs cold diff
        hot_only = loaded.clone()
        hot_only.basalt.effort = "max"
        hot_only.colab.idle_min = 25
        hot, cold = config.diff_hot_cold(loaded, hot_only)
        self.assertEqual(sorted(hot), ["basalt.effort", "colab.idle_min"])
        self.assertEqual(cold, [])

        cold_change = loaded.clone()
        cold_change.basalt.kv = "fp8"
        cold_change.basalt.uncensor_scale = 1.0
        _, cold2 = config.diff_hot_cold(loaded, cold_change)
        self.assertEqual(sorted(cold2), ["basalt.kv", "basalt.uncensor_scale"])

        # Context & quant parsers (legacy 1017 presets removed; 1214 + mxfp4 + custom active)
        self.assertEqual(
            [config.context_value(v) for v in ("32k", "262K", "512k", "1M", "5000", "4095", "2000000", "abc")],
            [32768, 262144, 524288, 1048576, 5120, None, None, None],
        )
        self.assertEqual(
            [config.quant_value(v) for v in ("iq1_m", "1214-ud-iq1_m", "stq-1.75", "1017-ud-iq1_m", "UD-IQ2_XXS", "mxfp4", "custom", "nvfp4")],
            ["ud-iq1_m", "ud-iq1_m", "stq-1.75", None, None, "mxfp4", "custom", None],
        )

        # Validation rejects out-of-range values
        bad = loaded.clone()
        bad.basalt.max_running = 65
        with self.assertRaises(config.ConfigError):
            config.validate_config(bad)

        bad_kv = loaded.clone()
        bad_kv.basalt.kv = "int4"
        with self.assertRaises(config.ConfigError):
            config.validate_config(bad_kv)

        bad_scale = loaded.clone()
        bad_scale.basalt.uncensor_scale = 2.5
        with self.assertRaises(config.ConfigError):
            config.validate_config(bad_scale)

    def test_boot_vars_and_cmd(self) -> None:
        m = manifest.load_manifest(self.p.vm_dir)
        cfg = config.Config()
        cfg.basalt.quant = "ud-iq1_m"
        cfg.basalt.max_context = 524288
        cfg.basalt.uncensor_scale = 1.25
        cfg.basalt.ref = "v0.5.8"
        cfg.basalt.sampling.temperature = 0.8
        bv = cfg.boot_vars(manifest=m)
        self.assertEqual(bv["MODEL_QUANT"], "ud-iq1_m")
        self.assertEqual(bv["MODEL_ALIAS"], "DeepSeek-V4.1-Flash-1214-UD-IQ1_M")
        self.assertIn("1214-UD-IQ1_M.basalt", bv["MODEL_URL"])
        self.assertEqual(bv["CTX"], "524288")
        self.assertEqual(bv["RAM_BUDGET"], "0")
        self.assertEqual(bv["UNCENSOR"], "1")
        self.assertEqual(bv["UNCENSOR_SCALE"], "1.25")
        self.assertEqual(bv["BASALT_REF"], "v0.5.8")
        self.assertEqual(bv["VISION_MODE"], "dynamic")
        self.assertEqual(bv["BASALT_SAMPLING_JSON"], '{"temperature":0.8}')
        cmd = colab.boot_cmd(bv)
        self.assertIn("setsid nohup bash vm/boot.sh", cmd)
        self.assertNotIn("libpin.so", cmd)

        # Custom quant requires explicit self-hosted pack_url
        cust = config.Config()
        cust.basalt.quant = "custom"
        with self.assertRaises(config.ConfigError):
            cust.boot_vars(manifest=m)
        cust.basalt.pack_url = "https://huggingface.co/me/ds41/resolve/main/DeepSeek-V4.1-Flash-1214-Custom.basalt"
        bv2 = cust.boot_vars(manifest=m)
        self.assertEqual(bv2["MODEL_ALIAS"], "DeepSeek-V4.1-Flash-1214-Custom")
        self.assertEqual(bv2["MODEL_URL"], cust.basalt.pack_url)

    def test_usage_ledger_aggregation(self) -> None:
        ledger = usage.UsageLedger(self.p.usage_file)
        now = time.time()
        ledger.record(session="basalt-ds41", started_ts=now - 1800, stopped_ts=now - 600, reason="idle 10.0 min", ran_s=1200, cu_est=2.97, served=14)
        ledger.record(session="basalt-ds41", started_ts=now - 300, stopped_ts=now, reason="down", ran_s=300, cu_est=0.74, served=3)
        s = ledger.summary(days=7, active_ran_s=180, active_cu=0.45)
        self.assertEqual(s["sessions_count"], 2)
        self.assertAlmostEqual(s["today_cu"], 4.16, places=2)
        self.assertEqual(len(s["daily"]), 7)
        self.assertEqual(s["recent"][0]["reason"], "down")

    def test_rewrite_request_and_parse_ask(self) -> None:
        from basalt_colab.cli import build_parser

        cfg = config.Config()
        self.assertEqual(cfg.basalt.effort, "high")
        # Default "high" matches Basalt/DeepSeek native default (omits redundant injection)
        chat_def = json.loads(proxy.rewrite_request(json.dumps({"model": "claude-haiku-4-5", "messages": []}).encode(), cfg))
        self.assertEqual(chat_def["model"], config.DEFAULT_MODEL_ALIAS)
        self.assertNotIn("reasoning_effort", chat_def)

        # Non-default configured effort ("low", "none", "max") injects into OpenAI chat, responses & thinking-enabled messages
        cfg.basalt.effort = "low"
        chat = json.loads(proxy.rewrite_request(json.dumps({"model": "claude-haiku-4-5", "messages": []}).encode(), cfg))
        self.assertEqual((chat["model"], chat["reasoning_effort"]), (config.DEFAULT_MODEL_ALIAS, "low"))
        resp = json.loads(proxy.rewrite_request(json.dumps({"model": "gpt-5", "input": "hi"}).encode(), cfg, "/v1/responses"))
        self.assertEqual((resp["model"], resp["reasoning"]), (config.DEFAULT_MODEL_ALIAS, {"effort": "low"}))
        self.assertNotIn("reasoning_effort", resp)
        # Unasked Anthropic helper calls stay non-thinking (no forced output_config.effort)
        anth = json.loads(proxy.rewrite_request(json.dumps({"model": "claude-sonnet-4-5", "messages": []}).encode(), cfg, "/v1/messages"))
        self.assertEqual(anth["model"], config.DEFAULT_MODEL_ALIAS)
        self.assertNotIn("reasoning_effort", anth)
        self.assertNotIn("output_config", anth)
        # Thinking-enabled Anthropic requests receive configured effort via output_config.effort
        anth_th = json.loads(proxy.rewrite_request(
            json.dumps({"model": "claude-sonnet-4-5", "thinking": {"type": "enabled"}, "messages": []}).encode(), cfg, "/v1/messages",
        ))
        self.assertEqual(anth_th["output_config"]["effort"], "low")
        # Configured effort = "none" disables thinking across Chat, Responses, and Anthropic Messages on DeepSeek V4.1
        cfg.basalt.effort = "none"
        chat_none = json.loads(proxy.rewrite_request(json.dumps({"model": "x", "messages": []}).encode(), cfg))
        self.assertEqual(chat_none["reasoning_effort"], "none")
        anth_none = json.loads(proxy.rewrite_request(json.dumps({"model": "claude", "messages": []}).encode(), cfg, "/v1/messages"))
        self.assertEqual(anth_none["thinking"], {"type": "disabled"})
        comp = json.loads(proxy.rewrite_request(json.dumps({"model": "gpt-3.5-turbo-instruct", "prompt": "hi"}).encode(), cfg, "/v1/completions"))
        self.assertEqual(comp["model"], config.DEFAULT_MODEL_ALIAS)
        self.assertNotIn("reasoning_effort", comp)
        self.assertNotIn("reasoning", comp)
        cfg.proxy.strict_model = True
        strict = json.loads(proxy.rewrite_request(json.dumps({"model": "other", "messages": []}).encode(), cfg))
        self.assertEqual(strict["model"], "other")

        # Official DeepSeek compatibility aliases across all 3 APIs (minimal->low, medium/xhigh->high, ultra->max)
        cfg.proxy.strict_model = False
        cfg.basalt.effort = "high"
        c_med = json.loads(proxy.rewrite_request(
            json.dumps({"model": "x", "reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "minimal"}, "messages": []}).encode(),
            cfg, "/v1/chat/completions",
        ))
        self.assertEqual(c_med["reasoning_effort"], "high")
        self.assertEqual(c_med["chat_template_kwargs"]["reasoning_effort"], "low")
        r_med = json.loads(proxy.rewrite_request(
            json.dumps({"model": "gpt-5", "reasoning": {"effort": "medium"}, "input": "hi"}).encode(),
            cfg, "/v1/responses",
        ))
        self.assertEqual(r_med["reasoning"]["effort"], "high")
        r_xhi = json.loads(proxy.rewrite_request(
            json.dumps({"model": "gpt-5", "reasoning": {"effort": "xhigh"}, "input": "hi"}).encode(),
            cfg, "/v1/responses",
        ))
        self.assertEqual(r_xhi["reasoning"]["effort"], "high")
        m_ult = json.loads(proxy.rewrite_request(
            json.dumps({"model": "claude", "output_config": {"effort": "ultra"}, "messages": []}).encode(),
            cfg, "/v1/messages",
        ))
        self.assertEqual(m_ult["output_config"]["effort"], "max")

        parser = build_parser()
        ns_img = parser.parse_args(["ask", "--max", "--image", "a.png", "hi"])
        self.assertEqual((ns_img.effort_max, ns_img.images, ns_img.prompt), (True, ["a.png"], ["hi"]))
        ns_eff = parser.parse_args(["ask", "--effort", "75", "hello", "world"])
        self.assertEqual((ns_eff.effort, ns_eff.images, ns_eff.prompt), ("75", [], ["hello", "world"]))

    def test_bundle_lf_modes_and_log_redaction(self) -> None:
        vm_crlf = self.tmp / "vmcrlf"
        files = colab.vm_files(self.p.vm_dir)
        for f in files:
            dst = vm_crlf / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((self.p.vm_dir / f).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        p_crlf = paths.Paths(self.p.config_dir, self.p.state_dir, vm_crlf)
        out = self.tmp / "b.tgz"
        colab.build_bundle(p_crlf, out)
        with tarfile.open(out) as t:
            names = {m.name: m.mode for m in t.getmembers()}
            body = {m.name: t.extractfile(m).read() for m in t.getmembers()}
        self.assertIn("vm/manifest.json", names)
        self.assertFalse([n for n, b in body.items() if b"\r" in b])
        self.assertEqual(names["secrets/key"], 0o600)

        logger = colab.Logger(self.p, echo=False)
        key = colab.read_api_key(self.p)
        logger.log(f"secret {key} and Authorization: Bearer tok123")
        txt = self.p.log_file.read_text(encoding="utf-8")
        self.assertNotIn(key, txt)
        self.assertNotIn("tok123", txt)

    def test_profiles(self) -> None:
        cfg = config.Config()
        self.assertEqual(cfg.colab.session, "basalt-colab")
        self.assertEqual((cfg.basalt.max_context, cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib, cfg.basalt.engram_cache_mib),
                         (1048576, 4, "exact", 450, 4096))
        self.assertIn("1M×4", cfg.describe_engine())
        self.assertIn("route exact", cfg.describe_engine())
        partial = config.parse_toml("[basalt]\nquant = 'ud-iq1_m'\neffort = 'off'\n")
        self.assertEqual((partial.basalt.quant, partial.basalt.routing_mode, partial.basalt.vram_reserve_mib, partial.basalt.pool_workers, partial.basalt.effort),
                         ("ud-iq1_m", "exact", 450, 0, "none"))
        cfg.apply_profile("solo")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (1, "exact", 400))
        self.assertIn("1M×1", cfg.describe_engine())
        # Legacy alias solo-fast maps to lossless solo
        cfg.apply_profile("balanced")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (4, "balanced", 450))
        self.assertIn("route balanced (lossy)", cfg.describe_engine())
        cfg.apply_profile("solo-fast")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (1, "exact", 400))
        cfg.apply_profile("exact")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (4, "exact", 450))
        with self.assertRaises(config.ConfigError):
            cfg.apply_profile("unknown")


    def test_v03_clients_config_get_set_answer_room_and_wait_gpu(self) -> None:
        from basalt_colab import clients
        from basalt_colab.cli import build_parser

        # Default answer_room is 'auto' (matching Basalt upstream); quant defaults to stq-1.75; idle_min=30m; wait_gpu_min=120m
        cfg = config.Config()
        self.assertEqual(cfg.basalt.quant, "stq-1.75")
        self.assertEqual(cfg.basalt.answer_room, "auto")
        self.assertEqual(cfg.colab.idle_min, 30.0)
        self.assertEqual(cfg.colab.wait_gpu_min, 120.0)
        self.assertEqual(cfg.boot_vars(manifest=manifest.load_manifest(self.p.vm_dir))["ANSWER_ROOM"], "auto")

        # config get/set with auto-reflected leaf names & dotted keys
        k, v = config.get_config_value(cfg, "answer_room")
        self.assertEqual((k, v), ("basalt.answer_room", "auto"))
        cfg2, k2, v2 = config.set_config_value(cfg, "answer_room", "2048")
        self.assertEqual((k2, v2), ("basalt.answer_room", "2048"))
        cfg3, k3, v3 = config.set_config_value(cfg2, "wait_gpu_min", "45")
        self.assertEqual((k3, v3), ("colab.wait_gpu_min", 45.0))
        cfg4, k4, v4 = config.set_config_value(cfg3, "temperature", "0.7")
        self.assertEqual((k4, v4), ("basalt.sampling.temperature", 0.7))
        hot, cold = config.diff_hot_cold(cfg2, cfg3)
        self.assertEqual((hot, cold), (["colab.wait_gpu_min"], []))
        with self.assertRaises(config.ConfigError):
            config.set_config_value(cfg, "answer_room", "badval")
        with self.assertRaises(config.ConfigError):
            config.get_config_value(cfg, "nonexistent.key")

        # ask extended flags via strict argparse
        parser = build_parser()
        ns_ask = parser.parse_args(["ask", "--no-think", "--hide-think", "--max-tokens", "512", "--system", "be brief", "hi"])
        self.assertTrue(ns_ask.no_think)
        self.assertTrue(ns_ask.hide_think)
        self.assertEqual(ns_ask.max_tokens, 512)
        self.assertEqual(ns_ask.system, "be brief")
        self.assertEqual(ns_ask.prompt, ["hi"])

        # Client config generation (DeepSeek Harness + Claude + Codex + OpenCode + OpenAI)
        cfg_iq1, _, _ = config.set_config_value(cfg, "quant", "ud-iq1_m")
        ep = clients.ClientEndpoint.from_config(cfg_iq1, "sk-ds41-testkey", port=18080, paths=self.p)
        all_b = clients.all_client_bundles(ep)
        self.assertEqual([c["id"] for c in all_b["clients"]], ["dsh", "claude", "codex", "opencode", "openai"])
        self.assertEqual(all_b["endpoint"]["model"], "DeepSeek-V4.1-Flash-1214-UD-IQ1_M")

        dsh_b = clients.client_bundle(ep, "harness")
        self.assertEqual(dsh_b["id"], "dsh")
        self.assertIn("- id: llm-pi-ai", dsh_b["snippet"])
        self.assertIn("apiKeyEnv: BASALT_API_KEY", dsh_b["snippet"])
        self.assertIn("supportsDeveloperRole: false", dsh_b["snippet"])
        self.assertIn("maxTokensField: max_tokens", dsh_b["snippet"])
        self.assertIn("off: none", dsh_b["snippet"])
        self.assertIn("reasoning: high", dsh_b["snippet"])
        # Regression check: Basalt DeepSeek-V4.1 rejects 'medium'
        self.assertNotIn("medium", dsh_b["snippet"])
        self.assertIn("input: [text, image]", dsh_b["snippet"])
        self.assertIn("id: DeepSeek-V4.1-Flash-1214-UD-IQ1_M", dsh_b["snippet"])

        # Vision off omits image modality in dsh YAML
        cfg_novis, _, _ = config.set_config_value(cfg_iq1, "vision", "off")
        ep_nv = clients.ClientEndpoint.from_config(cfg_novis, "sk-ds41-testkey", port=18080, paths=self.p)
        self.assertIn("input: [text]", clients.dsh_patch_yaml(ep_nv))
        self.assertNotIn("image", clients.dsh_patch_yaml(ep_nv))

        # Claude, Codex, OpenCode snippets (OpenCode snippet must NOT embed plaintext key)
        self.assertIn("ANTHROPIC_BASE_URL", clients.client_bundle(ep, "claude")["snippet"])
        self.assertIn('wire_api = "responses"', clients.client_bundle(ep, "codex")["snippet"])
        oc = json.loads(clients.client_bundle(ep, "opencode")["snippet"])
        self.assertEqual(oc["model"], "basalt/DeepSeek-V4.1-Flash-1214-UD-IQ1_M")
        self.assertEqual(oc["provider"]["basalt"]["options"]["apiKey"], "{env:OPENAI_API_KEY}")
        self.assertEqual(clients.dsh_effort_default("50"), "low")
        self.assertEqual(clients.dsh_effort_default("high"), "high")
        self.assertEqual(clients.dsh_effort_default("95"), "max")
        self.assertEqual(clients.dsh_effort_default("20"), "low")

    def test_kernel_lock_argparse_and_static_console(self) -> None:
        from basalt_colab import console
        from basalt_colab.cli import _WAIT_GPU_DEFAULT, build_parser

        # Static web/console.html loaded cleanly via importlib.resources
        html = console.render_console_html()
        self.assertIn(b"<!doctype html>", html.lower())
        self.assertIn(b"/_control/events", html)
        self.assertIn(b"basalt-colab", html)

        # Strict argparse subparsers: valid combos & typo rejection
        parser = build_parser()
        ns1 = parser.parse_args(["up", "--quant", "ud-iq1_m", "--wait-gpu", "--detach"])
        self.assertEqual((ns1.cmd, ns1.quant, ns1.detach), ("up", "ud-iq1_m", True))
        self.assertIs(ns1.wait_gpu, _WAIT_GPU_DEFAULT)
        ns2 = parser.parse_args(["up", "--wait-gpu", "45"])
        self.assertEqual(ns2.wait_gpu, 45.0)
        ns3 = parser.parse_args(["up", "--wait-gpu=0"])
        self.assertEqual(ns3.wait_gpu, 0.0)
        ns4 = parser.parse_args(["ask", "--effort", "high", "--max-tokens", "256", "hello", "world"])
        self.assertEqual((ns4.effort, ns4.max_tokens, ns4.prompt), ("high", 256, ["hello", "world"]))

        env = dict(os.environ, PYTHONPATH=str(ROOT))
        r_typo = subprocess.run(
            [sys.executable, "-m", "basalt_colab", "up", "--qunat", "ud-iq1_m"],
            env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(r_typo.returncode, 2)
        self.assertIn("unrecognized arguments", r_typo.stderr)
        r_help = subprocess.run(
            [sys.executable, "-m", "basalt_colab", "up", "--help"],
            env=env, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(r_help.returncode, 0)
        self.assertIn("--wait-gpu", r_help.stdout)

        # Cross-platform OS kernel file lock (fcntl.flock / msvcrt.locking):
        # survives concurrent contention and releases instantly on hard kill (SIGKILL / TerminateProcess)
        lock_home = self.tmp / "lock_home"
        lp = paths.get_paths(home_override=lock_home, vm_override=self.p.vm_dir)
        lp.ensure_dirs()
        holder_code = (
            "import sys, time\n"
            "from pathlib import Path\n"
            "from basalt_colab import colab, paths\n"
            "p = paths.get_paths(home_override=Path(sys.argv[1]), vm_override=Path(sys.argv[2]))\n"
            "assert colab.take_lock(p, {'port': 18999}) is None\n"
            "print('LOCKED', flush=True)\n"
            "time.sleep(60)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code, str(lock_home), str(self.p.vm_dir)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            assert proc.stdout is not None
            line = proc.stdout.readline().strip()
            if line != "LOCKED":
                err = proc.stderr.read() if proc.stderr else ""
                self.fail(f"lock holder did not print LOCKED (got {line!r}): {err}")
            self.assertTrue(colab.is_lock_held(lp))
            running = colab.serve_running(lp)
            self.assertIsNotNone(running)
            self.assertEqual(running["port"], 18999)
            # Second caller cannot steal the lock and sees holder metadata
            contended = colab.take_lock(lp, {"port": 19000})
            self.assertIsNotNone(contended)
            self.assertEqual(contended["port"], 18999)
        finally:
            proc.kill()
            proc.wait(timeout=10)
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()

        # Even though serve.lock JSON remains on disk after hard kill, kernel released serve.lck immediately
        self.assertTrue(lp.lock_file.exists())
        self.assertFalse(colab.is_lock_held(lp))
        self.assertIsNone(colab.serve_running(lp))
        # Parent can immediately take and cleanly release the lock
        self.assertIsNone(colab.take_lock(lp, {"port": 19001}))
        self.assertTrue(colab.is_lock_held(lp))
        self.assertEqual(colab.serve_running(lp)["port"], 19001)
        colab.release_lock(lp)
        self.assertFalse(colab.is_lock_held(lp))

    def test_boot_overrides_hot_fields_meta_and_vm_state(self) -> None:
        from basalt_colab.lifecycle import VmState

        # VmState StrEnum serializes cleanly as plain JSON strings
        self.assertEqual(json.dumps({"state": VmState.READY}), '{"state": "ready"}')
        self.assertEqual(VmState.OFF, "off")

        # BootOverrides single-source validation + serialization + apply_to
        m = manifest.load_manifest(self.p.vm_dir)
        cfg = config.Config()
        ov = config.BootOverrides.from_dict({
            "wait_gpu": True,
            "wait_gpu_min": 45,
            "profile": "solo",
            "quant": "ud-iq1_m",
            "uncensor_scale": 1.2,
            "basalt_ref": "main",
        })
        applied = ov.apply_to(cfg, manifest=m)
        self.assertEqual((applied.basalt.max_running, applied.basalt.routing_mode, applied.basalt.vram_reserve_mib), (1, "exact", 400))
        self.assertEqual((applied.basalt.quant, applied.basalt.uncensor_scale, applied.basalt.ref), ("ud-iq1_m", 1.2, "main"))
        self.assertEqual(ov.resolve_wait_gpu(cfg), (True, 45.0))
        self.assertEqual(ov.to_dict()["quant"], "ud-iq1_m")
        # Original cfg is untouched (immutable apply_to)
        self.assertEqual(cfg.basalt.quant, "stq-1.75")
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(quant="bogus").apply_to(cfg, manifest=m)

        # HOT_FIELDS-driven apply_hot_from, hot_snapshot, and overlay_hot_dict
        overlaid = cfg.overlay_hot_dict({"effort": "max", "idle_min": 45, "orphan_boot_s": 60, "strict_model": True})
        dst = config.Config()
        dst.apply_hot_from(overlaid)
        snap = dst.hot_snapshot()
        self.assertEqual((snap["effort"], snap["idle_min"], snap["orphan_boot_s"], snap["strict_model"]), ("max", 45.0, 60.0, True))
        self.assertEqual(set(snap.keys()), {k.split(".", 1)[1] for k in config.HOT_FIELDS})

        # Shared Console schema metadata
        meta = config.config_meta()
        self.assertEqual(meta["quants"], list(config.VALID_QUANTS))
        self.assertEqual(set(meta["profiles"].keys()), set(config.PERFORMANCE_PROFILES.keys()))
        self.assertEqual(meta["hot_fields"], sorted(config.HOT_FIELDS))

    def test_colab_cli_supported_list_and_doctor_version_check(self) -> None:
        import importlib.util
        import stat
        from io import StringIO
        from unittest import mock

        from basalt_colab import cli

        m = manifest.load_manifest(self.p.vm_dir)
        pinned = m.colab_cli_pinned_version()
        self.assertEqual(pinned, "0.8.1")
        self.assertIn(pinned, m.colab_cli_supported)
        self.assertTrue(m.is_colab_cli_supported("0.7.5"))
        self.assertTrue(m.is_colab_cli_supported("0.7.6"))
        self.assertTrue(m.is_colab_cli_supported("0.8.0"))
        self.assertTrue(m.is_colab_cli_supported("0.8.1"))
        self.assertFalse(m.is_colab_cli_supported("0.9.0"))
        self.assertFalse(m.is_colab_cli_supported(None))

        self.assertEqual(colab.parse_colab_version("Version: 0.7.5\n"), "0.7.5")
        self.assertEqual(colab.parse_colab_version("Version: 0.8.1"), "0.8.1")
        self.assertEqual(
            colab.parse_colab_version("[colab] Notice: upgrade to 0.9.0 soon\nVersion: 0.8.1\n"),
            "0.8.1",
        )
        self.assertEqual(colab.parse_colab_version("1.0.0rc1"), "1.0.0rc1")
        self.assertIsNone(colab.parse_colab_version("no version here"))

        # Verify google-colab-cli 0.8.1 (#308) actionable assign error strings map to the right retry classes
        from basalt_colab import allocator, diagnostics

        msg_timeout = "[colab] Allocation request for G4 GPU timed out. Run `colab sessions` to check..."
        msg_502 = "[colab] Backend returned HTTP 502 while allocating G4 GPU. Otherwise, capacity..."
        msg_503 = "[colab] Backend returned HTTP 503 while allocating G4 GPU. Otherwise, capacity..."
        msg_412 = "[colab] Allocation refused (precondition failed). Run `colab stop` to free up a session."
        msg_400 = "[colab] Backend rejected accelerator 'G4'. You may not have quota or entitlement."
        self.assertTrue(diagnostics.UNCERTAIN_ALLOC_ERR_RE.search(msg_timeout))
        self.assertTrue(diagnostics.UNCERTAIN_ALLOC_ERR_RE.search(msg_502))
        self.assertFalse(diagnostics.UNCERTAIN_ALLOC_ERR_RE.search(msg_503))
        self.assertFalse(diagnostics.PERMANENT_ALLOC_ERR_RE.search(msg_503))
        self.assertFalse(diagnostics.RATE_LIMIT_ALLOC_ERR_RE.search(msg_503))
        self.assertTrue(diagnostics.RATE_LIMIT_ALLOC_ERR_RE.search(msg_412))
        self.assertTrue(diagnostics.PRECONDITION_ALLOC_ERR_RE.search(msg_412))
        self.assertTrue(diagnostics.PERMANENT_ALLOC_ERR_RE.search(msg_400))

        long_503 = (
            "[colab] Creating runtime...\n"
            "[colab] Backend returned HTTP 503 while allocating G4. If this is a newly entitled or "
            "first-time Colab account, open https://colab.research.google.com/ once in a browser to "
            "accept the Colab Terms of Service. Otherwise, capacity for this runtime may be "
            "temporarily unavailable; wait and retry, try another accelerator, or check `colab sessions`."
        )
        brief = allocator.brief_alloc_error(long_503, 180)
        self.assertTrue(brief.startswith("[colab] Backend returned HTTP 503 while allocating G4."), brief)
        self.assertLessEqual(len(brief), 180)

        # Prepare minimal credentials so doctor checks pass aside from what we test
        self.p.ensure_dirs()
        self.p.key_file.write_text("sk-test\n", encoding="utf-8")
        self.p.ssh_key.write_text("KEY\n", encoding="utf-8")
        cfg = config.Config()
        cfg.proxy.port = 0

        def run_doctor(detected: str | None, man: manifest.Manifest) -> str:
            buf = StringIO()
            with (
                mock.patch.object(cli.shutil, "which", return_value="/usr/bin/ssh"),
                mock.patch.object(cli, "colab_present", return_value=True),
                mock.patch.object(cli, "colab_cmd", return_value=["/usr/bin/colab", "--auth", "oauth2"]),
                mock.patch.object(cli, "colab_version", return_value=detected),
                mock.patch.object(cli, "colab_usage", return_value=(100.0, 0.0)),
                mock.patch.object(cli, "serve_running", return_value={"port": 18080, "pid": 123}),
                mock.patch("sys.stdout", buf),
            ):
                cli.cmd_doctor(self.p, cfg, man)
            return buf.getvalue()

        out_ok = run_doctor(pinned, m)
        self.assertIn(f"(v{pinned}, verified)", out_ok)

        out_older = run_doctor("0.7.5", m)
        self.assertIn(f"(v0.7.5, supported; latest verified: v{pinned})", out_older)

        out_unverified = run_doctor("0.9.0", m)
        self.assertIn("v0.9.0, unverified", out_unverified)
        self.assertIn(f"uv tool install --force {m.colab_cli}", out_unverified)

        # colab_env() injects Linux headless keyring shim unless user overrides PYTHON_KEYRING_BACKEND
        with mock.patch.object(colab.sys, "platform", "linux"), mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PYTHON_KEYRING_BACKEND", None)
            os.environ.pop("BASALT_COLAB_KEYRING_FILE", None)
            env_auto = colab.colab_env()
            self.assertEqual(env_auto["PYTHON_KEYRING_BACKEND"], "basalt_colab_keyring.FallbackFileKeyring")
            self.assertIn(str(colab.KEYRING_SHIM_DIR), env_auto["PYTHONPATH"].split(os.pathsep))
            self.assertTrue(env_auto["BASALT_COLAB_KEYRING_FILE"].endswith("colab_keyring.json"))

            env_custom = colab.colab_env({"PYTHON_KEYRING_BACKEND": "custom.Backend"})
            self.assertEqual(env_custom["PYTHON_KEYRING_BACKEND"], "custom.Backend")

        # FallbackFileKeyring: 0600 file store + native delegation + error fallback
        shim_file = colab.KEYRING_SHIM_DIR / "basalt_colab_keyring.py"
        spec = importlib.util.spec_from_file_location("basalt_colab_keyring_test", shim_file)
        assert spec is not None and spec.loader is not None
        kr_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kr_mod)
        kr = kr_mod.FallbackFileKeyring()

        store_file = self.tmp / "kr_store" / "colab_keyring.json"
        with mock.patch.dict(os.environ, {"BASALT_COLAB_KEYRING_FILE": str(store_file)}, clear=False):
            os.environ.pop("DBUS_SESSION_BUS_ADDRESS", None)
            self.assertIsNone(kr.get_password("google-colab-cli", "oauth_token"))
            kr.set_password("google-colab-cli", "oauth_token", '{"token":"abc"}')
            self.assertEqual(kr.get_password("google-colab-cli", "oauth_token"), '{"token":"abc"}')
            if not paths.IS_WIN:
                self.assertEqual(stat.S_IMODE(store_file.stat().st_mode), 0o600)
            kr.delete_password("google-colab-cli", "oauth_token")
            self.assertIsNone(kr.get_password("google-colab-cli", "oauth_token"))

            # When a native backend works, it is preferred over the file store
            native_mem: dict[tuple[str, str], str] = {}

            class WorkingNative:
                def get_password(self, s: str, u: str) -> str | None:
                    return native_mem.get((s, u))

                def set_password(self, s: str, u: str, p: str) -> None:
                    native_mem[(s, u)] = p

                def delete_password(self, s: str, u: str) -> None:
                    native_mem.pop((s, u), None)

            with mock.patch.object(kr_mod, "_native_backends", return_value=[WorkingNative()]):
                kr.set_password("google-colab-cli", "oauth_token", "native-tok")
                self.assertEqual(kr.get_password("google-colab-cli", "oauth_token"), "native-tok")
                self.assertEqual(native_mem[("google-colab-cli", "oauth_token")], "native-tok")

            # When a native backend raises, seamlessly falls back to file store
            class BrokenNative:
                def get_password(self, s: str, u: str) -> str | None:
                    raise RuntimeError("locked")

                def set_password(self, s: str, u: str, p: str) -> None:
                    raise RuntimeError("locked")

            with mock.patch.object(kr_mod, "_native_backends", return_value=[BrokenNative()]):
                kr.set_password("google-colab-cli", "oauth_token", "fallback-tok")
                self.assertEqual(kr.get_password("google-colab-cli", "oauth_token"), "fallback-tok")

        # prebuilt_sha256 must be pinned (64 lowercase hex chars) whenever prebuilt_url is set
        if m.prebuilt_url:
            self.assertRegex(m.prebuilt_sha256, r"^[0-9a-f]{64}$")

        # Installer selection avoids pipx on Python < 3.12 (google-colab-cli requires >= 3.12)
        self.assertEqual(cli.pick_colab_installer(None, "/usr/bin/pipx", py_ver=(3, 11)), "uv")
        self.assertEqual(cli.pick_colab_installer(None, "/usr/bin/pipx", py_ver=(3, 12)), "pipx")
        self.assertEqual(cli.pick_colab_installer("/usr/bin/uv", "/usr/bin/pipx", py_ver=(3, 12)), "uv")
        self.assertEqual(cli.pick_colab_installer(None, None, py_ver=(3, 12)), "uv")

        # build.sh enforces exact uv.lock version parity for Basalt v0.8.0+ and reuses verified prebuilt abliterate
        build_sh = (self.p.vm_dir / "build.sh").read_text(encoding="utf-8")
        self.assertIn('"$S/uv.lock" "$MISSING_REQ"', build_sh)
        self.assertIn('-r "$MISSING_REQ"', build_sh)
        self.assertNotIn('-r "$S/requirements.txt"', build_sh)
        self.assertIn('grep -a -q "BASALT_ENGRAM_MMAP"', build_sh)
        self.assertIn('grep -a -q "BASALT_ENGRAM_INFLIGHT"', build_sh)
        self.assertIn('grep -a -q "BASALT_PUNCH_FILE"', build_sh)
        self.assertIn('grep -a -q "host-mapped-elastic"', build_sh)
        self.assertNotIn("BASALT_ENGRAM_LAZY_OPEN", build_sh)
        self.assertNotIn("BASALT_ENGRAM_LAYOUT", build_sh)
        self.assertNotIn("BASALT_WAVE_FETCH_CMD", build_sh)
        self.assertNotIn("BASALT_ENGRAM_TAIL_FILE", build_sh)
        self.assertIn("abliterate.c.sha256", build_sh)
        self.assertIn('if [ -n "${ENGRAM_TRANSCODE_MODE:-}" ]', build_sh)
        boot_sh = (self.p.vm_dir / "boot.sh").read_text(encoding="utf-8")
        self.assertIn(': > "$R/timeline.txt"', boot_sh)
        self.assertNotIn("ENABLE_WAVE", boot_sh)

    def test_alloc_error_regexes_pacing_and_sessions(self) -> None:
        # 6) lifecycle.STEPS matches strict ram+ram timeline lines
        from basalt_colab import allocator, clients, diagnostics, lifecycle
        step_pats = {k: pat for k, pat, _ in lifecycle.STEPS}
        self.assertRegex("1s 00:00:01 stage0: selected fast local scratch /mnt/nvme/basalt_scratch", step_pats["stage0"])
        self.assertRegex("70s 00:01:10 engram done (/mnt/ram/engram.bin)", step_pats["engram"])
        for removed in ("engram_tail", "engram_finalize", "engram_delta"):
            self.assertNotIn(removed, step_pats)

        # Regression: random Colab notebook hashes containing hex status codes must NOT false-match
        self.assertIsNone(diagnostics.PERMANENT_ALLOC_ERR_RE.search(
            "ColabRequestError: POST https://colab.research.google.com/tun/m/assign?nbh=9e66c08c_5bdd_4e29_ad50_403cfe4402db&accelerator=G4: Service Unavailable"
        ))
        self.assertIsNone(diagnostics.PERMANENT_ALLOC_ERR_RE.search("assign?nbh=dead_401a_411b: 503 Service Unavailable"))
        self.assertIsNotNone(diagnostics.PERMANENT_ALLOC_ERR_RE.search("HTTP 403 Forbidden"))
        self.assertIsNotNone(diagnostics.PERMANENT_ALLOC_ERR_RE.search("status 401: Unauthorized"))
        self.assertIsNotNone(diagnostics.PERMANENT_ALLOC_ERR_RE.search("POST /tun/m/assign: 411 Length Required"))
        self.assertIsNotNone(diagnostics.PERMANENT_ALLOC_ERR_RE.search("Backend rejected accelerator 'G4'"))
        self.assertIsNone(diagnostics.RATE_LIMIT_ALLOC_ERR_RE.search("assign?nbh=a412f_429b: 503 Service Unavailable"))
        self.assertIsNotNone(diagnostics.RATE_LIMIT_ALLOC_ERR_RE.search("Allocation refused (precondition failed)"))
        self.assertIsNotNone(diagnostics.RATE_LIMIT_ALLOC_ERR_RE.search("HTTP 429 Too Many Requests"))
        self.assertIsNone(diagnostics.UNCERTAIN_ALLOC_ERR_RE.search("assign?nbh=a502f_504b: 503 Service Unavailable"))
        self.assertIsNotNone(diagnostics.UNCERTAIN_ALLOC_ERR_RE.search("requests.exceptions.ReadTimeout: Read timed out."))
        self.assertIsNotNone(diagnostics.UNCERTAIN_ALLOC_ERR_RE.search("HTTP 504 Gateway Timeout"))
        self.assertIsNotNone(diagnostics.PRECONDITION_ALLOC_ERR_RE.search("HTTP 412 Precondition Failed"))

        # Server-hold-aware allocation pacing: >=25s server hold -> 3..6s rest; fast 503 -> 40..52s floor; 429/412 escalates 180..240s -> 300..420s
        d_hold = allocator.alloc_retry_delay(3, 30.2, rate_limited=False, wait_gpu=True, delay_scale=1.0)
        self.assertTrue(3.0 <= d_hold <= 6.0, f"unexpected server-hold delay {d_hold}")
        d_fast = allocator.alloc_retry_delay(3, 1.0, rate_limited=False, wait_gpu=True, delay_scale=1.0)
        self.assertTrue(40.0 <= d_fast <= 52.0, f"unexpected fast-503 delay {d_fast}")
        d_rl1 = allocator.alloc_retry_delay(3, 2.0, rate_limited=True, wait_gpu=True, delay_scale=1.0, consecutive_rate_limits=1)
        self.assertTrue(180.0 <= d_rl1 <= 240.0, f"unexpected 1st rate-limit cooldown {d_rl1}")
        d_rl2 = lifecycle.alloc_retry_delay(4, 2.0, rate_limited=True, wait_gpu=True, delay_scale=1.0, consecutive_rate_limits=2)
        self.assertTrue(300.0 <= d_rl2 <= 420.0, f"unexpected escalated rate-limit cooldown {d_rl2}")

        # Session parser distinguishes named sessions from unmanaged [?] orphan assignments (#263)
        from basalt_colab import colab as colab_mod
        named_s, orphan_s = colab_mod.parse_colab_sessions(
            "[colab] Pruned 1 stale local session(s).\n"
            "[basalt-ds41] gpu-g4-s-euw4a0-abc | Hardware: G4 | Shape: Standard | Variant: GPU\n"
            "[?] gpu-g4-s-use5b0-orphan1 | Hardware: G4 | Shape: Standard | Variant: GPU\n"
        )
        self.assertEqual(named_s, {"basalt-ds41"})
        self.assertEqual(orphan_s, {"gpu-g4-s-use5b0-orphan1"})
        self.assertEqual(colab_mod.parse_colab_sessions("[colab] No active sessions found on server.\n"), (set(), set()))

        # Generic OpenAI client metadata excludes retired GUI chat client references
        self.assertIsNone(clients.resolve_client("cherry"))
        ep = clients.ClientEndpoint.from_config(config.Config(), "sk-ds41-test", port=18080, paths=self.p)
        oa = clients.client_bundle(ep, "openai")
        self.assertEqual(oa["label"], "OpenAI / Anthropic API")
        self.assertNotIn("cherry", oa["subtitle"].lower())

    def test_mistral5_flash_mainline_model_support(self) -> None:
        from unittest import mock

        from basalt_colab import cli, clients, console, lifecycle, proxy

        m = manifest.load_manifest(self.p.vm_dir)
        m5 = m.model("mistral5")
        self.assertIsNotNone(m5)
        assert m5 is not None
        self.assertEqual(m.basalt_models, "deepseek41,mistral5")
        self.assertEqual(m5.default_kv_resident, "host")
        self.assertIn("NemoChonk-Flash-422B-A24B-Preview-abliterated", m5.abliteration_url)
        self.assertRegex(m5.abliteration_sha256, r"^[0-9a-f]{64}$")
        self.assertIn("Mistral-5-Flash-Preview-MXFP4.basalt", m5.pack_url)

        # Default config is deepseek41 / stq-1.75
        base = config.Config()
        self.assertEqual(base.basalt.model, "deepseek41")
        self.assertEqual(base.basalt.quant, "stq-1.75")
        self.assertEqual(base.basalt.effective_kv_resident, "0")
        self.assertEqual(base.basalt.effective_model_alias, "DeepSeek-V4.1-Flash-1214-STQ-1.75")

        # BootOverrides --model mistral5 resolves mxfp4, spec=4, Host RAM KV, vision=dynamic, uncensor=1
        self.assertEqual(config.model_value("mistral5-flash"), "mistral5")
        ov = config.BootOverrides(model="m5f")
        m5_cfg = ov.apply_to(base, manifest=m)
        self.assertEqual(m5_cfg.basalt.model, "mistral5")
        self.assertEqual(m5_cfg.basalt.quant, "mxfp4")
        self.assertEqual(m5_cfg.basalt.effective_spec, 4)
        self.assertEqual(m5_cfg.basalt.effective_kv_resident, "host")
        self.assertEqual(m5_cfg.basalt.vision, "dynamic")
        self.assertEqual(m5_cfg.basalt.effective_model_alias, "Mistral-5-Flash-Preview-MXFP4")
        self.assertEqual(m5_cfg.describe_uncensor(), "uncensored")
        self.assertIn("mistral5 ·", m5_cfg.describe_engine())
        self.assertIn("Host RAM KV", m5_cfg.describe_engine())
        self.assertNotIn("experimental", m5_cfg.describe_engine().lower())

        bv = m5_cfg.boot_vars(manifest=m)
        self.assertEqual(bv["MODEL_FAMILY"], "mistral5")
        self.assertEqual(bv["MODEL_QUANT"], "mxfp4")
        self.assertEqual(bv["MODEL_ALIAS"], "Mistral-5-Flash-Preview-MXFP4")
        self.assertEqual(bv["SPEC_MAX"], "4")
        self.assertEqual(bv["KV_RESIDENT"], "host")
        self.assertEqual(bv["VISION_MODE"], "dynamic")
        self.assertEqual(bv["UNCENSOR"], "1")
        self.assertEqual(bv["UNCENSOR_SCALE"], "1")
        self.assertEqual(bv["DRAFT_EXPERTS"], "0")
        self.assertEqual(bv["ENGRAM_CACHE_MIB"], "0")
        self.assertEqual(bv["MODEL_URL"], m5.pack_url)

        # Opt-out of Host RAM KV and abliteration via BootOverrides
        m5_vram_orig = config.BootOverrides(model="mistral5", kv_resident="0", uncensor_scale=0.0).apply_to(base, manifest=m)
        self.assertEqual(m5_vram_orig.basalt.effective_kv_resident, "0")
        self.assertIn("VRAM KV", m5_vram_orig.describe_engine())
        self.assertEqual(m5_vram_orig.describe_uncensor(), "original")
        bv_vo = m5_vram_orig.boot_vars(manifest=m)
        self.assertEqual((bv_vo["KV_RESIDENT"], bv_vo["UNCENSOR"], bv_vo["UNCENSOR_SCALE"]), ("0", "0", "0"))
        self.assertNotEqual(m5_cfg.cold_signature(), m5_vram_orig.cold_signature())

        # Cross-model quant and kv_resident mismatches fail validation cleanly
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(model="mistral5", quant="ud-iq1_m").apply_to(base, manifest=m)
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(quant="mxfp4").apply_to(base, manifest=m)
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(kv_resident="host").apply_to(base, manifest=m)

        # Round-trip TOML + set_config_value model & kv_resident switching
        sw, key, val = config.set_config_value(base, "model", "mistral5")
        self.assertEqual((key, val, sw.basalt.quant, sw.basalt.spec), ("basalt.model", "mistral5", "mxfp4", 4))
        sw_host, _, _ = config.set_config_value(sw, "kv_resident", "ram")
        self.assertEqual(sw_host.basalt.kv_resident, "host")
        reparsed = config.parse_toml(config.dump_toml(sw_host))
        self.assertEqual((reparsed.basalt.model, reparsed.basalt.quant, reparsed.basalt.kv_resident), ("mistral5", "mxfp4", "host"))
        back, _, _ = config.set_config_value(sw_host, "model", "deepseek41")
        self.assertEqual((back.basalt.model, back.basalt.quant, back.basalt.spec, back.basalt.kv_resident), ("deepseek41", "stq-1.75", 6, "auto"))

        # Env overrides BASALT_COLAB_MODEL & BASALT_COLAB_KV_RESIDENT
        with mock.patch.dict(os.environ, {"BASALT_COLAB_MODEL": "mistral5", "BASALT_COLAB_KV_RESIDENT": "vram"}, clear=False):
            env_cfg = config.apply_env_overrides(base)
        self.assertEqual((env_cfg.basalt.model, env_cfg.basalt.quant, env_cfg.basalt.kv_resident), ("mistral5", "mxfp4", "0"))

        # Per-model KV format validation: mistral5 allows fp8/int8 (rejects fp16); deepseek41 allows fp8/fp16 (rejects int8)
        m5_int8, _, _ = config.set_config_value(sw, "kv", "int8")
        self.assertEqual(m5_int8.basalt.kv, "int8")
        with self.assertRaises(config.ConfigError):
            config.set_config_value(sw, "kv", "fp16")
        back_from_int8, _, _ = config.set_config_value(m5_int8, "model", "deepseek41")
        self.assertEqual(back_from_int8.basalt.kv, "fp8")
        with self.assertRaises(config.ConfigError):
            config.set_config_value(base, "kv", "int8")

        # Proxy effort normalization aligns with Mistral 5 Flash official tiers (low/high/max; no medium/none)
        raw_med = json.dumps({"model": "gpt-4o", "reasoning_effort": "medium", "messages": []}).encode()
        rewritten_med = json.loads(proxy.rewrite_request(raw_med, m5_cfg, "/v1/chat/completions"))
        self.assertEqual(rewritten_med["model"], "Mistral-5-Flash-Preview-MXFP4")
        self.assertEqual(rewritten_med["reasoning_effort"], "high")
        for num, expected in (("minimal", "low"), ("30", "low"), ("50", "low"), ("75", "high"), ("95", "max"), ("xhigh", "max"), ("ultra", "max")):
            raw_req = json.dumps({"model": "gpt-4o", "reasoning_effort": num, "messages": []}).encode()
            rewritten = json.loads(proxy.rewrite_request(raw_req, m5_cfg, "/v1/chat/completions"))
            self.assertEqual(rewritten["reasoning_effort"], expected)
        m5_none_cfg = m5_cfg.clone()
        m5_none_cfg.basalt.effort = "none"
        rewritten_m5_none = json.loads(proxy.rewrite_request(json.dumps({"model": "gpt-4o", "messages": []}).encode(), m5_none_cfg))
        self.assertEqual(rewritten_m5_none["reasoning_effort"], "low")

        # Client config names, effort tiers & notes reflect Mistral 5 Flash (no hardcoded DeepSeek-V4.1)
        ep = clients.ClientEndpoint.from_config(m5_none_cfg, "sk-basalt-test", port=18080, paths=self.p)
        oc = clients.opencode_config_dict(ep)
        self.assertIn("Mistral-5-Flash", oc["provider"]["basalt"]["name"])
        self.assertEqual(oc["provider"]["basalt"]["models"][ep.model]["options"]["reasoningEffort"], "low")
        dsh_m5 = clients.dsh_patch_yaml(ep)
        self.assertIn("reasoning: low", dsh_m5)
        self.assertNotIn("off: none", dsh_m5)
        self.assertIn("Mistral-5-Flash", clients.codex_config_toml(ep))
        oa = clients.client_bundle(ep, "openai")
        self.assertIn("Mistral-5-Flash-Preview-MXFP4", oa["notes"])
        self.assertNotIn("DeepSeek", oa["notes"])

        # Manager.activity() handles Mistral 5 Flash flash_stage and skips Engram step cleanly
        mgr = lifecycle.Manager(self.p, m5_cfg, m, usage.UsageLedger(self.p.usage_file), colab.Logger(self.p, echo=False))
        mgr.steps = [("allocated", 1.0, "G4"), ("uploaded", 2.0, "up")]
        self.assertEqual(mgr.activity(), "staging Mistral 5 Flash and preparing Basalt")
        mgr.steps.append(("flash_stage", 3.0, "staged"))
        mgr.steps.append(("build", 4.0, "built"))
        self.assertEqual(mgr.activity(), "loading the model onto GPU + RAM")
        mgr.steps.append(("loaded", 5.0, "loaded"))
        mgr.steps.append(("pinned", 6.0, "pinned"))
        self.assertEqual(mgr.activity(), "warming up")

        # CLI parser accepts --model and --kv-resident on up/restart; Console HTML exposes model switcher
        ns = cli.build_parser().parse_args(["up", "-d", "--model", "mistral5", "--kv-resident", "0"])
        self.assertEqual((ns.model, ns.kv_resident), ("mistral5", "0"))
        meta = config.config_meta()
        self.assertIn("mistral5", meta["models"])
        self.assertEqual(meta["model_quants"]["mistral5"], list(config.MISTRAL5_QUANTS))
        self.assertEqual(meta["model_kvs"]["mistral5"], ["fp8", "int8"])
        self.assertEqual(meta["kv_residents"], list(config.VALID_KV_RESIDENTS))
        html = console.render_console_html()
        self.assertIn(b'id="qModel"', html)
        self.assertIn(b"onQuickModelChange", html)
        self.assertIn(b"sk-basalt-", html)
        self.assertNotIn(b"sk-ds41-", html)

        # /v1/models reasoning metadata reflects model-specific official effort tiers
        import types
        fake_h = object.__new__(proxy.Handler)
        fake_h.server = types.SimpleNamespace(mgr=types.SimpleNamespace(cfg=m5_none_cfg))
        m5_models = fake_h.models_payload()["data"][0]
        self.assertEqual(m5_models["reasoning"]["supported_efforts"], ["max", "high", "low"])
        self.assertEqual((m5_models["reasoning"]["default_effort"], m5_models["reasoning"]["default_enabled"]), ("low", True))
        ds_none_cfg = config.Config()
        ds_none_cfg.basalt.effort = "none"
        fake_h.server = types.SimpleNamespace(mgr=types.SimpleNamespace(cfg=ds_none_cfg))
        ds_models = fake_h.models_payload()["data"][0]
        self.assertEqual(ds_models["reasoning"]["supported_efforts"], ["max", "high", "low", "none"])
        self.assertEqual((ds_models["reasoning"]["default_effort"], ds_models["reasoning"]["default_enabled"]), ("none", False))

        # Newly generated API keys use model-agnostic sk-basalt- prefix
        from basalt_colab import tui
        fresh_p = paths.Paths(self.tmp / "fresh_cfg", self.tmp / "fresh_state", self.p.vm_dir)
        fresh_p.ensure_dirs()
        fresh_p.ssh_key.write_text("dummy", encoding="utf-8")
        with mock.patch.object(tui, "find_tool", return_value=str(fresh_p.ssh_key)), \
             mock.patch.object(tui, "colab_present", return_value=True), \
             mock.patch.object(tui, "colab_usage", return_value=(100.0, "")):
            tui.ensure_setup(fresh_p, config.Config(), m)
        self.assertTrue(fresh_p.key_file.read_text(encoding="utf-8").strip().startswith("sk-basalt-"))

    def test_manifest_and_ci_build_contracts(self) -> None:
        raw = json.loads((self.p.vm_dir / "manifest.json").read_text(encoding="utf-8"))
        sha_re = re.compile(r"^[0-9a-f]{64}$")

        # Every pinned SHA-256 in manifest.json must be strictly 64-char lowercase hex
        prebuilt_sha = str(raw.get("prebuilt_sha256") or "")
        if prebuilt_sha:
            self.assertRegex(prebuilt_sha, sha_re, f"manifest.prebuilt_sha256 invalid SHA-256: {prebuilt_sha!r}")
        for mname, info in (raw.get("models") or {}).items():
            if info.get("abliteration_url"):
                self.assertRegex(str(info.get("abliteration_sha256") or ""), sha_re, f"models.{mname}.abliteration_sha256")
            for q, pinfo in (info.get("packs") or {}).items():
                if pinfo.get("abliteration_url"):
                    self.assertRegex(
                        str(pinfo.get("abliteration_sha256") or ""),
                        sha_re,
                        f"models.{mname}.packs.{q}.abliteration_sha256",
                    )

        # All required VM assets must be present on disk
        self.assertEqual(colab.missing_vm_files(self.p.vm_dir), [])

        # build.sh and build-basalt-prebuilt.yml must stay in sync on CMake semicolon list & active patch symbols
        build_sh = (self.p.vm_dir / "build.sh").read_text(encoding="utf-8")
        self.assertIn('CMAKE_MODELS="${BASALT_MODELS//,/;}"', build_sh)
        required_syms = (
            "BASALT_ENGRAM_MMAP",
            "BASALT_ENGRAM_CACHE_MIB",
            "BASALT_ENGRAM_INFLIGHT",
            "BASALT_PUNCH_FILE",
            "BASALT_LOADER_STREAM_ORDER",
            "host-mapped-elastic",
        )
        for sym in required_syms:
            self.assertIn(sym, build_sh)

        patch_txt = (self.p.vm_dir / "patch_basalt.py").read_text(encoding="utf-8")
        for dead in ("BASALT_ENGRAM_LAZY_OPEN", "BASALT_ENGRAM_LAYOUT", "ram_windows", "skip_ranges"):
            self.assertNotIn(dead, patch_txt)

        wf_path = self.p.vm_dir.parent.parent / ".github" / "workflows" / "build-basalt-prebuilt.yml"
        if wf_path.is_file():
            wf_txt = wf_path.read_text(encoding="utf-8")
            self.assertIn('";".join(', wf_txt)
            self.assertIn("abliterate.c.sha256", wf_txt)
            self.assertNotIn("BASALT_ENGRAM_LAZY_OPEN", wf_txt)
            self.assertNotIn("BASALT_ENGRAM_TAIL_FILE", wf_txt)
            self.assertNotIn("BASALT_WAVE_FETCH_CMD", wf_txt)
            for sym in required_syms:
                self.assertIn(sym, wf_txt)

    def test_reconcile_model_switch_and_stale_pack_url(self) -> None:
        m = manifest.load_manifest(self.p.vm_dir)
        # 1. Switching away from custom clears stale pack_url across set_config_value / env / BootOverrides
        base = config.Config()
        base.basalt.quant = "custom"
        base.basalt.pack_url = "https://example.test/ds41.basalt"
        c1, _, _ = config.set_config_value(base, "quant", "stq-1.75")
        self.assertEqual((c1.basalt.quant, c1.basalt.pack_url), ("stq-1.75", ""))

        # 2. Switching model while quant == "custom" WITHOUT a new pack_url resets quant & clears cross-model pack_url
        c2, _, _ = config.set_config_value(base, "model", "mistral5")
        self.assertEqual((c2.basalt.model, c2.basalt.quant, c2.basalt.pack_url), ("mistral5", "mxfp4", ""))

        # 3. BootOverrides switching model without explicit pack_url also clears old model's custom pack_url
        c3 = config.BootOverrides(model="mistral5").apply_to(base, manifest=m)
        self.assertEqual((c3.basalt.model, c3.basalt.quant, c3.basalt.pack_url), ("mistral5", "mxfp4", ""))

        # 4. BootOverrides switching model WITH an explicit pack_url keeps custom + new URL
        c4 = config.BootOverrides(model="mistral5", pack_url="https://example.test/m5f.basalt").apply_to(
            base, manifest=m
        )
        self.assertEqual(
            (c4.basalt.model, c4.basalt.quant, c4.basalt.pack_url),
            ("mistral5", "custom", "https://example.test/m5f.basalt"),
        )

        # 5. Env override switching model clears stale custom pack_url unless BASALT_COLAB_PACK_URL is also set
        old_env = {k: os.environ.get(k) for k in ("BASALT_COLAB_MODEL", "BASALT_COLAB_QUANT", "BASALT_COLAB_PACK_URL")}
        try:
            os.environ["BASALT_COLAB_MODEL"] = "mistral5"
            os.environ.pop("BASALT_COLAB_QUANT", None)
            os.environ.pop("BASALT_COLAB_PACK_URL", None)
            c5 = config.apply_env_overrides(base)
            self.assertEqual((c5.basalt.model, c5.basalt.quant, c5.basalt.pack_url), ("mistral5", "mxfp4", ""))

            os.environ["BASALT_COLAB_PACK_URL"] = "https://example.test/m5f-env.basalt"
            c6 = config.apply_env_overrides(base)
            self.assertEqual(
                (c6.basalt.model, c6.basalt.quant, c6.basalt.pack_url),
                ("mistral5", "custom", "https://example.test/m5f-env.basalt"),
            )
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_atomic_writes_and_extended_redaction(self) -> None:
        target = self.tmp / "nested" / "secret.txt"
        paths.atomic_write_text(target, "v1\n", mode=0o600)
        self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")
        if not paths.IS_WIN:
            self.assertEqual(target.stat().st_mode & 0o777, 0o600)
        paths.atomic_write_bytes(target, b"v2\n", mode=0o600)
        self.assertEqual(target.read_bytes(), b"v2\n")

        # Failed replace must unlink temp file and leave existing target untouched
        with unittest.mock.patch("basalt_colab.paths.os.replace", side_effect=OSError("boom")):
            with self.assertRaises(OSError):
                paths.atomic_write_text(target, "corrupt\n")
        self.assertEqual(target.read_bytes(), b"v2\n")
        leftover_tmps = [f for f in target.parent.iterdir() if f.name.endswith(".tmp")]
        self.assertEqual(leftover_tmps, [])

        # Extended redaction: api key, Bearer (case-insensitive), URL credentials, sensitive query params
        raw = (
            "key=bs_secret_123 bearer tok_abc "
            "https://alice:hunter2@proxy.example.com:8443/p?token=xyz&access_token=aaa&pbk=111&sid=222&spx=333&days=14"
        )
        red = colab.redact(raw, "bs_secret_123")
        for secret in ("bs_secret_123", "tok_abc", "alice", "hunter2", "xyz", "aaa", "111", "222", "333"):
            self.assertNotIn(secret, red)
        self.assertIn("https://***:***@proxy.example.com:8443/p", red)
        self.assertIn("days=14", red)


if __name__ == "__main__":
    unittest.main()
