"""Unit tests for basalt_colab config, paths, manifest, usage ledger, colab helpers, and VM payload."""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
import unittest.mock
import zipfile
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
        self.assertEqual(m.basalt_tag, "v0.12.0")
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
        u_m5, s_m5 = m.abliteration_for("mxfp4", model="mistral5-flash")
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

        # Non-default configured effort ("low", "50", "max") injects into OpenAI chat & responses
        cfg.basalt.effort = "low"
        chat = json.loads(proxy.rewrite_request(json.dumps({"model": "claude-haiku-4-5", "messages": []}).encode(), cfg))
        self.assertEqual((chat["model"], chat["reasoning_effort"]), (config.DEFAULT_MODEL_ALIAS, "low"))
        resp = json.loads(proxy.rewrite_request(json.dumps({"model": "gpt-5", "input": "hi"}).encode(), cfg, "/v1/responses"))
        self.assertEqual((resp["model"], resp["reasoning"]), (config.DEFAULT_MODEL_ALIAS, {"effort": "low"}))
        self.assertNotIn("reasoning_effort", resp)
        anth = json.loads(proxy.rewrite_request(json.dumps({"model": "claude-sonnet-4-5", "messages": []}).encode(), cfg, "/v1/messages"))
        self.assertEqual(anth["model"], config.DEFAULT_MODEL_ALIAS)
        self.assertNotIn("reasoning_effort", anth)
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

    def test_serve_sh_v2_schema_jobs_and_abliterate(self) -> None:
        serve_sh = (self.p.vm_dir / "serve.sh").read_text(encoding="utf-8")
        self.assertIn('python3 "$V/_basalt_pack.py" render-serve-config "$R/basalt_config.json"', serve_sh)
        pack_cli = str(self.p.vm_dir / "_basalt_pack.py")
        cfg_path = self.tmp / "basalt_config.json"
        env = dict(
            os.environ,
            PORT="18081", CTX="1048576", MAX_RUNNING="0", KV_TYPE="fp8", VISION_MODE="dynamic",
            SPEC_MAX="6", DRAFT_EXPERTS="32", VRAM_RESERVE="450", RAM_BUDGET="55", ANSWER_ROOM="0",
            ROUTING_MODE="exact", POOL_WORKERS="0", ENGRAM_CACHE_MIB="1024",
            MODEL_ALIAS=config.DEFAULT_MODEL_ALIAS, CONV_CACHE_MIB="32768", CONV_CACHE_DIR="/content/conv_cache",
            MODEL_PATH="/mnt/ram/model.basalt", ENGRAM_PATH="/mnt/ram/engram.bin",
            BASALT_SAMPLING_JSON='{"temperature":0.7,"top-p":0.95}',
        )
        r = subprocess.run([sys.executable, pack_cli, "render-serve-config", str(cfg_path)], env=env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        doc = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(doc["version"], 2)
        m0 = doc["models"][0]
        self.assertNotIn("slot-full-context", m0)
        self.assertNotIn("parallel", m0)
        self.assertNotIn("max-running", m0)
        self.assertEqual((m0["max-context"], m0["kv"], m0["vision"], m0["temperature"], m0["top-p"]),
                         (1048576, "fp8", "dynamic", 0.7, 0.95))
        self.assertEqual((m0["answer-room"], m0["idle-unload"]), (0, 0))
        self.assertEqual(doc["engine"]["conversation-cache-disk-mib"], 32768)
        self.assertEqual(doc["engine"]["vram-reserve-mib"], 450)
        self.assertNotIn("route-prior", doc["engine"])
        self.assertNotIn("route-tail-skip", doc["engine"])
        self.assertNotIn("pool-workers", doc["engine"])

        # Opt-in balanced routing sets route-prior=0.1, route-tail-skip=5, and explicit pool-workers
        env_bal = dict(env, ROUTING_MODE="balanced", POOL_WORKERS="12")
        self.assertEqual(subprocess.run([sys.executable, pack_cli, "render-serve-config", str(cfg_path)], env=env_bal).returncode, 0)
        doc_bal = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual((doc_bal["engine"]["route-prior"], doc_bal["engine"]["route-tail-skip"]), (0.1, 5))
        self.assertEqual(doc_bal["engine"]["pool-workers"], 12)
        self.assertNotIn("max-running", doc_bal["models"][0])

        # Solo lossless sets max-running=1, vram-reserve=400, and zero lossy routing flags
        env_solo = dict(env, ROUTING_MODE="exact", MAX_RUNNING="1", VRAM_RESERVE="400")
        self.assertEqual(subprocess.run([sys.executable, pack_cli, "render-serve-config", str(cfg_path)], env=env_solo).returncode, 0)
        doc_s = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertNotIn("parallel", doc_s["models"][0])
        self.assertNotIn("kv-resident", doc_s["models"][0])
        self.assertEqual((doc_s["models"][0]["max-running"], doc_s["engine"]["vram-reserve-mib"]), (1, 400))
        self.assertNotIn("route-prior", doc_s["engine"])
        self.assertNotIn("route-tail-skip", doc_s["engine"])

        # Mistral 5 Flash defaults KV_RESIDENT=auto -> kv-resident="host" (Host RAM KV) and omits draft-experts
        env_m5_auto = dict(env, MODEL_FAMILY="mistral5-flash", MODEL_ALIAS="Mistral-5-Flash-Preview-MXFP4", SPEC_MAX="4", KV_RESIDENT="auto")
        self.assertEqual(subprocess.run([sys.executable, pack_cli, "render-serve-config", str(cfg_path)], env=env_m5_auto).returncode, 0)
        doc_m5 = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(doc_m5["models"][0]["kv-resident"], "host")
        self.assertNotIn("draft-experts", doc_m5["models"][0])

        # Mistral 5 Flash KV_RESIDENT=0 omits kv-resident (VRAM KV)
        env_m5_vram = dict(env_m5_auto, KV_RESIDENT="0")
        self.assertEqual(subprocess.run([sys.executable, pack_cli, "render-serve-config", str(cfg_path)], env=env_m5_vram).returncode, 0)
        doc_m5_v = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertNotIn("kv-resident", doc_m5_v["models"][0])

        # Synthetic BASALTMF v2 pack + punch_sections + abliterate_basalt
        sys.path.insert(0, str(self.p.vm_dir))
        try:
            bj = importlib.import_module("basalt_jobs")
            ab = importlib.import_module("abliterate_basalt")
            hdr = bytearray(65536)
            sections = [
                ("meta", 65536, 4096),
                ("gguf", 131072, 1048576),
                ("dspark/gguf", 1179648, 262144),
                ("vision/mmproj", 1441792, 65536),
                ("experts", 2097152, 4194304),
                ("engram", 8388608, 16777216),
            ]
            file_bytes = 8388608 + 16777216
            struct.pack_into("<8sIIQ", hdr, 0, b"BASALTMF", 2, len(sections), file_bytes)
            for i, (name, soff, sbytes) in enumerate(sections):
                struct.pack_into("<64sQQ", hdr, 64 + i * 128, name.encode(), soff, sbytes)
            fb, parsed = bj.parse_header(bytes(hdr))
            bb_jobs, eng_jobs, tail_jobs = bj.build_jobs("https://example.test/m.basalt", fb, parsed, "/mnt/ram/model.basalt", "/mnt/ram/engram.bin")
            self.assertEqual((len(eng_jobs), len(tail_jobs)), (1, 0))
            self.assertEqual(sum(j["size"] for j in bb_jobs), 65536 + 4096 + 1048576 + 262144 + 65536 + 4194304)

            # Single-file BASALTMF v3 (e.g. DeepSeek-V4.1-Flash-1214-UD-IQ1_M.basalt) parses cleanly; multi-part v3 fails fast
            hdr_v3 = bytearray(hdr)
            struct.pack_into("<8sIIQBB", hdr_v3, 0, b"BASALTMF", 3, len(sections), file_bytes, 0, 0)
            fb_v3, parsed_v3 = bj.parse_header(bytes(hdr_v3))
            self.assertEqual((fb_v3, len(parsed_v3)), (file_bytes, len(sections)))
            fb_ab_v3, secs_ab_v3 = ab.parse_basalt_header(bytes(hdr_v3))
            self.assertEqual((fb_ab_v3, set(secs_ab_v3)), (file_bytes, {s[0] for s in sections}))

            hdr_v3_multi = bytearray(hdr_v3)
            struct.pack_into("<8sIIQBB", hdr_v3_multi, 0, b"BASALTMF", 3, len(sections), file_bytes, 0, 1)
            with self.assertRaises(ValueError):
                bj.parse_header(bytes(hdr_v3_multi))
            with self.assertRaises(ValueError):
                ab.parse_basalt_header(bytes(hdr_v3_multi))

            # Split Engram build_jobs produces contiguous head + tail summing to total engram
            _, head_j, split_tail_j = bj.build_jobs(
                "https://example.test/m.basalt", fb, parsed,
                "/mnt/ram/model.basalt", "/mnt/ram/engram.bin",
                engram_tail_dest="/content/engram_tail.bin", engram_head_bytes=12582912,
            )
            self.assertEqual((len(head_j), len(split_tail_j)), (1, 1))
            self.assertEqual(head_j[0]["src_off"], 8388608)
            self.assertEqual(head_j[0]["size"], 12582912)
            self.assertEqual(split_tail_j[0]["src_off"], 8388608 + 12582912)
            self.assertEqual(head_j[0]["size"] + split_tail_j[0]["size"], 16777216)

            if sys.platform.startswith("linux"):
                pf = self.tmp / "punch.basalt"
                with pf.open("wb") as f:
                    f.write(hdr)
                    f.seek(1179648)
                    f.write(b"\xAA" * 262144)
                self.assertEqual(bj.punch_sections(str(pf), {"dspark/gguf"}), 262144)
                ok_p, before_b, after_b, rc_p, _ = bj.test_punch_support(str(self.tmp))
                self.assertTrue(ok_p, f"punch probe failed: before={before_b} after={after_b} rc={rc_p}")

            # Storage planner across real Colab G4 specs (95.6 GiB VRAM, 176.9 GiB RAM, 236 GiB disk)
            GIB = 1024 ** 3
            p_iq1 = bj.plan_storage(int(139.1 * GIB), int(103.0 * GIB), ram_total_gib=176.9, disk_free_gib=236.0, vram_gib=95.6)
            self.assertEqual((p_iq1["stage_mode"], p_iq1["model_path"], p_iq1["engram_path"], p_iq1["engram_tail_path"]),
                             ("ram+ram", "/mnt/ram/model.basalt", "/mnt/ram/engram.bin", ""))
            self.assertEqual(p_iq1["engram_tail_bytes"], 0)

            p_iq2 = bj.plan_storage(int(162.85 * GIB), int(103.0 * GIB), ram_total_gib=176.9, disk_free_gib=236.0, vram_gib=95.6)
            self.assertEqual((p_iq2["stage_mode"], p_iq2["model_path"], p_iq2["engram_path"], p_iq2["engram_tail_path"], p_iq2["parallel_tail"]),
                             ("ram+hybrid", "/mnt/ram/model.basalt", "/mnt/ram/engram.bin", "/content/engram_tail.bin", True))
            self.assertEqual(p_iq2["engram_head_bytes"] % 4096, 0)
            self.assertGreaterEqual(p_iq2["engram_head_bytes"], int(75 * GIB))
            self.assertLessEqual(p_iq2["engram_tail_bytes"], int(28 * GIB))
            self.assertEqual(p_iq2["engram_head_bytes"] + p_iq2["engram_tail_bytes"], int(103.0 * GIB))

            # Larger custom pack (> tmpfs, <= VRAM+RAM zero-SSD-expert cap) stays on ssd+hybrid
            p_ssd = bj.plan_storage(
                int(205.0 * GIB), int(103.0 * GIB), ram_total_gib=176.9, disk_free_gib=236.0, vram_gib=95.6,
            )
            self.assertEqual(
                (p_ssd["stage_mode"], p_ssd["model_path"], p_ssd["engram_path"], p_ssd["engram_tail_path"], p_ssd["parallel_tail"]),
                ("ssd+hybrid", "/content/model.basalt", "/mnt/ram/engram.bin", "/content/engram_tail.bin", False),
            )

            # Zero-Engram pack build_jobs returns empty engram lists cleanly
            noeng_secs = [s for s in parsed if s["name"] != "engram"]
            bb_ne, eng_ne, tail_ne = bj.build_jobs(
                "https://example.test/m.basalt", fb, noeng_secs, "/mnt/ram/model.basalt", "",
            )
            self.assertEqual((len(eng_ne), len(tail_ne)), (0, 0))
            self.assertEqual(sum(j["size"] for j in bb_ne), 65536 + 4096 + 1048576 + 262144 + 65536 + 4194304)

            with self.assertRaises(RuntimeError):
                bj.plan_storage(int(294.2 * GIB), int(104.4 * GIB), ram_total_gib=176.9, disk_free_gib=236.0, vram_gib=95.6)

            dim = 4
            def npy(shape, fortran, vals):
                h = (f"{{'descr': '<f4', 'fortran_order': {fortran}, 'shape': {shape!r}, }}").encode()
                h = h + b" " * ((64 - (10 + len(h) + 1) % 64) % 64) + b"\n"
                return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(h)) + h + struct.pack(f"<{len(vals)}f", *vals)

            npz = self.tmp / "edit.npz"
            with zipfile.ZipFile(npz, "w") as zf:
                zf.writestr("Q.npy", npy((dim, 2), True, [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
                zf.writestr("scales.npy", npy((2, 2), False, [0.5, 0.0, 0.0, 0.75]))
            _, secs = ab.parse_basalt_header(bytes(hdr))
            meta = {"tensors": {
                "blk.0.attn_output_b.weight": {"section": "gguf", "offset": 0, "bytes": 210 * dim, "shape": [256, dim], "type_id": 14},
                "blk.1.ffn_down_shexp.weight": {"section": "gguf", "offset": 4096, "bytes": 176 * dim, "shape": [256, dim], "type_id": 13},
            }}
            _, _, _, plan = ab.build_plan_from_meta("/mnt/ram/model.basalt", secs, meta, str(npz), scale_mult=1.2)
            self.assertEqual([(p[1], p[5], round(p[7], 6)) for p in plan],
                             [("blk.0.attn_output_b.weight", 131072, 0.6),
                              ("blk.1.ffn_down_shexp.weight", 131072 + 4096, 0.9)])
        finally:
            sys.path.remove(str(self.p.vm_dir))

    def test_profiles_and_pfetch(self) -> None:
        cfg = config.Config()
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib, cfg.basalt.engram_cache_mib),
                         (0, "exact", 450, 4096))
        self.assertIn("262K×auto", cfg.describe_engine())
        self.assertIn("route exact", cfg.describe_engine())
        partial = config.parse_toml("[basalt]\nquant = 'ud-iq1_m'\n")
        self.assertEqual((partial.basalt.quant, partial.basalt.routing_mode, partial.basalt.vram_reserve_mib, partial.basalt.pool_workers),
                         ("ud-iq1_m", "exact", 450, 0))
        cfg.apply_profile("solo")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (1, "exact", 400))
        self.assertIn("262K×1", cfg.describe_engine())
        # Legacy alias solo-fast maps to lossless solo
        cfg.apply_profile("balanced")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (0, "balanced", 450))
        self.assertIn("route balanced (lossy)", cfg.describe_engine())
        cfg.apply_profile("solo-fast")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (1, "exact", 400))
        cfg.apply_profile("exact")
        self.assertEqual((cfg.basalt.max_running, cfg.basalt.routing_mode, cfg.basalt.vram_reserve_mib), (0, "exact", 450))
        with self.assertRaises(config.ConfigError):
            cfg.apply_profile("unknown")

        if not sys.platform.startswith("linux"):
            return

        # Live local HTTP Range server test for pfetch.py (with retry on transient 503 & cross-origin auth stripping)
        import hashlib
        import http.server
        import threading

        payload = bytes((i * 37 + 11) & 0xFF for i in range(3 * 1024 * 1024 + 12345))
        injected_503 = [True]

        class RangeHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                if injected_503[0]:
                    injected_503[0] = False
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                rng = self.headers.get("Range", "")
                m = re.match(r"bytes=(\d+)-(\d+)", rng)
                if not m:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                s, e = int(m.group(1)), int(m.group(2))
                chunk = payload[s:e + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {s}-{e}/{len(payload)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            dest = self.tmp / "fetched.bin"
            jobs_file = self.tmp / "jobs.json"
            log_file = self.tmp / "pfetch.log"
            jobs = [
                {"url": f"http://127.0.0.1:{port}/f", "dest": str(dest), "dest_size": len(payload),
                 "src_off": 0, "dest_off": 0, "size": 1024 * 1024},
                {"url": f"http://127.0.0.1:{port}/f", "dest": str(dest), "dest_size": len(payload),
                 "src_off": 1024 * 1024, "dest_off": 1024 * 1024, "size": len(payload) - 1024 * 1024},
            ]
            jobs_file.write_text(json.dumps(jobs), encoding="utf-8")
            r = subprocess.run(
                [sys.executable, str(self.p.vm_dir / "pfetch.py"), str(jobs_file),
                 "--workers", "4", "--chunk-mb", "1", "--tag", "unit", "--log", str(log_file)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r.returncode, 0, r.stderr + log_file.read_text(encoding="utf-8"))
            self.assertEqual(hashlib.sha256(dest.read_bytes()).hexdigest(), hashlib.sha256(payload).hexdigest())
            self.assertIn("DONE", log_file.read_text(encoding="utf-8"))
        finally:
            srv.shutdown()
            srv.server_close()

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
        self.assertIn('grep -a -q "BASALT_ENGRAM_LAZY_OPEN"', build_sh)
        self.assertIn('grep -a -q "BASALT_ENGRAM_INFLIGHT"', build_sh)
        self.assertNotIn("BASALT_WAVE_FETCH_CMD", build_sh)
        self.assertNotIn("BASALT_ENGRAM_TAIL_FILE", build_sh)
        self.assertIn("abliterate.c.sha256", build_sh)
        self.assertIn('if [ -n "${ENGRAM_TRANSCODE_MODE:-}" ]', build_sh)
        boot_sh = (self.p.vm_dir / "boot.sh").read_text(encoding="utf-8")
        self.assertIn(': > "$R/timeline.txt"', boot_sh)
        self.assertNotIn("ENABLE_WAVE", boot_sh)

    def test_stage0_and_multiwindow_engram_planner(self) -> None:
        sys.path.insert(0, str(self.p.vm_dir))
        try:
            bj = importlib.import_module("basalt_jobs")
            GIB = bj.GIB

            def make_meta(row_bytes: int) -> tuple[dict, int]:
                # Exact DeepSeek-V4.1-Flash 48-head shape: 2 layers x 3 orders (2/3/4-gram) x 8 heads (~16M rows/head)
                per_head = 16_000_476
                offsets = [i * per_head for i in range(48)]
                vocabs = [per_head] * 48
                total_rows = 48 * per_head
                total_bytes = total_rows * row_bytes
                meta = {
                    "engram": {
                        "rows": total_rows,
                        "row_bytes": row_bytes,
                        "bytes": total_bytes,
                        "ple.layers": [1, 14],
                        "ple.ngram_size": 4,
                        "ple.heads_per_ngram": 8,
                        "ple.head_offsets": offsets,
                        "ple.head_vocab_sizes": vocabs,
                    }
                }
                return meta, total_bytes

            # 1) Hybrid custom pack (IQ4_NL 144 B/row, ~103.0 GiB):
            meta_iq2, eng_iq2 = make_meta(144)
            info_iq2 = bj.extract_engram_subtables(meta_iq2, eng_iq2)
            self.assertIsNotNone(info_iq2)
            self.assertEqual(len(info_iq2["subtables"]), 6)

            # With 91.5 GiB available (86.5 GiB budget after 5 GiB reserve):
            # 2 RAM windows cover 100% Layer 1 + 100% Layer 14 3/4-gram; only Layer 14 2-gram (~17.2 GiB) stays on SSD.
            p_xxs_hi = bj.plan_engram_windows(eng_iq2, avail_ram_gib=91.5, engram_info=info_iq2, reserve_gib=5.0)
            self.assertEqual(len(p_xxs_hi["ram_windows"]), 2)
            w0, w1 = p_xxs_hi["ram_windows"]
            self.assertEqual(w0[0], 0)
            self.assertEqual(w1[1], eng_iq2)
            self.assertEqual(p_xxs_hi["cache_skip_rows"], [])  # both 4-grams 100% in RAM
            self.assertEqual(len(p_xxs_hi["ssd_ranges"]), 1)
            s_lo, s_hi = p_xxs_hi["ssd_ranges"][0]
            # +4096 B boundary overlap at BOTH interior window edges!
            self.assertEqual(s_lo, w0[1] - 4096)
            self.assertEqual(s_hi, w1[0] + 4096)
            self.assertLess(p_xxs_hi["ssd_bytes"], int(18.0 * GIB))

            # With 88.0 GiB available (83.0 GiB budget): still 2 RAM windows (partial contiguous extension into L14 3-gram)
            p_xxs_mid = bj.plan_engram_windows(eng_iq2, avail_ram_gib=88.0, engram_info=info_iq2, reserve_gib=5.0)
            self.assertEqual(len(p_xxs_mid["ram_windows"]), 2)
            self.assertLessEqual(p_xxs_mid["ram_bytes"], int(83.0 * GIB))
            self.assertGreaterEqual(p_xxs_mid["ram_bytes"], int(82.5 * GIB))
            self.assertEqual(p_xxs_mid["cache_skip_rows"], [])

            # 2) Tight RAM (54.0 GiB available on larger 176 B/row custom pack):
            # 1 RAM window covers 100% Layer 1 3/4-gram (~42 GiB), keeping ~12 GiB headroom,
            # 2 sparse SSD ranges with +4096 B interior overlap, and Layer 14 4-gram added to cache_skip_rows.
            meta_q5, eng_q5 = make_meta(176)
            info_q5 = bj.extract_engram_subtables(meta_q5, eng_q5)
            self.assertIsNotNone(info_q5)
            p_q5 = bj.plan_engram_windows(eng_q5, avail_ram_gib=54.0, engram_info=info_q5, reserve_gib=5.0)
            self.assertEqual(len(p_q5["ram_windows"]), 1)
            q_lo, q_hi = p_q5["ram_windows"][0]
            l1_3g = next(s for s in info_q5["subtables"] if s["layer"] == 1 and s["ngram"] == 3)
            l1_4g = next(s for s in info_q5["subtables"] if s["layer"] == 1 and s["ngram"] == 4)
            l14_4g = next(s for s in info_q5["subtables"] if s["layer"] == 14 and s["ngram"] == 4)
            self.assertLessEqual(q_lo, l1_3g["byte_lo"])
            self.assertGreaterEqual(q_hi, l1_4g["byte_hi"])
            self.assertLess(p_q5["ram_bytes"], int(43.0 * GIB))  # did not eat dynamic headroom into 2-gram
            self.assertEqual(len(p_q5["ssd_ranges"]), 2)
            self.assertEqual(p_q5["ssd_ranges"][0], (0, q_lo + 4096))
            self.assertEqual(p_q5["ssd_ranges"][1], (q_hi - 4096, eng_q5))
            self.assertEqual(p_q5["cache_skip_rows"], [(l14_4g["row_lo"], l14_4g["row_hi"])])

            # 3) 100%-RAM fit and missing-meta fallback
            p_full = bj.plan_engram_windows(eng_iq2, avail_ram_gib=112.0, engram_info=info_iq2, reserve_gib=5.0)
            self.assertEqual(p_full["ram_windows"], [(0, eng_iq2)])
            self.assertEqual(p_full["ssd_ranges"], [])
            self.assertEqual(p_full["cache_skip_rows"], [])

            p_fallback = bj.plan_engram_windows(eng_iq2, avail_ram_gib=60.0, engram_info=None, reserve_gib=5.0)
            self.assertEqual(len(p_fallback["ram_windows"]), 1)
            self.assertEqual(p_fallback["ram_windows"][0][0], 0)
            self.assertEqual(p_fallback["ssd_ranges"][0][0], p_fallback["ram_windows"][0][1] - 4096)

            # 4) finalize_engram_layout & --finalize-engram CLI: generous RAM (0 delta) vs tight RAM (exact delta)
            plan_doc = {
                "url": "https://example.test/iq2.basalt",
                "eng_offset": 100 * GIB,
                "eng_bytes": eng_iq2,
                "engram_info": info_iq2,
                "initial_ssd_ranges": [list(r) for r in p_xxs_mid["ssd_ranges"]],
            }
            fin_ok = bj.finalize_engram_layout(plan_doc, mem_avail_gib=91.5, ram_dir="/mnt/ram", ssd_file="/content/engram_tail.bin")
            self.assertEqual(fin_ok["ssd_extra_jobs"], [])
            self.assertEqual(len(fin_ok["ram_jobs"]), 2)
            self.assertIn("ssd /content/engram_tail.bin\n", fin_ok["layout_text"])
            self.assertIn("ram /mnt/ram/engram_0.bin 0 ", fin_ok["layout_text"])

            fin_tight = bj.finalize_engram_layout(plan_doc, mem_avail_gib=74.0, ram_dir="/mnt/ram", ssd_file="/content/engram_tail.bin")
            self.assertGreater(len(fin_tight["ssd_extra_jobs"]), 0)
            # Initial SSD ranges + extra delta must cover 100% of final_ssd_ranges!
            covered = bj._merge_ranges([tuple(r) for r in plan_doc["initial_ssd_ranges"]] + fin_tight["ssd_extra_ranges"])
            self.assertEqual(bj.subtract_ranges(fin_tight["plan"]["ssd_ranges"], covered), [])

            plan_path = self.tmp / "engram_plan.json"
            layout_out = self.tmp / "engram_layout.txt"
            ram_jobs_out = self.tmp / "ram_jobs.json"
            extra_jobs_out = self.tmp / "extra_jobs.json"
            plan_path.write_text(json.dumps(plan_doc), encoding="utf-8")
            r_fin = subprocess.run(
                [
                    sys.executable, str(self.p.vm_dir / "basalt_jobs.py"), "--finalize-engram",
                    "--plan-json", str(plan_path), "--mem-avail-gib", "54.0",
                    "--ram-dir", "/mnt/ram", "--ssd-file", "/mnt/nvme/basalt_scratch/engram_tail.bin",
                    "--layout-out", str(layout_out), "--ram-jobs-out", str(ram_jobs_out),
                    "--ssd-extra-jobs-out", str(extra_jobs_out),
                ],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(r_fin.returncode, 0, r_fin.stderr)
            self.assertIn("ssd /mnt/nvme/basalt_scratch/engram_tail.bin", layout_out.read_text(encoding="utf-8"))
            self.assertIn("cache_skip ", layout_out.read_text(encoding="utf-8"))

            # 5) Stage 0 custom --ssd-dir in plan_storage + shell script contracts
            p_nvme = bj.plan_storage(
                int(162.85 * GIB), int(103.0 * GIB),
                ram_total_gib=176.9, disk_free_gib=300.0, vram_gib=95.6,
                ssd_dir="/mnt/nvme/basalt_scratch",
            )
            self.assertEqual(p_nvme["engram_tail_path"], "/mnt/nvme/basalt_scratch/engram_tail.bin")

            boot_sh = (self.p.vm_dir / "boot.sh").read_text(encoding="utf-8")
            serve_sh = (self.p.vm_dir / "serve.sh").read_text(encoding="utf-8")
            self.assertIn("stage0: selected fast local scratch", boot_sh)
            self.assertIn("--finalize-engram", boot_sh)
            self.assertIn("BASALT_ENGRAM_LAZY_OPEN=1", boot_sh)
            self.assertIn("BASALT_ENGRAM_LAYOUT", serve_sh)
            self.assertIn("BASALT_ENGRAM_INFLIGHT", serve_sh)
            self.assertNotIn("BASALT_WAVE_FETCH_CMD", boot_sh)
            self.assertNotIn("BASALT_WAVE_FETCH_CMD", serve_sh)
            self.assertNotIn("BASALT_ENGRAM_TAIL_FILE", serve_sh)

            # 6) lifecycle.STEPS matches ram+ram and hybrid multi-window timeline lines
            from basalt_colab import allocator, clients, diagnostics, lifecycle
            step_pats = {k: pat for k, pat, _ in lifecycle.STEPS}
            self.assertRegex("1s 00:00:01 stage0: selected fast local scratch /mnt/nvme/basalt_scratch", step_pats["stage0"])
            self.assertRegex("45s 00:00:45 engram finalize (avail=88.0 GiB): ram=82.94 GiB (2 win)", step_pats["engram_finalize"])
            self.assertRegex("70s 00:01:10 engram RAM windows done", step_pats["engram"])
            self.assertRegex("70s 00:01:10 engram done (/mnt/ram/engram.bin)", step_pats["engram"])
            self.assertRegex("85s 00:01:25 engram tail delta done (/content/engram_tail.bin)", step_pats["engram_delta"])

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
        finally:
            sys.path.remove(str(self.p.vm_dir))

    def test_mistral5_flash_mainline_model_support(self) -> None:
        from unittest import mock

        from basalt_colab import cli, clients, console, lifecycle, proxy

        m = manifest.load_manifest(self.p.vm_dir)
        m5 = m.model("mistral5-flash")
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

        # BootOverrides --model mistral5-flash resolves mxfp4, spec=4, Host RAM KV, vision=dynamic, uncensor=1
        ov = config.BootOverrides(model="m5f")
        m5_cfg = ov.apply_to(base, manifest=m)
        self.assertEqual(m5_cfg.basalt.model, "mistral5-flash")
        self.assertEqual(m5_cfg.basalt.quant, "mxfp4")
        self.assertEqual(m5_cfg.basalt.effective_spec, 4)
        self.assertEqual(m5_cfg.basalt.effective_kv_resident, "host")
        self.assertEqual(m5_cfg.basalt.vision, "dynamic")
        self.assertEqual(m5_cfg.basalt.effective_model_alias, "Mistral-5-Flash-Preview-MXFP4")
        self.assertEqual(m5_cfg.describe_uncensor(), "uncensored")
        self.assertIn("mistral5-flash ·", m5_cfg.describe_engine())
        self.assertIn("Host RAM KV", m5_cfg.describe_engine())
        self.assertNotIn("experimental", m5_cfg.describe_engine().lower())

        bv = m5_cfg.boot_vars(manifest=m)
        self.assertEqual(bv["MODEL_FAMILY"], "mistral5-flash")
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
        m5_vram_orig = config.BootOverrides(model="mistral5-flash", kv_resident="0", uncensor_scale=0.0).apply_to(base, manifest=m)
        self.assertEqual(m5_vram_orig.basalt.effective_kv_resident, "0")
        self.assertIn("VRAM KV", m5_vram_orig.describe_engine())
        self.assertEqual(m5_vram_orig.describe_uncensor(), "original")
        bv_vo = m5_vram_orig.boot_vars(manifest=m)
        self.assertEqual((bv_vo["KV_RESIDENT"], bv_vo["UNCENSOR"], bv_vo["UNCENSOR_SCALE"]), ("0", "0", "0"))
        self.assertNotEqual(m5_cfg.cold_signature(), m5_vram_orig.cold_signature())

        # Cross-model quant and kv_resident mismatches fail validation cleanly
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(model="mistral5-flash", quant="ud-iq1_m").apply_to(base, manifest=m)
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(quant="mxfp4").apply_to(base, manifest=m)
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(kv_resident="host").apply_to(base, manifest=m)

        # Round-trip TOML + set_config_value model & kv_resident switching
        sw, key, val = config.set_config_value(base, "model", "mistral5-flash")
        self.assertEqual((key, val, sw.basalt.quant, sw.basalt.spec), ("basalt.model", "mistral5-flash", "mxfp4", 4))
        sw_host, _, _ = config.set_config_value(sw, "kv_resident", "ram")
        self.assertEqual(sw_host.basalt.kv_resident, "host")
        reparsed = config.parse_toml(config.dump_toml(sw_host))
        self.assertEqual((reparsed.basalt.model, reparsed.basalt.quant, reparsed.basalt.kv_resident), ("mistral5-flash", "mxfp4", "host"))
        back, _, _ = config.set_config_value(sw_host, "model", "deepseek41")
        self.assertEqual((back.basalt.model, back.basalt.quant, back.basalt.spec, back.basalt.kv_resident), ("deepseek41", "stq-1.75", 6, "auto"))

        # Env overrides BASALT_COLAB_MODEL & BASALT_COLAB_KV_RESIDENT
        with mock.patch.dict(os.environ, {"BASALT_COLAB_MODEL": "mistral5-flash", "BASALT_COLAB_KV_RESIDENT": "vram"}, clear=False):
            env_cfg = config.apply_env_overrides(base)
        self.assertEqual((env_cfg.basalt.model, env_cfg.basalt.quant, env_cfg.basalt.kv_resident), ("mistral5-flash", "mxfp4", "0"))

        # Per-model KV format validation: mistral5-flash allows fp8/int8 (rejects fp16); deepseek41 allows fp8/fp16 (rejects int8)
        m5_int8, _, _ = config.set_config_value(sw, "kv", "int8")
        self.assertEqual(m5_int8.basalt.kv, "int8")
        with self.assertRaises(config.ConfigError):
            config.set_config_value(sw, "kv", "fp16")
        back_from_int8, _, _ = config.set_config_value(m5_int8, "model", "deepseek41")
        self.assertEqual(back_from_int8.basalt.kv, "fp8")
        with self.assertRaises(config.ConfigError):
            config.set_config_value(base, "kv", "int8")

        # Proxy effort normalization preserves native medium on Mistral 5 and maps numeric/xhigh cleanly
        raw_med = json.dumps({"model": "gpt-4o", "reasoning_effort": "medium", "messages": []}).encode()
        rewritten_med = json.loads(proxy.rewrite_request(raw_med, m5_cfg, "/v1/chat/completions"))
        self.assertEqual(rewritten_med["model"], "Mistral-5-Flash-Preview-MXFP4")
        self.assertEqual(rewritten_med["reasoning_effort"], "medium")
        for num, expected in (("30", "low"), ("50", "medium"), ("80", "high"), ("95", "max"), ("xhigh", "max")):
            raw_req = json.dumps({"model": "gpt-4o", "reasoning_effort": num, "messages": []}).encode()
            rewritten = json.loads(proxy.rewrite_request(raw_req, m5_cfg, "/v1/chat/completions"))
            self.assertEqual(rewritten["reasoning_effort"], expected)

        # Client config names & notes reflect Mistral 5 Flash (no hardcoded DeepSeek-V4.1)
        ep = clients.ClientEndpoint.from_config(m5_cfg, "sk-test", port=18080, paths=self.p)
        oc = clients.opencode_config_dict(ep)
        self.assertIn("Mistral-5-Flash", oc["provider"]["basalt"]["name"])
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
        ns = cli.build_parser().parse_args(["up", "-d", "--model", "mistral5-flash", "--kv-resident", "0"])
        self.assertEqual((ns.model, ns.kv_resident), ("mistral5-flash", "0"))
        meta = config.config_meta()
        self.assertIn("mistral5-flash", meta["models"])
        self.assertEqual(meta["model_quants"]["mistral5-flash"], list(config.MISTRAL5_QUANTS))
        self.assertEqual(meta["model_kvs"]["mistral5-flash"], ["fp8", "int8"])
        self.assertEqual(meta["kv_residents"], list(config.VALID_KV_RESIDENTS))
        html = console.render_console_html()
        self.assertIn(b'id="qModel"', html)
        self.assertIn(b"onQuickModelChange", html)

    def test_mistral5_abliteration_bf16_mxfp8_and_split_vfile(self) -> None:
        import math
        import random

        sys.path.insert(0, str(self.p.vm_dir))
        try:
            ab = importlib.import_module("abliterate_basalt")
            # Real 92-sublayer Mistral 5 Flash pattern groups into exactly 52 decoder blocks
            real_pattern = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
            self.assertEqual(len(real_pattern), 92)
            blocks = ab.parse_mistral5_blocks(real_pattern)
            self.assertEqual(len(blocks), 52)
            self.assertEqual(blocks[0], {"mix_sub": 0, "mix_ch": "M", "ffn_sub": 1, "ffn_ch": "-"})
            self.assertEqual(blocks[2], {"mix_sub": 4, "mix_ch": "M", "ffn_sub": None, "ffn_ch": None})
            self.assertEqual(blocks[3], {"mix_sub": 5, "mix_ch": "*", "ffn_sub": 5, "ffn_ch": "E"})

            # stage_flash.py exports FLASH_HEADER_PATH / FLASH_GGUF_TARGET_PATH / FLASH_GGUF_BASE_OFFSET
            stage_src = (self.p.vm_dir / "stage_flash.py").read_text(encoding="utf-8")
            for var in ("FLASH_HEADER_PATH", "FLASH_GGUF_TARGET_PATH", "FLASH_GGUF_BASE_OFFSET"):
                self.assertIn(var, stage_src)

            # Synthetic split head.bin + tail.bin (BASALTMF v2) with BF16 (type_id=30) & Basalt block_mxfp8 (type_id=46)
            def make_npy(arr_bytes: bytes, descr: str, shape: tuple[int, ...]) -> bytes:
                hdr = f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}, }}".encode("latin1")
                pad = (16 - (10 + len(hdr) + 1) % 16) % 16
                hdr = hdr + b" " * pad + b"\n"
                return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + arr_bytes

            dim, ne0_mx, ne0_bf = 128, 256, 64
            rng = random.Random(1337)
            # Build valid Basalt block_mxfp8 rows: 132 B per 128 elems = d[4] + qs[128]
            mx_buf = bytearray()
            for _ in range(dim):
                for _ in range(ne0_mx // 128):
                    mx_buf.extend(bytes([120, 120, 120, 120]))
                    mx_buf.extend(bytes(rng.choice([0, 0x80]) | rng.randint(16, 90) for _ in range(128)))
            bf_vals = []
            for _ in range(dim * ne0_bf):
                u32 = struct.unpack("<I", struct.pack("<f", rng.gauss(0.0, 0.05)))[0]
                bf_vals.append((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16)
            bf_buf = struct.pack(f"<{len(bf_vals)}H", *bf_vals)

            exp_off, exp_len = 65536, 1048576
            gguf_off = exp_off + exp_len
            t_defs = [
                ("blk.0.gdp_out", 46, [ne0_mx, dim], bytes(mx_buf)),
                ("blk.1.ffn_down", 46, [ne0_mx, dim], bytes(mx_buf)),
                ("blk.2.attn_out", 46, [ne0_mx, dim], bytes(mx_buf)),
                ("blk.2.shexp_down", 46, [ne0_mx, dim], bytes(mx_buf)),
                ("blk.2.moe_lat_up", 30, [ne0_bf, dim], bf_buf),
            ]
            gguf_buf = bytearray()
            tensors_meta: dict[str, dict[str, object]] = {}
            for name, tid, shape, data in t_defs:
                off = len(gguf_buf)
                gguf_buf.extend(data)
                tensors_meta[name] = {"section": "gguf", "offset": off, "bytes": len(data), "type_id": tid, "shape": shape}

            meta = {"gguf_kv": {"mistral5.layer_pattern": "M-*E"}, "tensors": tensors_meta}
            meta_bytes = json.dumps(meta).encode("utf-8")
            meta_off = gguf_off + len(gguf_buf)
            total_size = meta_off + len(meta_bytes)

            hdr = bytearray(65536)
            struct.pack_into("<8sIIQBB", hdr, 0, b"BASALTMF", 2, 3, total_size, 0, 0)
            for idx, (sname, soff, sbytes) in enumerate([
                ("experts", exp_off, exp_len),
                ("gguf", gguf_off, len(gguf_buf)),
                ("meta", meta_off, len(meta_bytes)),
            ]):
                struct.pack_into("<64sQQ", hdr, 64 + idx * 128, sname.encode().ljust(64, b"\x00"), soff, sbytes)

            head_p = self.tmp / "m5_head.bin"
            tail_p = self.tmp / "m5_tail.bin"
            head_p.write_bytes(hdr)
            tail_p.write_bytes(bytes(gguf_buf) + meta_bytes)

            q_raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            q_norm = math.sqrt(sum(x * x for x in q_raw))
            q_unit = [x / q_norm for x in q_raw]
            npz_p = self.tmp / "m5_edit.npz"
            with zipfile.ZipFile(npz_p, "w") as zf:
                zf.writestr("Q.npy", make_npy(struct.pack(f"<{dim}f", *q_unit), "<f4", (dim, 1)))
                zf.writestr("blocks.npy", make_npy(struct.pack("<4q", 0, 0, 1, 1), "<i8", (4,)))
                kinds_raw = b"".join(s.encode("utf-32-le").ljust(12, b"\x00") for s in ("mix", "ffn", "mix", "ffn"))
                zf.writestr("kinds.npy", make_npy(kinds_raw, "<U3", (4,)))
                zf.writestr("scales.npy", make_npy(struct.pack("<4f", 0.77, 1.0, 1.25, 1.86), "<f4", (4,)))

            # Plan builder maps 4 block/kind entries -> 5 tensors with tail-relative offsets
            _, secs = ab.parse_basalt_header(bytes(hdr))
            d_dim, _, q1, plan = ab.build_plan_from_meta(
                str(self.tmp / "virtual.basalt"), secs, meta, str(npz_p),
                scale_mult=1.0, data_file=str(tail_p), data_base_offset=gguf_off,
            )
            self.assertEqual(d_dim, dim)
            self.assertTrue(all(v == 0.0 for v in q1))
            self.assertEqual([p[1] for p in plan], [t[0] for t in t_defs])
            self.assertEqual(plan[0][5], 0)  # physical offset in tail.bin

            # On Linux with gcc, compile standalone abliterate.c and verify end-to-end execution
            if sys.platform.startswith("linux") and shutil.which("gcc"):
                ab_bin = self.tmp / "abliterate"
                rc = subprocess.run(
                    ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-fopenmp", "-DABLITERATE_STANDALONE",
                     str(self.p.vm_dir / "abliterate.c"), "-lm", "-o", str(ab_bin)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(rc.returncode, 0, rc.stderr)
                r = subprocess.run(
                    [sys.executable, str(self.p.vm_dir / "abliterate_basalt.py"),
                     str(self.tmp / "virtual.basalt"), str(npz_p), str(ab_bin),
                     "--header-file", str(head_p), "--data-file", str(tail_p),
                     "--data-base-offset", str(gguf_off), "--scale", "1.0"],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
                self.assertIn("abliterate done: 5 tensors", r.stdout)
                tail_after = tail_p.read_bytes()
                # Meta section untouched
                self.assertEqual(tail_after[len(gguf_buf):], meta_bytes)
                # Zero NaN E4M3 codes (0x7F/0xFF) and zero invalid UE8M0 scales (0xFF) across all MXFP8 blocks
                for name, tid, _, _ in t_defs:
                    if tid != 46:
                        continue
                    info = tensors_meta[name]
                    off_i = int(info["offset"])  # type: ignore[arg-type]
                    nb_i = int(info["bytes"])  # type: ignore[arg-type]
                    chunk = tail_after[off_i:off_i + nb_i]
                    for blk_off in range(0, len(chunk), 132):
                        self.assertNotIn(0xFF, chunk[blk_off:blk_off + 4])
                        self.assertFalse(any((b & 0x7F) == 0x7F for b in chunk[blk_off + 4:blk_off + 132]))
        finally:
            sys.path.remove(str(self.p.vm_dir))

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
            "BASALT_ENGRAM_LAZY_OPEN",
            "BASALT_ENGRAM_INFLIGHT",
        )
        for sym in required_syms:
            self.assertIn(sym, build_sh)

        wf_path = self.p.vm_dir.parent.parent / ".github" / "workflows" / "build-basalt-prebuilt.yml"
        if wf_path.is_file():
            wf_txt = wf_path.read_text(encoding="utf-8")
            self.assertIn('";".join(', wf_txt)
            for sym in required_syms:
                self.assertIn(sym, wf_txt)

    def test_stq175_preset_and_streaming_engram_transcode(self) -> None:
        import hashlib
        import http.server
        import math
        import random
        import threading

        m = manifest.load_manifest(self.p.vm_dir)
        stq = m.pack("stq-1.75")
        self.assertIsNotNone(stq)
        assert stq is not None
        self.assertIn("florian862-art/DeepSeek-V4.1-Flash-1214-STQ-Basalt", stq.url)
        self.assertEqual(stq.model_alias, "DeepSeek-V4.1-Flash-1214-STQ-1.75")
        u_stq, s_stq = m.abliteration_for("stq-1.75")
        u_iq1, s_iq1 = m.abliteration_for("ud-iq1_m")
        self.assertEqual((u_stq, s_stq), (u_iq1, s_iq1))

        # Quant aliases, config validation, and BootOverrides
        for alias in ("stq-1.75", "stq_1.75", "stq1.75", "1214-stq-1.75", "STQ-1.750BPW", "stq-1.75-v2"):
            self.assertEqual(config.quant_value(alias), "stq-1.75")
        base = config.Config()
        applied = config.BootOverrides(quant="stq-1.75").apply_to(base, manifest=m)
        self.assertEqual(applied.basalt.quant, "stq-1.75")
        self.assertEqual(applied.basalt.model, "deepseek41")
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(model="mistral5-flash", quant="stq-1.75").apply_to(base, manifest=m)

        sys.path.insert(0, str(self.p.vm_dir))
        try:
            import basalt_jobs as bj  # type: ignore[import-not-found]

            # 1. Policy selection for STQ-1.75 on Colab G4 (129.26 GiB bb, 150.21 GiB Q6_K Engram)
            rows = 768_022_850
            bb_bytes = int(129.26 * bj.GIB)
            eng_bytes = rows * 210
            q6k_meta = {"engram": {"type": "Q6_K", "type_id": 14, "row_bytes": 210, "row_values": 256, "rows": rows}}

            tc_default = bj.choose_engram_transcode(bb_bytes, eng_bytes, 176.9, 95.6, q6k_meta, mode="auto", ctx=262144, max_running=0)
            self.assertIsNotNone(tc_default)
            assert tc_default is not None
            self.assertEqual(tc_default["mode"], "q6k_to_q5k")
            self.assertEqual((tc_default["dst_type"], tc_default["dst_type_id"], tc_default["dst_row_bytes"]), ("Q5_K", 13, 176))
            self.assertEqual(tc_default["dst_bytes"], rows * 176)

            plan_q5 = bj.plan_storage(bb_bytes, tc_default["dst_bytes"], 176.9, 220.0, vram_gib=95.6, ram_engram_reserve_gib=4.0)
            self.assertEqual(plan_q5["stage_mode"], "ram+ram")
            self.assertEqual(plan_q5["engram_tail_path"], "")

            # Under 512K ctx, multi-slot concurrency, or tighter VM RAM (<176 GiB), auto falls back to 100%-RAM Q4_K (103 GiB)
            tc_512k = bj.choose_engram_transcode(bb_bytes, eng_bytes, 176.9, 95.6, q6k_meta, mode="auto", ctx=524288, max_running=0)
            self.assertIsNotNone(tc_512k)
            assert tc_512k is not None
            self.assertEqual(tc_512k["mode"], "q6k_to_q4k")
            self.assertEqual(tc_512k["dst_bytes"], rows * 144)

            tc_tight = bj.choose_engram_transcode(bb_bytes, eng_bytes, 175.0, 95.6, q6k_meta, mode="auto", ctx=262144, max_running=0)
            self.assertIsNotNone(tc_tight)
            assert tc_tight is not None
            self.assertEqual(tc_tight["mode"], "q6k_to_q4k")

            # mode="off", raw Q6_K fitting VM, or IQ4_NL pack -> None
            self.assertIsNone(bj.choose_engram_transcode(bb_bytes, eng_bytes, 176.9, 95.6, q6k_meta, mode="off"))
            self.assertIsNone(bj.choose_engram_transcode(bb_bytes, eng_bytes, 256.0, 95.6, q6k_meta, mode="auto"))
            iq4_meta = {"engram": {"type": "IQ4_NL", "type_id": 20, "row_bytes": 144, "row_values": 256, "rows": rows}}
            self.assertIsNone(bj.choose_engram_transcode(bb_bytes, rows * 144, 176.9, 95.6, iq4_meta, mode="auto"))

            # 2. build_jobs() with transcode attaches row metadata and destination size
            secs = [
                {"name": "experts", "offset": 65536, "bytes": 4096},
                {"name": "engram", "offset": 65536 + 4096, "bytes": 100 * 210},
                {"name": "meta", "offset": 65536 + 4096 + 100 * 210, "bytes": 512},
            ]
            _, ej, tj = bj.build_jobs(
                "https://example.invalid/m.basalt",
                65536 + 4096 + 100 * 210 + 512,
                secs,
                "/mnt/ram/model.basalt",
                "/mnt/ram/engram.bin",
                engram_transcode=dict(bj.TRANSCODE_SPECS["q6k_to_q5k"], bin="/content/basalt/engram_transcode"),
            )
            self.assertEqual(tj, [])
            self.assertEqual(len(ej), 1)
            self.assertEqual(ej[0]["size"], 100 * 210)
            self.assertEqual(ej[0]["dest_size"], 100 * 176)
            self.assertEqual(ej[0]["transcode"]["mode"], "q6k_to_q5k")

            # 3. patch_meta_engram() updates meta JSON in-place + refreshes header SHA-256
            syn_rows = 64
            syn_eng_bytes = syn_rows * 210
            syn_meta_obj = {
                "engram": {
                    "type": "Q6_K",
                    "type_id": 14,
                    "row_bytes": 210,
                    "row_values": 256,
                    "rows": syn_rows,
                    "bytes": syn_eng_bytes,
                    "ple.layers": [1, 14],
                }
            }
            meta_raw = json.dumps(syn_meta_obj, indent=2).encode("utf-8")
            meta_off = bj.HEADER_BYTES
            eng_off = meta_off + len(meta_raw)
            total_sz = eng_off + syn_eng_bytes
            hdr = bytearray(bj.HEADER_BYTES)
            struct.pack_into("<8sIIQBB", hdr, 0, b"BASALTMF", 3, 2, total_sz, 0, 0)
            struct.pack_into("<64sQQ32s", hdr, 64, b"meta", meta_off, len(meta_raw), hashlib.sha256(meta_raw).digest())
            struct.pack_into("<64sQQ32s", hdr, 64 + 128, b"engram", eng_off, syn_eng_bytes, b"\x00" * 32)
            pack_p = self.tmp / "syn_stq.basalt"
            pack_p.write_bytes(bytes(hdr) + meta_raw + b"\x00" * syn_eng_bytes)

            patched_rows, patched_bytes = bj.patch_meta_engram(str(pack_p), "Q5_K", 13, 176)
            self.assertEqual((patched_rows, patched_bytes), (syn_rows, syn_rows * 176))
            raw_after = pack_p.read_bytes()
            self.assertEqual(len(raw_after), total_sz)
            _, secs_after = bj.parse_header(raw_after[:bj.HEADER_BYTES])
            meta_sec_after = next(s for s in secs_after if s["name"] == "meta")
            meta_bytes_after = raw_after[meta_sec_after["offset"]:meta_sec_after["offset"] + meta_sec_after["bytes"]]
            self.assertEqual(meta_sec_after["sha256"], hashlib.sha256(meta_bytes_after).hexdigest())
            parsed_after = json.loads(meta_bytes_after.decode("utf-8"))
            self.assertEqual(parsed_after["engram"]["type"], "Q5_K")
            self.assertEqual(parsed_after["engram"]["type_id"], 13)
            self.assertEqual(parsed_after["engram"]["row_bytes"], 176)
            self.assertEqual(parsed_after["engram"]["bytes"], syn_rows * 176)
            self.assertEqual(parsed_after["engram"]["ple.layers"], [1, 14])

            # 4. On Linux with gcc, compile engram_transcode.c strictly and verify Q5_K & Q4_K numerical parity + guards
            if sys.platform.startswith("linux") and shutil.which("gcc"):
                et_bin = self.tmp / "engram_transcode"
                rc = subprocess.run(
                    ["gcc", "-O2", "-Wall", "-Wextra", "-Werror",
                     str(self.p.vm_dir / "engram_transcode.c"), "-lm", "-o", str(et_bin)],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(rc.returncode, 0, rc.stderr)

                def _fp16(b: bytes) -> float:
                    return float(struct.unpack("<e", b)[0])

                def _dq_q6k(raw_blk: bytes) -> list[float]:
                    ql, qh = raw_blk[0:128], raw_blk[128:192]
                    sc = struct.unpack("<16b", raw_blk[192:208])
                    d = _fp16(raw_blk[208:210])
                    out = [0.0] * 256
                    for n in range(0, 256, 128):
                        ql_p, qh_p, sc_p = (n // 128) * 64, (n // 128) * 32, (n // 128) * 8
                        for l_idx in range(32):
                            is_ = l_idx // 16
                            out[n + l_idx + 0] = d * sc[sc_p + is_ + 0] * (((ql[ql_p + l_idx] & 0xF) | (((qh[qh_p + l_idx] >> 0) & 3) << 4)) - 32)
                            out[n + l_idx + 32] = d * sc[sc_p + is_ + 2] * (((ql[ql_p + l_idx + 32] & 0xF) | (((qh[qh_p + l_idx] >> 2) & 3) << 4)) - 32)
                            out[n + l_idx + 64] = d * sc[sc_p + is_ + 4] * (((ql[ql_p + l_idx] >> 4) | (((qh[qh_p + l_idx] >> 4) & 3) << 4)) - 32)
                            out[n + l_idx + 96] = d * sc[sc_p + is_ + 6] * (((ql[ql_p + l_idx + 32] >> 4) | (((qh[qh_p + l_idx] >> 6) & 3) << 4)) - 32)
                    return out

                def _get_sm(j: int, s: bytes) -> tuple[int, int]:
                    if j < 4:
                        return s[j] & 63, s[j + 4] & 63
                    return (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)

                def _dq_q5k(raw_blk: bytes) -> list[float]:
                    d, dmin = _fp16(raw_blk[0:2]), _fp16(raw_blk[2:4])
                    scales, qh, qs = raw_blk[4:16], raw_blk[16:48], raw_blk[48:176]
                    out, is_, u1, u2 = [], 0, 1, 2
                    for j in range(0, 256, 64):
                        sc, mn = _get_sm(is_, scales)
                        d1, m1 = d * sc, dmin * mn
                        sc, mn = _get_sm(is_ + 1, scales)
                        d2, m2 = d * sc, dmin * mn
                        qoff = (j // 64) * 32
                        for l_idx in range(32):
                            out.append(d1 * ((qs[qoff + l_idx] & 0xF) + (16 if (qh[l_idx] & u1) else 0)) - m1)
                        for l_idx in range(32):
                            out.append(d2 * ((qs[qoff + l_idx] >> 4) + (16 if (qh[l_idx] & u2) else 0)) - m2)
                        is_ += 2
                        u1 <<= 2
                        u2 <<= 2
                    return out

                def _dq_q4k(raw_blk: bytes) -> list[float]:
                    d, dmin = _fp16(raw_blk[0:2]), _fp16(raw_blk[2:4])
                    scales, qs = raw_blk[4:16], raw_blk[16:144]
                    out, is_ = [], 0
                    for j in range(0, 256, 64):
                        sc, mn = _get_sm(is_, scales)
                        d1, m1 = d * sc, dmin * mn
                        sc, mn = _get_sm(is_ + 1, scales)
                        d2, m2 = d * sc, dmin * mn
                        qoff = (j // 64) * 32
                        for l_idx in range(32):
                            out.append(d1 * (qs[qoff + l_idx] & 0xF) - m1)
                        for l_idx in range(32):
                            out.append(d2 * (qs[qoff + l_idx] >> 4) - m2)
                        is_ += 2
                    return out

                rng = random.Random(2026)
                in_blks = bytearray()
                # Row 0: all-zero block; Row 1: all-negative scales; Row 2: all-positive scales; Rows 3..31: mixed random
                in_blks.extend(b"\x00" * 210)
                for r_idx in range(1, 32):
                    ql = bytes(rng.randrange(256) for _ in range(128))
                    qh = bytes(rng.randrange(256) for _ in range(64))
                    if r_idx == 1:
                        sc_vals = [-rng.randint(1, 40) for _ in range(16)]
                    elif r_idx == 2:
                        sc_vals = [rng.randint(1, 40) for _ in range(16)]
                    else:
                        sc_vals = [rng.randint(-40, 40) for _ in range(16)]
                    sc_bytes = struct.pack("<16b", *sc_vals)
                    d_bytes = struct.pack("<e", 0.0025 * (1 + (r_idx % 5)))
                    in_blks.extend(ql + qh + sc_bytes + d_bytes)

                ref_rows = [_dq_q6k(bytes(in_blks[i * 210:(i + 1) * 210])) for i in range(32)]
                for mode, rb, dq_fn, min_cos in (
                    ("q6k_to_q5k", 176, _dq_q5k, 0.999),
                    ("q6k_to_q4k", 144, _dq_q4k, 0.995),
                ):
                    out_f = self.tmp / f"out_{mode}.bin"
                    sentinel = b"\xAA" * 64
                    out_f.write_bytes(sentinel + b"\x00" * (32 * rb))
                    r_ok = subprocess.run(
                        [str(et_bin), "--mode", mode, "--rows", "32", "--out", str(out_f), "--offset", "64"],
                        input=bytes(in_blks), capture_output=True, timeout=30,
                    )
                    self.assertEqual(r_ok.returncode, 0, r_ok.stderr.decode("utf-8", "replace"))
                    out_data = out_f.read_bytes()
                    self.assertEqual(out_data[:64], sentinel)
                    payload = out_data[64:]
                    self.assertEqual(len(payload), 32 * rb)
                    # Row 0 all-zero must stay all-zero
                    self.assertTrue(all(v == 0.0 for v in dq_fn(payload[:rb])))
                    dot = na = nb = 0.0
                    for i in range(1, 32):
                        got = dq_fn(payload[i * rb:(i + 1) * rb])
                        for x, y in zip(ref_rows[i], got, strict=True):
                            dot += x * y
                            na += x * x
                            nb += y * y
                    cos = dot / math.sqrt(na * nb)
                    self.assertGreater(cos, min_cos, f"{mode} cosine={cos:.6f} < {min_cos}")

                    # Truncated EOF and trailing bytes must fail non-zero
                    r_eof = subprocess.run(
                        [str(et_bin), "--mode", mode, "--rows", "32", "--out", str(out_f), "--offset", "64"],
                        input=bytes(in_blks[:-1]), capture_output=True, timeout=30,
                    )
                    self.assertNotEqual(r_eof.returncode, 0)
                    r_trail = subprocess.run(
                        [str(et_bin), "--mode", mode, "--rows", "32", "--out", str(out_f), "--offset", "64"],
                        input=bytes(in_blks) + b"\x00", capture_output=True, timeout=30,
                    )
                    self.assertNotEqual(r_trail.returncode, 0)

                # 5. End-to-end pfetch.py + curl | engram_transcode over local HTTP Range server (multi-chunk)
                if shutil.which("curl"):
                    blob = b"\x00" * 1024 + bytes(in_blks) * 200  # 6,400 rows (~1.34 MiB -> 2 chunks with --chunk-mb 1)

                    class _RangeHandler(http.server.BaseHTTPRequestHandler):
                        def log_message(self, fmt: str, *args: object) -> None:
                            return

                        def do_GET(self) -> None:
                            rng_hdr = self.headers.get("Range", "")
                            m_rng = re.match(r"bytes=(\d+)-(\d+)", rng_hdr)
                            if m_rng:
                                a, b = int(m_rng.group(1)), int(m_rng.group(2))
                                chunk = blob[a:b + 1]
                                self.send_response(206)
                                self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
                                self.send_header("Content-Length", str(len(chunk)))
                                self.end_headers()
                                self.wfile.write(chunk)
                            else:
                                self.send_response(200)
                                self.send_header("Content-Length", str(len(blob)))
                                self.end_headers()
                                self.wfile.write(blob)

                    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
                    port = srv.server_address[1]
                    th = threading.Thread(target=srv.serve_forever, daemon=True)
                    th.start()
                    try:
                        pf_out = self.tmp / "pfetch_q5k.bin"
                        jobs_p = self.tmp / "pfetch_jobs.json"
                        jobs_p.write_text(json.dumps([{
                            "url": f"http://127.0.0.1:{port}/pack.basalt",
                            "dest": str(pf_out),
                            "dest_size": 6400 * 176,
                            "src_off": 1024,
                            "dest_off": 0,
                            "size": 6400 * 210,
                            "transcode": {
                                "bin": str(et_bin),
                                "mode": "q6k_to_q5k",
                                "src_row_bytes": 210,
                                "dst_row_bytes": 176,
                            },
                        }]), encoding="utf-8")
                        r_pf = subprocess.run(
                            [sys.executable, str(self.p.vm_dir / "pfetch.py"), str(jobs_p),
                             "--workers", "2", "--chunk-mb", "1", "--tag", "test-tc"],
                            capture_output=True, text=True, timeout=30,
                        )
                        self.assertEqual(r_pf.returncode, 0, r_pf.stdout + r_pf.stderr)
                        pf_bytes = pf_out.read_bytes()
                        self.assertEqual(len(pf_bytes), 6400 * 176)
                        # Compare first 32 rows AND rows crossing the 1 MiB chunk boundary against direct transcode
                        direct_32 = (self.tmp / "out_q6k_to_q5k.bin").read_bytes()[64:]
                        self.assertEqual(pf_bytes[:32 * 176], direct_32)
                        self.assertEqual(pf_bytes[199 * 32 * 176:], direct_32)
                    finally:
                        srv.shutdown()
                        srv.server_close()
        finally:
            sys.path.remove(str(self.p.vm_dir))

    def test_reconcile_model_switch_and_stale_pack_url(self) -> None:
        m = manifest.load_manifest(self.p.vm_dir)
        # 1. Switching away from custom clears stale pack_url across set_config_value / env / BootOverrides
        base = config.Config()
        base.basalt.quant = "custom"
        base.basalt.pack_url = "https://example.test/ds41.basalt"
        c1, _, _ = config.set_config_value(base, "quant", "stq-1.75")
        self.assertEqual((c1.basalt.quant, c1.basalt.pack_url), ("stq-1.75", ""))

        # 2. Switching model while quant == "custom" WITHOUT a new pack_url resets quant & clears cross-model pack_url
        c2, _, _ = config.set_config_value(base, "model", "mistral5-flash")
        self.assertEqual((c2.basalt.model, c2.basalt.quant, c2.basalt.pack_url), ("mistral5-flash", "mxfp4", ""))

        # 3. BootOverrides switching model without explicit pack_url also clears old model's custom pack_url
        c3 = config.BootOverrides(model="mistral5-flash").apply_to(base, manifest=m)
        self.assertEqual((c3.basalt.model, c3.basalt.quant, c3.basalt.pack_url), ("mistral5-flash", "mxfp4", ""))

        # 4. BootOverrides switching model WITH an explicit pack_url keeps custom + new URL
        c4 = config.BootOverrides(model="mistral5-flash", pack_url="https://example.test/m5f.basalt").apply_to(
            base, manifest=m
        )
        self.assertEqual(
            (c4.basalt.model, c4.basalt.quant, c4.basalt.pack_url),
            ("mistral5-flash", "custom", "https://example.test/m5f.basalt"),
        )

        # 5. Env override switching model clears stale custom pack_url unless BASALT_COLAB_PACK_URL is also set
        old_env = {k: os.environ.get(k) for k in ("BASALT_COLAB_MODEL", "BASALT_COLAB_QUANT", "BASALT_COLAB_PACK_URL")}
        try:
            os.environ["BASALT_COLAB_MODEL"] = "mistral5-flash"
            os.environ.pop("BASALT_COLAB_QUANT", None)
            os.environ.pop("BASALT_COLAB_PACK_URL", None)
            c5 = config.apply_env_overrides(base)
            self.assertEqual((c5.basalt.model, c5.basalt.quant, c5.basalt.pack_url), ("mistral5-flash", "mxfp4", ""))

            os.environ["BASALT_COLAB_PACK_URL"] = "https://example.test/m5f-env.basalt"
            c6 = config.apply_env_overrides(base)
            self.assertEqual(
                (c6.basalt.model, c6.basalt.quant, c6.basalt.pack_url),
                ("mistral5-flash", "custom", "https://example.test/m5f-env.basalt"),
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

    def test_boot_sh_strict_abliteration_sha_both_models(self) -> None:
        boot_sh = (self.p.vm_dir / "boot.sh").read_text(encoding="utf-8")
        pat = re.compile(
            r'fetch_abliteration_bg\(\)\s*\{.*?\n\}\n',
            re.S,
        )
        m = pat.search(boot_sh)
        self.assertIsNotNone(m, "fetch_abliteration_bg helper missing from boot.sh")
        assert m is not None
        self.assertRegex(
            m.group(0),
            re.compile(
                r'\[\s*-n\s*"\$\{ABLIT_SHA:-\}"\s*\].*?sha256sum\s+/content/patch/abliteration-edit\.npz\s*\|\s*grep\s+-qiE\s+"\^\$\{ABLIT_SHA\}\[\[:space:\]\]"',
                re.S,
            ),
        )
        # Both Mistral 5 Flash and DeepSeek-V4.1-Flash branches invoke fetch_abliteration_bg
        call_sites = re.findall(r"(?m)^\s*fetch_abliteration_bg\s*$", boot_sh)
        self.assertEqual(len(call_sites), 2, "expected fetch_abliteration_bg called on both Mistral 5 and DeepSeek branches")

    def test_vm_phase1_bug_regressions(self) -> None:
        import http.server
        import threading

        sys.path.insert(0, str(self.p.vm_dir))
        try:
            import _basalt_pack as bp  # type: ignore[import-not-found]
            import basalt_jobs as bj  # type: ignore[import-not-found]
            import pfetch as pf  # type: ignore[import-not-found]
            import stage_flash as sf  # type: ignore[import-not-found]

            # 1. basalt_jobs.read_meta() fails fast instead of returning {} on HTTP error
            class _ErrHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    return

                def do_GET(self) -> None:
                    self.send_response(500)
                    self.end_headers()

            err_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ErrHandler)
            err_port = err_srv.server_address[1]
            threading.Thread(target=err_srv.serve_forever, daemon=True).start()
            try:
                with unittest.mock.patch.object(bp.time, "sleep", return_value=None):
                    with self.assertRaises(RuntimeError):
                        bj.read_meta(
                            f"http://127.0.0.1:{err_port}/pack.basalt",
                            [{"name": "meta", "offset": 0, "bytes": 16}],
                        )
            finally:
                err_srv.shutdown()
                err_srv.server_close()

            # 1b. basalt_jobs.read_header(..., cache_file=...) hits HTTP only once across repeated calls
            hdr_blob = bytearray(bp.HEADER_BYTES)
            struct.pack_into("<8sIIQBB", hdr_blob, 0, b"BASALTMF", 3, 1, bp.HEADER_BYTES + 16, 0, 0)
            struct.pack_into("<64sQQ", hdr_blob, 64, b"meta", bp.HEADER_BYTES, 16)
            hdr_gets = [0]

            class _HdrOnceHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    return

                def do_GET(self) -> None:
                    m_rng = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                    if m_rng:
                        a, b = int(m_rng.group(1)), int(m_rng.group(2))
                        if b > 0:
                            hdr_gets[0] += 1
                        chunk = bytes(hdr_blob[a:b + 1])
                        self.send_response(206)
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                    else:
                        self.send_response(200)
                        self.end_headers()

            hdr_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HdrOnceHandler)
            hdr_port = hdr_srv.server_address[1]
            threading.Thread(target=hdr_srv.serve_forever, daemon=True).start()
            try:
                cache_p = str(self.tmp / "hdr_cache.bin")
                fb1, secs1 = bj.read_header(f"http://127.0.0.1:{hdr_port}/p.basalt", cache_file=cache_p)
                fb2, secs2 = bj.read_header(f"http://127.0.0.1:{hdr_port}/p.basalt", cache_file=cache_p)
                self.assertEqual((fb1, secs1), (fb2, secs2))
                self.assertEqual(hdr_gets[0], 1)
            finally:
                hdr_srv.shutdown()
                hdr_srv.server_close()

            # 2. stage_flash.parallel_download_range rejects HTTP 200 when remote_start > 0 and cleans .part
            class _Always200Handler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    return

                def do_HEAD(self) -> None:
                    self.send_response(200)
                    self.end_headers()

                def do_GET(self) -> None:
                    body = b"X" * 4096
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            s200 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Always200Handler)
            s200_port = s200.server_address[1]
            threading.Thread(target=s200.serve_forever, daemon=True).start()
            try:
                dest_200 = self.tmp / "bad200.bin"
                with unittest.mock.patch.object(sf.time, "sleep", return_value=None):
                    with self.assertRaises(RuntimeError):
                        sf.parallel_download_range(
                            f"http://127.0.0.1:{s200_port}/pack.basalt",
                            remote_start=1024,
                            length=1024,
                            dest_path=dest_200,
                            auth_header=None,
                            conns=1,
                            chunk_bytes=1024,
                        )
                self.assertFalse(dest_200.exists())
                self.assertFalse(dest_200.with_suffix(".bin.part").exists())
            finally:
                s200.shutdown()
                s200.server_close()

            # 3. pfetch.py cross-origin redirect strips HF auth header AND refreshes expired 403 signed URL
            #    even when piped into a streaming sink (curl rc=22 not masked by sink EOF rc=1)
            payload = bytes((i * 37) % 251 for i in range(4096))
            cdn_auth_seen: list[str | None] = []
            origin_auth_seen: list[str | None] = []
            gen_counter = [0]

            class _CdnHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    return

                def do_GET(self) -> None:
                    cdn_auth_seen.append(self.headers.get("Authorization"))
                    if self.path == "/v1" and self.headers.get("Range") != "bytes=0-0":
                        # Simulate signed URL expiring between resolve() and worker Range GET
                        self.send_response(403)
                        self.end_headers()
                        return
                    m_rng = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                    if m_rng:
                        a, b = int(m_rng.group(1)), int(m_rng.group(2))
                        chunk = payload[a:b + 1]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {a}-{b}/{len(payload)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                    else:
                        self.send_response(200)
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)

            cdn_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CdnHandler)
            cdn_port = cdn_srv.server_address[1]

            class _OriginHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: object) -> None:
                    return

                def do_GET(self) -> None:
                    origin_auth_seen.append(self.headers.get("Authorization"))
                    gen_counter[0] += 1
                    ver = "v1" if gen_counter[0] == 1 else "v2"
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{cdn_port}/{ver}")
                    self.end_headers()

            orig_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OriginHandler)
            orig_port = orig_srv.server_address[1]
            threading.Thread(target=cdn_srv.serve_forever, daemon=True).start()
            threading.Thread(target=orig_srv.serve_forever, daemon=True).start()
            try:
                hdr_f = self.tmp / "hf_hdr"
                hdr_f.write_text("Authorization: Bearer hf_secret_token\n", encoding="utf-8")
                final_u, same_orig = pf.resolve(f"http://127.0.0.1:{orig_port}/pack.basalt", str(hdr_f))
                self.assertEqual(final_u, f"http://127.0.0.1:{cdn_port}/v1")
                self.assertFalse(same_orig)
                self.assertEqual(origin_auth_seen, ["Bearer hf_secret_token"])
                self.assertEqual(cdn_auth_seen, [None])

                if shutil.which("curl"):
                    # Reset state for end-to-end pfetch.py subprocess with streaming transcode sink
                    gen_counter[0] = 0
                    cdn_auth_seen.clear()
                    origin_auth_seen.clear()

                    fake_sink = self.tmp / "fake_sink.py"
                    fake_sink.write_text(
                        "#!/usr/bin/env python3\n"
                        "import argparse, os, sys\n"
                        "ap = argparse.ArgumentParser()\n"
                        "ap.add_argument('--mode'); ap.add_argument('--rows', type=int)\n"
                        "ap.add_argument('--out'); ap.add_argument('--offset', type=int)\n"
                        "a = ap.parse_args()\n"
                        "data = sys.stdin.buffer.read()\n"
                        "if len(data) != a.rows * 16: sys.exit(1)\n"
                        "fd = os.open(a.out, os.O_WRONLY)\n"
                        "os.pwrite(fd, data, a.offset); os.close(fd)\n",
                        encoding="utf-8",
                    )
                    os.chmod(fake_sink, 0o755)
                    out_p = self.tmp / "refreshed_tc.bin"
                    jobs_p = self.tmp / "refresh_jobs.json"
                    jobs_p.write_text(
                        json.dumps([{
                            "url": f"http://127.0.0.1:{orig_port}/pack.basalt",
                            "hdr": str(hdr_f),
                            "dest": str(out_p),
                            "dest_size": len(payload),
                            "src_off": 0,
                            "dest_off": 0,
                            "size": len(payload),
                            "transcode": {
                                "bin": str(fake_sink),
                                "mode": "identity",
                                "src_row_bytes": 16,
                                "dst_row_bytes": 16,
                            },
                        }]),
                        encoding="utf-8",
                    )
                    r = subprocess.run(
                        [sys.executable, str(self.p.vm_dir / "pfetch.py"), str(jobs_p),
                         "--workers", "1", "--chunk-mb", "1", "--tag", "test-403"],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                    self.assertEqual(out_p.read_bytes(), payload)
                    self.assertGreaterEqual(gen_counter[0], 2, "expected pfetch to refresh signed URL after HTTP 403")
                    self.assertTrue(all(v is None for v in cdn_auth_seen), f"HF auth leaked to CDN: {cdn_auth_seen}")
            finally:
                orig_srv.shutdown()
                orig_srv.server_close()
                cdn_srv.shutdown()
                cdn_srv.server_close()
        finally:
            sys.path.remove(str(self.p.vm_dir))


if __name__ == "__main__":
    unittest.main()
