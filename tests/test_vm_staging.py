"""Unit tests for VM staging, serve config, basalt_jobs planner, pfetch, and engram transcode."""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basalt_colab import config, manifest, paths  # noqa: E402


class VmStagingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="bcolab-vm-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.p = paths.get_paths(home_override=self.tmp, vm_override=ROOT / "basalt_colab" / "vm")
        self.p.ensure_dirs()
        self.p.key_file.write_text("sk-ds41-" + "a" * 48 + "\n", encoding="utf-8")

    def test_serve_sh_v2_schema_and_jobs(self) -> None:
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
        env_m5_auto = dict(env, MODEL_FAMILY="mistral5", MODEL_ALIAS="Mistral-5-Flash-Preview-MXFP4", SPEC_MAX="4", KV_RESIDENT="auto")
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

            hdr_v3_multi = bytearray(hdr_v3)
            struct.pack_into("<8sIIQBB", hdr_v3_multi, 0, b"BASALTMF", 3, len(sections), file_bytes, 0, 1)
            with self.assertRaises(ValueError):
                bj.parse_header(bytes(hdr_v3_multi))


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

        finally:
            sys.path.remove(str(self.p.vm_dir))

    def test_pfetch_range_retry(self) -> None:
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

        finally:
            sys.path.remove(str(self.p.vm_dir))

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
            config.BootOverrides(model="mistral5", quant="stq-1.75").apply_to(base, manifest=m)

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

                if os.name == "posix" and shutil.which("curl"):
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

    def test_pfetch_c_keepalive_transcode_and_403_refresh(self) -> None:
        if not (sys.platform.startswith("linux") and shutil.which("gcc")):
            return
        import ctypes
        import hashlib
        import http.server
        import random
        import threading

        try:
            ctypes.CDLL("libcurl.so.4")
        except OSError:
            return

        pf_bin = self.tmp / "pfetch_c"
        et_bin = self.tmp / "engram_transcode"
        for cmd in (
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror",
             str(self.p.vm_dir / "pfetch_c.c"), "-ldl", "-lpthread", "-lm", "-o", str(pf_bin)],
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror",
             str(self.p.vm_dir / "engram_transcode.c"), "-lm", "-o", str(et_bin)],
        ):
            r_cc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_cc.returncode, 0, r_cc.stderr)

        # Build synthetic Q6_K rows (32 distinct rows repeated 200x = 6,400 rows ~1.34 MiB > 1 MiB chunk)
        rng = random.Random(1337)
        base_rows = bytearray(b"\x00" * 210)
        for r_idx in range(1, 32):
            ql = bytes(rng.randrange(256) for _ in range(128))
            qh = bytes(rng.randrange(256) for _ in range(64))
            sc_bytes = struct.pack("<16b", *(rng.randint(-40, 40) for _ in range(16)))
            d_bytes = struct.pack("<e", 0.003 * (1 + (r_idx % 4)))
            base_rows.extend(ql + qh + sc_bytes + d_bytes)
        q6_blob = bytes(base_rows) * 200
        raw_blob = b"\x5A" * 4096 + q6_blob

        cdn_auth_seen: list[str | None] = []
        origin_auth_seen: list[str | None] = []
        gen_counter = [0]
        fail_first_v1 = [True]

        class _CdnHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                cdn_auth_seen.append(self.headers.get("Authorization"))
                if self.path == "/v1" and self.headers.get("Range") != "bytes=0-0" and fail_first_v1[0]:
                    fail_first_v1[0] = False
                    body = b"expired presigned url"
                    self.send_response(403)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                m_rng = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                if not m_rng:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                a, b = int(m_rng.group(1)), int(m_rng.group(2))
                chunk = raw_blob[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(raw_blob)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

        cdn_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CdnHandler)
        cdn_port = cdn_srv.server_address[1]

        class _OriginHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_GET(self) -> None:
                origin_auth_seen.append(self.headers.get("Authorization"))
                gen_counter[0] += 1
                ver = "v1" if gen_counter[0] == 1 else "v2"
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{cdn_port}/{ver}")
                self.send_header("Content-Length", "0")
                self.end_headers()

        orig_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OriginHandler)
        orig_port = orig_srv.server_address[1]
        threading.Thread(target=cdn_srv.serve_forever, daemon=True).start()
        threading.Thread(target=orig_srv.serve_forever, daemon=True).start()
        try:
            hdr_f = self.tmp / "hf_hdr"
            hdr_f.write_text("Authorization: Bearer hf_pfetch_c_secret\n", encoding="utf-8")
            env_c = dict(os.environ, PFETCH_C_BIN=str(pf_bin))

            # 1. Raw multi-chunk download through pfetch.py -> pfetch_c with 302 auth strip + 403 refresh
            raw_out = self.tmp / "raw_out.bin"
            raw_log = self.tmp / "raw.log"
            raw_jobs = self.tmp / "raw_jobs.json"
            raw_jobs.write_text(json.dumps([{
                "url": f"http://127.0.0.1:{orig_port}/pack.basalt",
                "hdr": str(hdr_f),
                "dest": str(raw_out),
                "dest_size": len(raw_blob),
                "src_off": 0,
                "dest_off": 0,
                "size": len(raw_blob),
            }]), encoding="utf-8")
            r_raw = subprocess.run(
                [sys.executable, str(self.p.vm_dir / "pfetch.py"), str(raw_jobs),
                 "--workers", "4", "--chunk-mb", "1", "--tag", "test-raw-c", "--log", str(raw_log)],
                env=env_c, capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(r_raw.returncode, 0, r_raw.stdout + r_raw.stderr)
            self.assertEqual(hashlib.sha256(raw_out.read_bytes()).hexdigest(), hashlib.sha256(raw_blob).hexdigest())
            self.assertIn("(libcurl, w=", raw_log.read_text(encoding="utf-8"))
            self.assertGreaterEqual(gen_counter[0], 2, "expected pfetch_c to refresh URL on 403")
            self.assertTrue(all(v == "Bearer hf_pfetch_c_secret" for v in origin_auth_seen))
            self.assertTrue(all(v is None for v in cdn_auth_seen), f"auth leaked to CDN: {cdn_auth_seen}")

            # 2. In-process Q6_K->Q5_K & Q6_K->Q4_K transcode bit-exact parity vs standalone engram_transcode
            for mode, dst_rb in (("q6k_to_q5k", 176), ("q6k_to_q4k", 144)):
                ref_out = self.tmp / f"ref_{mode}.bin"
                ref_out.write_bytes(b"\x00" * (6400 * dst_rb))
                r_ref = subprocess.run(
                    [str(et_bin), "--mode", mode, "--rows", "6400", "--out", str(ref_out), "--offset", "0"],
                    input=q6_blob, capture_output=True, timeout=30,
                )
                self.assertEqual(r_ref.returncode, 0, r_ref.stderr.decode("utf-8", "replace"))

                c_out = self.tmp / f"c_{mode}.bin"
                c_log = self.tmp / f"c_{mode}.log"
                tc_jobs = self.tmp / f"tc_{mode}_jobs.json"
                tc_jobs.write_text(json.dumps([{
                    "url": f"http://127.0.0.1:{orig_port}/pack.basalt",
                    "hdr": str(hdr_f),
                    "dest": str(c_out),
                    "dest_size": 6400 * dst_rb,
                    "src_off": 4096,
                    "dest_off": 0,
                    "size": len(q6_blob),
                    "transcode": {
                        "bin": str(et_bin),
                        "mode": mode,
                        "src_row_bytes": 210,
                        "dst_row_bytes": dst_rb,
                    },
                }]), encoding="utf-8")
                r_tc = subprocess.run(
                    [sys.executable, str(self.p.vm_dir / "pfetch.py"), str(tc_jobs),
                     "--workers", "4", "--chunk-mb", "1", "--tag", f"tc-{mode}", "--log", str(c_log)],
                    env=env_c, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r_tc.returncode, 0, r_tc.stdout + r_tc.stderr)
                self.assertIn("(libcurl, w=", c_log.read_text(encoding="utf-8"))
                self.assertEqual(
                    hashlib.sha256(c_out.read_bytes()).hexdigest(),
                    hashlib.sha256(ref_out.read_bytes()).hexdigest(),
                    f"in-process {mode} differed from standalone engram_transcode",
                )
        finally:
            orig_srv.shutdown()
            orig_srv.server_close()
            cdn_srv.shutdown()
            cdn_srv.server_close()

    def test_vfile_sliding_window_prefetcher(self) -> None:
        if not (sys.platform.startswith("linux") and shutil.which("gcc")):
            return
        import ctypes
        import hashlib
        import http.server
        import threading

        try:
            ctypes.CDLL("libcurl.so.4")
        except OSError:
            return

        so_path = self.tmp / "libbasalt_vfile.so"
        r_cc = subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(self.p.vm_dir / "basalt_vfile.c"), "-o", str(so_path), "-ldl", "-lpthread"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_cc.returncode, 0, r_cc.stderr)

        # Synthetic 10 MiB pack: 64 KiB head MAP + 9 MiB HTTP region + 960 KiB tail MAP
        head_len = 65536
        http_len = 9 * 1024 * 1024
        tail_len = 960 * 1024
        total_len = head_len + http_len + tail_len
        head_data = b"BASALTMF" + bytes((i * 13) & 0xFF for i in range(head_len - 8))
        # Deterministic per-page pattern so any offset mismatch is immediately caught
        http_data = bytearray(http_len)
        for blk in range(0, http_len, 4096):
            tag = struct.pack("<I", blk)
            http_data[blk:blk + 4096] = (tag * 1024)
        tail_data = bytes((i * 29 + 7) & 0xFF for i in range(tail_len))
        full_blob = head_data + bytes(http_data) + tail_data

        head_file = self.tmp / "head.bin"
        tail_file = self.tmp / "tail.bin"
        head_file.write_bytes(head_data)
        tail_file.write_bytes(tail_data)
        vpath = self.tmp / "virtual.basalt"
        vpath.touch()

        cdn_auth_seen: list[str | None] = []
        gen_counter = [0]
        inject_403 = [True]

        class _CdnHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_HEAD(self) -> None:
                cdn_auth_seen.append(self.headers.get("Authorization"))
                self.send_response(200)
                self.send_header("Content-Length", str(total_len))
                self.end_headers()

            def do_GET(self) -> None:
                cdn_auth_seen.append(self.headers.get("Authorization"))
                if self.path == "/v1" and inject_403[0]:
                    inject_403[0] = False
                    self.send_response(403)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                m_rng = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                if not m_rng:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                a, b = int(m_rng.group(1)), int(m_rng.group(2))
                chunk = full_blob[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{total_len}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

        cdn_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _CdnHandler)
        cdn_port = cdn_srv.server_address[1]

        class _OriginHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_HEAD(self) -> None:
                gen_counter[0] += 1
                ver = "v1" if gen_counter[0] == 1 else "v2"
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{cdn_port}/{ver}")
                self.send_header("Content-Length", "0")
                self.end_headers()

        orig_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OriginHandler)
        orig_port = orig_srv.server_address[1]
        threading.Thread(target=cdn_srv.serve_forever, daemon=True).start()
        threading.Thread(target=orig_srv.serve_forever, daemon=True).start()
        try:
            auth_f = self.tmp / "auth.txt"
            auth_f.write_text("Authorization: Bearer hf_vfile_secret\n", encoding="utf-8")
            # Compact OVERLAY file patching two non-adjacent slices inside the HTTP region
            ov_slice_a = bytes((i * 7 + 3) & 0xFF for i in range(128 * 1024))
            ov_slice_b = bytes((i * 11 + 9) & 0xFF for i in range(64 * 1024))
            ov_off_a = 1500 * 1024  # straddles 1 MiB / 2 MiB boundary + 384 KiB read chunks
            ov_off_b = 5 * 1024 * 1024 + 12345
            ov_file = self.tmp / "overlay.bin"
            ov_file.write_bytes(ov_slice_a + ov_slice_b)
            expected_http = bytearray(http_data)
            expected_http[ov_off_a:ov_off_a + len(ov_slice_a)] = ov_slice_a
            expected_http[ov_off_b:ov_off_b + len(ov_slice_b)] = ov_slice_b

            cfg_f = self.tmp / "vfile.conf"
            cfg_f.write_text(
                "\n".join([
                    f"VPATH {vpath}",
                    f"SIZE {total_len}",
                    "SUBCONNS 2",
                    "PREFETCH 4 1 8",
                    f"MAP 0 {head_len} {head_file}",
                    f"HTTP {head_len} {http_len} http://127.0.0.1:{orig_port}/pack.basalt",
                    f"MAP {head_len + http_len} {tail_len} {tail_file}",
                    f"OVERLAY {head_len + ov_off_b} {len(ov_slice_b)} {len(ov_slice_a)} {ov_file}",
                    f"OVERLAY {head_len + ov_off_a} {len(ov_slice_a)} 0 {ov_file}",
                    f"AUTH_FILE {auth_f}",
                ]) + "\n",
                encoding="utf-8",
            )
            want_http_sha = hashlib.sha256(expected_http).hexdigest()
            want_tail_sha = hashlib.sha256(tail_data).hexdigest()
            probe = f"""
import concurrent.futures, hashlib, os, time
vpath = {str(vpath)!r}
head_len = {head_len}
http_len = {http_len}
tail_len = {tail_len}
fd = os.open(vpath, os.O_RDONLY)
assert os.pread(fd, 8, 0) == b"BASALTMF"

# 1. Multi-threaded ascending reads with block- & overlay-straddling sizes (384 KiB chunks)
out = bytearray(http_len)
step = 384 * 1024
tasks = [(off, min(step, http_len - off)) for off in range(0, http_len, step)]
def rd(item):
    off, ln = item
    data = os.pread(fd, ln, head_len + off)
    assert len(data) == ln, (len(data), ln)
    out[off:off + ln] = data
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for fut in [ex.submit(rd, t) for t in tasks]:
        fut.result()
assert hashlib.sha256(out).hexdigest() == {want_http_sha!r}, "sequential straddling + overlay mismatch"

# 2. Out-of-order demand-miss jump (back to block 0, then forward to last block)
b0 = os.pread(fd, 4096, head_len)
assert b0 == out[:4096], "backward jump mismatch"
blast = os.pread(fd, 8192, head_len + http_len - 8192)
assert blast == out[-8192:], "tail block mismatch"

# 3. Local MAP tail still reads cleanly
tbuf = os.pread(fd, tail_len, head_len + http_len)
assert hashlib.sha256(tbuf).hexdigest() == {want_tail_sha!r}, "tail MAP mismatch"

# 4. Wait >1.5s idle so reaper munmaps the prefetch ring, then verify post-EOF direct read (no speculative re-prefetch!)
time.sleep(2.2)
wake = os.pread(fd, 16384, head_len + 2 * 1024 * 1024)
assert wake == out[2 * 1024 * 1024:2 * 1024 * 1024 + 16384], "post-release direct read mismatch"
time.sleep(1.3)
os.close(fd)
print("PREFETCH_STRESS_OK")
"""
            env = dict(
                os.environ,
                LD_PRELOAD=str(so_path),
                BASALT_VFILE_CONFIG=str(cfg_f),
                BASALT_VFILE_PREFETCH="1",
                BASALT_VFILE_PREFETCH_MIN_BYTES="1",
            )
            r_pf = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=45)
            self.assertEqual(r_pf.returncode, 0, r_pf.stdout + r_pf.stderr)
            self.assertIn("PREFETCH_STRESS_OK", r_pf.stdout)
            self.assertIn("[basalt_vfile] prefetch started:", r_pf.stderr)
            self.assertEqual(r_pf.stderr.count("[basalt_vfile] prefetch released:"), 1, r_pf.stderr)
            self.assertIn("complete=1", r_pf.stderr)
            self.assertGreaterEqual(gen_counter[0], 2, "expected vfile prefetcher to refresh URL after 403")
            self.assertTrue(all(v is None for v in cdn_auth_seen), f"auth leaked to CDN: {cdn_auth_seen}")
        finally:
            orig_srv.shutdown()
            orig_srv.server_close()
            cdn_srv.shutdown()
            cdn_srv.server_close()

    def test_vfile_multi_region_preempt_and_resume(self) -> None:
        if not (sys.platform.startswith("linux") and shutil.which("gcc")):
            return
        import ctypes
        import hashlib
        import http.server
        import threading

        try:
            ctypes.CDLL("libcurl.so.4")
        except OSError:
            return

        so_path = self.tmp / "libbasalt_vfile_mr.so"
        r_cc = subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(self.p.vm_dir / "basalt_vfile.c"), "-o", str(so_path), "-ldl", "-lpthread"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_cc.returncode, 0, r_cc.stderr)

        # Model Mistral 5 Flash access order: vision reads tail 2 MiB of 8 MiB gguf ->
        # experts (6 MiB) preempts gguf -> loader returns to read remaining 6 MiB of gguf.
        head_len = 65536
        exp_len = 6 * 1024 * 1024
        gguf_len = 8 * 1024 * 1024
        total_len = head_len + exp_len + gguf_len
        head_data = b"BASALTMF" + bytes((i * 3) & 0xFF for i in range(head_len - 8))
        exp_data = bytes((i * 7 + 1) & 0xFF for i in range(exp_len))
        gguf_data = bytes((i * 11 + 5) & 0xFF for i in range(gguf_len))
        full_blob = head_data + exp_data + gguf_data

        head_file = self.tmp / "mr_head.bin"
        head_file.write_bytes(head_data)
        vpath = self.tmp / "mr_virtual.basalt"
        vpath.touch()

        class _RangeHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_HEAD(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", str(total_len))
                self.end_headers()

            def do_GET(self) -> None:
                m_rng = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                if not m_rng:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                a, b = int(m_rng.group(1)), int(m_rng.group(2))
                chunk = full_blob[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{total_len}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            cfg_f = self.tmp / "mr_vfile.conf"
            cfg_f.write_text(
                "\n".join([
                    f"VPATH {vpath}",
                    f"SIZE {total_len}",
                    "SUBCONNS 2",
                    "PREFETCH 4 1 6",
                    f"MAP 0 {head_len} {head_file}",
                    f"HTTP {head_len} {exp_len} http://127.0.0.1:{port}/pack.basalt",
                    f"HTTP {head_len + exp_len} {gguf_len} http://127.0.0.1:{port}/pack.basalt",
                ]) + "\n",
                encoding="utf-8",
            )
            want_exp_sha = hashlib.sha256(exp_data).hexdigest()
            want_gguf_sha = hashlib.sha256(gguf_data).hexdigest()
            probe = f"""
import hashlib, os, time
vpath = {str(vpath)!r}
head_len, exp_len, gguf_len = {head_len}, {exp_len}, {gguf_len}
gguf_off = head_len + exp_len
fd = os.open(vpath, os.O_RDONLY)

# 1. Vision reads tail 2 MiB of gguf (25%, touches last block!)
vis = os.pread(fd, 2 * 1024 * 1024, gguf_off + 6 * 1024 * 1024)
assert len(vis) == 2 * 1024 * 1024

# 2. Experts reads full 6 MiB sequentially (must preempt gguf with complete=0!)
exp_parts = [os.pread(fd, 512 * 1024, head_len + off) for off in range(0, exp_len, 512 * 1024)]
assert hashlib.sha256(b"".join(exp_parts)).hexdigest() == {want_exp_sha!r}

# 3. Loader returns to read first 6 MiB of gguf (must RESUME gguf prefetcher!)
g_parts = [os.pread(fd, 512 * 1024, gguf_off + off) for off in range(0, 6 * 1024 * 1024, 512 * 1024)]
assert hashlib.sha256(b"".join(g_parts) + vis).hexdigest() == {want_gguf_sha!r}

# 4. Wait for reaper to release gguf with complete=1, then confirm probe does not resume again
time.sleep(2.2)
assert os.pread(fd, 512 * 1024, gguf_off) == g_parts[0]
time.sleep(1.3)
os.close(fd)
print("MULTI_REGION_RESUME_OK")
"""
            env = dict(
                os.environ,
                LD_PRELOAD=str(so_path),
                BASALT_VFILE_CONFIG=str(cfg_f),
                BASALT_VFILE_PREFETCH="1",
                BASALT_VFILE_PREFETCH_MIN_BYTES="1",
            )
            r = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=45)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("MULTI_REGION_RESUME_OK", r.stdout)
            self.assertIn("complete=0", r.stderr)
            self.assertIn("[basalt_vfile] prefetch resumed:", r.stderr)
            self.assertEqual(r.stderr.count("complete=1"), 2, r.stderr)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_vfile_tail_hedging_beats_slow_chunk(self) -> None:
        if not (sys.platform.startswith("linux") and shutil.which("gcc")):
            return
        import ctypes
        import hashlib
        import http.server
        import threading
        import time

        try:
            ctypes.CDLL("libcurl.so.4")
        except OSError:
            return

        so_path = self.tmp / "libbasalt_vfile_hedge.so"
        r_cc = subprocess.run(
            ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
             str(self.p.vm_dir / "basalt_vfile.c"), "-o", str(so_path), "-ldl", "-lpthread"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(r_cc.returncode, 0, r_cc.stderr)

        head_len = 65536
        http_len = 4 * 1024 * 1024
        total_len = head_len + http_len
        head_data = b"BASALTMF" + bytes((i * 5) & 0xFF for i in range(head_len - 8))
        http_data = bytes((i * 13 + 7) & 0xFF for i in range(http_len))
        full_blob = head_data + http_data
        head_file = self.tmp / "h_head.bin"
        head_file.write_bytes(head_data)
        vpath = self.tmp / "h_virtual.basalt"
        vpath.touch()

        slow_start = head_len + 1024 * 1024
        slow_seen = [0]
        seen_mu = threading.Lock()

        class _SlowFirstHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_HEAD(self) -> None:
                self.send_response(200)
                self.send_header("Content-Length", str(total_len))
                self.end_headers()

            def do_GET(self) -> None:
                m_rng = re.match(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                if not m_rng:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                a, b = int(m_rng.group(1)), int(m_rng.group(2))
                should_stall = False
                if a == slow_start:
                    with seen_mu:
                        slow_seen[0] += 1
                        if slow_seen[0] == 1:
                            should_stall = True
                if should_stall:
                    time.sleep(1.5)
                chunk = full_blob[a:b + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{total_len}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _SlowFirstHandler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            cfg_f = self.tmp / "h_vfile.conf"
            cfg_f.write_text(
                "\n".join([
                    f"VPATH {vpath}",
                    f"SIZE {total_len}",
                    "SUBCONNS 1",
                    "PREFETCH 2 1 4",
                    f"MAP 0 {head_len} {head_file}",
                    f"HTTP {head_len} {http_len} http://127.0.0.1:{port}/pack.basalt",
                ]) + "\n",
                encoding="utf-8",
            )
            want_sha = hashlib.sha256(http_data).hexdigest()
            probe = f"""
import hashlib, os, time
fd = os.open({str(vpath)!r}, os.O_RDONLY)
t0 = time.monotonic()
parts = [os.pread(fd, 1024 * 1024, {head_len} + off) for off in range(0, {http_len}, 1024 * 1024)]
dt = time.monotonic() - t0
assert hashlib.sha256(b"".join(parts)).hexdigest() == {want_sha!r}, "hedged read mismatch"
assert dt < 0.9, f"hedge did not beat 1.5s stall: dt={{dt:.3f}}s"
# Wait past slow primary completion (1.5s) + 1.0s idle reap so release line flushes cleanly
time.sleep(2.8)
os.close(fd)
print(f"HEDGE_OK dt={{dt:.3f}}s")
"""
            env = dict(
                os.environ,
                LD_PRELOAD=str(so_path),
                BASALT_VFILE_CONFIG=str(cfg_f),
                BASALT_VFILE_PREFETCH="1",
                BASALT_VFILE_PREFETCH_MIN_BYTES="1",
                BASALT_VFILE_HEDGE_MS="150",
            )
            r = subprocess.run([sys.executable, "-c", probe], env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("HEDGE_OK", r.stdout)
            self.assertIn("hedged=1/1", r.stderr)
            self.assertIn("max_stall=", r.stderr)
            self.assertIn("complete=1", r.stderr)
            self.assertGreaterEqual(slow_seen[0], 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_boot_sh_hybrid_engram_python_one_liners(self) -> None:
        """Regression: boot.sh ram+hybrid python3 -c helpers must parse cleanly and receive exported RAM_GIB."""
        boot_sh = (self.p.vm_dir / "boot.sh").read_text(encoding="utf-8")
        self.assertIn("export RAM_GIB=", boot_sh)

        # Extract every single-quoted python3 -c '...' snippet in boot.sh and verify syntax + hybrid execution
        snippets = re.findall(r"python3 -c '([^']+)'", boot_sh)
        self.assertGreaterEqual(len(snippets), 6)
        for code in snippets:
            compile(code, "boot.sh", "exec")

        eng_desc_code = next(c for c in snippets if "ENGRAM_HEAD_BYTES" in c)
        est_ram_code = next(c for c in snippets if "RAM_NEEDED_GIB" in c)
        env = dict(
            os.environ,
            ENGRAM_HEAD_BYTES=str(int(107.9 * (1 << 30))),
            ENGRAM_TAIL_BYTES=str(int(42.3 * (1 << 30))),
            RAM_GIB="176.9",
            RAM_NEEDED_GIB="38.2",
            ENGRAM_CACHE_MIB="1024",
        )
        r1 = subprocess.run([sys.executable, "-c", eng_desc_code], env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(r1.stdout.strip(), "107.9GiB-RAM+42.3GiB-SSD(lazy)")

        r2 = subprocess.run([sys.executable, "-c", est_ram_code], env=env, capture_output=True, text=True, timeout=10)
        self.assertEqual(r2.returncode, 0, r2.stderr)
        self.assertAlmostEqual(float(r2.stdout.strip()), 126.2, places=1)


if __name__ == "__main__":
    unittest.main()
