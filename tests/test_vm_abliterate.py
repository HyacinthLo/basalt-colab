"""Unit tests for DS4.1 & Mistral 5 Flash in-place abliteration (abliterate_basalt.py + abliterate.c)."""
from __future__ import annotations

import importlib
import json
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basalt_colab import paths  # noqa: E402


class VmAbliterateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="bcolab-ablit-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.p = paths.get_paths(home_override=self.tmp, vm_override=ROOT / "basalt_colab" / "vm")
        self.p.ensure_dirs()

    def test_ds41_abliterate_plan_and_v3_header_parse(self) -> None:
        sys.path.insert(0, str(self.p.vm_dir))
        try:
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

            hdr_v3 = bytearray(hdr)
            struct.pack_into("<8sIIQBB", hdr_v3, 0, b"BASALTMF", 3, len(sections), file_bytes, 0, 0)
            fb_ab_v3, secs_ab_v3 = ab.parse_basalt_header(bytes(hdr_v3))
            self.assertEqual((fb_ab_v3, set(secs_ab_v3)), (file_bytes, {s[0] for s in sections}))

            hdr_v3_multi = bytearray(hdr_v3)
            struct.pack_into("<8sIIQBB", hdr_v3_multi, 0, b"BASALTMF", 3, len(sections), file_bytes, 0, 1)
            with self.assertRaises(ValueError):
                ab.parse_basalt_header(bytes(hdr_v3_multi))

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

    def test_mistral5_abliteration_bf16_mxfp8_and_split_vfile(self) -> None:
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

                # Verify compact --meta-file + --overlay-manifest mode matches tail.bin bit-for-bit
                meta_only_p = self.tmp / "m5_meta.bin"
                meta_only_p.write_bytes(meta_bytes)
                ov_p = self.tmp / "m5_overlay.bin"
                ov_buf = bytearray()
                ov_entries = []
                for name, _tid, _, _ in t_defs:
                    info = tensors_meta[name]
                    off_i = int(info["offset"])  # type: ignore[arg-type]
                    nb_i = int(info["bytes"])  # type: ignore[arg-type]
                    foff = (len(ov_buf) + 63) & ~63
                    ov_buf.extend(b"\x00" * (foff - len(ov_buf)))
                    ov_buf.extend(gguf_buf[off_i:off_i + nb_i])
                    ov_entries.append({"name": name, "abs_off": gguf_off + off_i, "bytes": nb_i, "file_off": foff})
                ov_p.write_bytes(ov_buf)
                ov_manifest_p = self.tmp / "m5_overlay_manifest.json"
                ov_manifest_p.write_text(
                    json.dumps({"data_file": str(ov_p), "entries": ov_entries}), encoding="utf-8"
                )
                r_ov = subprocess.run(
                    [sys.executable, str(self.p.vm_dir / "abliterate_basalt.py"),
                     str(self.tmp / "virtual.basalt"), str(npz_p), str(ab_bin),
                     "--header-file", str(head_p), "--meta-file", str(meta_only_p),
                     "--meta-base-offset", str(meta_off), "--overlay-manifest", str(ov_manifest_p),
                     "--scale", "1.0"],
                    capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(r_ov.returncode, 0, r_ov.stderr + r_ov.stdout)
                self.assertIn("abliterate done: 5 tensors", r_ov.stdout)
                ov_after = ov_p.read_bytes()
                for e in ov_entries:
                    off_i = int(e["abs_off"]) - gguf_off  # type: ignore[arg-type]
                    nb_i = int(e["bytes"])  # type: ignore[arg-type]
                    foff = int(e["file_off"])  # type: ignore[arg-type]
                    self.assertEqual(ov_after[foff:foff + nb_i], tail_after[off_i:off_i + nb_i], f"overlay mismatch on {e['name']}")
        finally:
            sys.path.remove(str(self.p.vm_dir))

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


if __name__ == "__main__":
    unittest.main()
