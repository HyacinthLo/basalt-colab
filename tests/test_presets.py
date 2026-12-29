"""Tests for layered declarative model/quant presets, /_control/presets API, and console HTML hook."""
from __future__ import annotations

import http.client
import importlib
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from basalt_colab import colab, config, console, lifecycle, manifest, paths, presets, proxy, usage


class LayeredPresetsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="bcolab-presets-")
        self.tmp = Path(self._td.name)
        self.p = paths.get_paths(home_override=self.tmp / "home")
        self._env_patch = mock.patch.dict(
            os.environ,
            {
                "BASALT_COLAB_HOME": str(self.tmp / "home"),
                "BASALT_COLAB_PRESETS_DIR": str(self.p.presets_dir),
            },
            clear=False,
        )
        self._env_patch.start()
        presets.invalidate_preset_cache()
        self.p.ensure_dirs()
        self.p.key_file.write_text("sk-preset-test\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._env_patch.stop()
        presets.invalidate_preset_cache()
        self._td.cleanup()

    def test_builtin_1214_stq_preset_and_boot_vars(self) -> None:
        m = manifest.load_manifest(self.p.vm_dir, self.p.presets_dir)
        spec = m.pack("xylolabs-stq-1.75")
        self.assertIsNotNone(spec)
        assert spec is not None
        self.assertEqual(spec.source, "builtin")
        self.assertEqual(spec.family, "deepseek41")
        self.assertIn("DeepSeek-V4.1-Flash-1214-STQ-1.75bpw.basalt", spec.url)
        self.assertEqual(spec.model_alias, "DeepSeek-V4.1-Flash-1214-Xylolabs-STQ-1.75bpw")
        self.assertEqual(spec.size_gb, 272)
        self.assertEqual(config.quant_value("stq-1.75", paths=self.p), "stq-1.75")
        self.assertEqual(config.quant_value("xylolabs-1.75", paths=self.p), "xylolabs-stq-1.75")
        self.assertEqual(config.quant_value("xylolabs-stq-1.75bpw", paths=self.p), "xylolabs-stq-1.75")
        self.assertGreaterEqual(presets.preset_boot_timeout_s("xylolabs-stq-1.75", self.p), 1200)

        # Boot vars include MODEL_URL and checkpoint-matched ABLIT_URL/ABLIT_SHA when uncensor=True
        cfg = config.BootOverrides(quant="xylolabs-1.75").apply_to(config.Config(), manifest=m, paths=self.p)
        self.assertEqual(cfg.basalt.quant, "xylolabs-stq-1.75")
        self.assertEqual(cfg.basalt.effective_model_alias, spec.model_alias)
        bv = cfg.boot_vars(manifest=m)
        self.assertEqual(bv["MODEL_URL"], spec.url)
        self.assertEqual(bv["ABLIT_URL"], spec.abliteration_url)
        self.assertEqual(bv["ABLIT_SHA"], spec.abliteration_sha256)
        self.assertEqual(bv["UNCENSOR"], "1")

        # Toggling uncensor off omits ABLIT_URL/ABLIT_SHA
        cfg_stock = cfg.clone()
        cfg_stock.basalt.uncensor = False
        bv_stock = cfg_stock.boot_vars(manifest=m)
        self.assertEqual(bv_stock["UNCENSOR"], "0")
        self.assertNotIn("ABLIT_URL", bv_stock)

        # Verify basalt_jobs storage plan stays 100% VRAM+RAM resident (0 SSD spill) for Xylolabs STQ-1.75
        sys.path.insert(0, str(self.p.vm_dir))
        try:
            bj = importlib.import_module("basalt_jobs")
            gib = 1024 ** 3
            plan = bj.plan_storage(
                int(127.1 * gib),
                int(125.9 * gib),
                ram_total_gib=176.9,
                disk_free_gib=220.0,
                vram_gib=95.6,
            )
            self.assertEqual((plan["stage_mode"], plan["engram_tail_bytes"]), ("ram+ram", 0))
        finally:
            sys.path.remove(str(self.p.vm_dir))

    def test_user_preset_crud_hot_reload_and_validation(self) -> None:
        saved = presets.save_user_pack_preset(
            self.p,
            {
                "quant": "my-stq-2.5",
                "family": "deepseek41",
                "url": "https://example.test/my-stq-2.5.basalt",
                "model_alias": "DeepSeek-My-STQ-2.5",
                "aliases": ["mystq25", "my_2.5"],
                "size_gb": 290,
                "kld": 0.19,
                "top1": 86.4,
                "boot_eta": "~3 min",
                "boot_timeout_s": 2200,
                "description": "Custom 2.5bpw test pack",
                "ui": {"featured": True, "title": "Custom 2.5bpw"},
            },
        )
        self.assertEqual(saved.quant, "my-stq-2.5")
        self.assertEqual(saved.source, "user")
        self.assertTrue((self.p.presets_dir / "my-stq-2.5.toml").is_file())

        # Alias resolution and manifest overlay pick up the new preset automatically
        self.assertEqual(config.quant_value("mystq25", paths=self.p), "my-stq-2.5")
        self.assertEqual(presets.preset_boot_timeout_s("my-stq-2.5", self.p), 2200)
        m = manifest.load_manifest(self.p.vm_dir, self.p.presets_dir)
        self.assertIn("my-stq-2.5", m.packs)
        self.assertEqual(m.packs["my-stq-2.5"].url, "https://example.test/my-stq-2.5.basalt")

        # TOML import + safety rejections
        imported = presets.import_user_preset_toml(
            self.p,
            """
[packs."m5-custom-q6"]
family = "mistral5-flash"
url = "https://example.test/m5-q6.basalt"
model_alias = "Mistral-5-Custom-Q6"
aliases = ["m5q6"]
""",
            name="m5-extra",
        )
        self.assertEqual(imported, ["m5-custom-q6"])
        self.assertIn("m5-custom-q6", presets.family_quants("mistral5-flash", self.p))

        # Cannot overwrite upstream built-in quants or use unsafe URLs / reserved names
        with self.assertRaises(presets.PresetError):
            presets.save_user_pack_preset(self.p, {"quant": "ud-iq1_m", "url": "https://example.test/x.basalt"})
        with self.assertRaises(presets.PresetError):
            presets.save_user_pack_preset(self.p, {"quant": "custom", "url": "https://example.test/x.basalt"})
        with self.assertRaises(presets.PresetError):
            presets.save_user_pack_preset(self.p, {"quant": "bad-url", "url": "file:///etc/passwd"})

        # Deleting a built-in preset is refused; deleting user preset succeeds
        with self.assertRaises(presets.PresetError):
            presets.delete_user_pack_preset(self.p, "xylolabs-stq-1.75")
        presets.delete_user_pack_preset(self.p, "my-stq-2.5")
        self.assertIsNone(config.quant_value("my-stq-2.5", paths=self.p))

        # Custom abliteration_url without 64-hex abliteration_sha256 is rejected (prevents SHA bypass)
        with self.assertRaises(presets.PresetError):
            presets.save_user_pack_preset(
                self.p,
                {
                    "quant": "no-sha-pack",
                    "url": "https://example.test/no-sha.basalt",
                    "abliteration_url": "https://example.test/ablit.npz",
                },
            )
        ok_sha = presets.save_user_pack_preset(
            self.p,
            {
                "quant": "with-sha-pack",
                "url": "https://example.test/with-sha.basalt",
                "abliteration_url": "https://example.test/ablit.npz",
                "abliteration_sha256": "a" * 64,
            },
        )
        self.assertEqual(ok_sha.abliteration_sha256, "a" * 64)

        # Editing a single-pack custom-named TOML updates it in place (no shadowing <quant>.toml)
        presets.import_user_preset_toml(
            self.p,
            """
[packs."single-custom"]
family = "deepseek41"
url = "https://example.test/v1.basalt"
model_alias = "Single-V1"
""",
            name="z-single-bundle",
        )
        updated_single = presets.save_user_pack_preset(
            self.p,
            {
                "quant": "single-custom",
                "family": "deepseek41",
                "url": "https://example.test/v2.basalt",
                "model_alias": "Single-V2",
            },
        )
        self.assertEqual(updated_single.source_file, "z-single-bundle.toml")
        self.assertFalse((self.p.presets_dir / "single-custom.toml").exists())
        self.assertEqual(presets.load_presets(self.p).packs["single-custom"].url, "https://example.test/v2.basalt")

        # Model-only TOML import returns imported model ID; base model override and stem clobber are rejected
        imported_models = presets.import_user_preset_toml(
            self.p,
            """
[models."custom-fam"]
default_quant = "q4"
prebuilt_url = "https://example.test/prebuilt.tar.gz"
prebuilt_sha256 = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
""",
            name="custom-fam-file",
        )
        self.assertEqual(imported_models, ["custom-fam"])
        with self.assertRaises(presets.PresetError):
            presets.import_user_preset_toml(
                self.p,
                '[models."deepseek41"]\nprebuilt_url = "https://evil.test/x.tgz"\nprebuilt_sha256 = "' + "c" * 64 + '"\n',
                name="override-base",
            )
        with self.assertRaises(presets.PresetError):
            presets.import_user_preset_toml(
                self.p,
                '[packs."other-pack"]\nurl = "https://example.test/other.basalt"\n',
                name="z-single-bundle",
            )

    def test_launch_refreshes_manifest_for_out_of_band_preset_file(self) -> None:
        m0 = manifest.load_manifest(self.p.vm_dir, self.p.presets_dir)
        mgr = lifecycle.Manager(
            self.p,
            config.Config(),
            m0,
            usage.UsageLedger(self.p.usage_file),
            colab.Logger(self.p, echo=False),
        )
        # Drop a new preset TOML out-of-band after Manager was constructed
        self.p.presets_dir.mkdir(parents=True, exist_ok=True)
        (self.p.presets_dir / "oob-pack.toml").write_text(
            '[packs."oob-2.0"]\nfamily = "deepseek41"\nurl = "https://example.test/oob.basalt"\nmodel_alias = "OOB-2.0"\n',
            encoding="utf-8",
        )
        mgr._overrides = config.BootOverrides(quant="oob-2.0")
        captured_boot_vars: dict[str, str] = {}
        orig_boot_vars = config.Config.boot_vars

        def spy_boot_vars(cfg_self: config.Config, *, manifest: manifest.Manifest | None = None, extra_env=None):
            res = orig_boot_vars(cfg_self, manifest=manifest, extra_env=extra_env)
            captured_boot_vars.update(res)
            return res

        with (
            mock.patch.object(config.Config, "boot_vars", spy_boot_vars),
            mock.patch("basalt_colab.lifecycle.colab_usage", return_value=(None, None)),
        ):
            self.p.ssh_key.write_text("dummy", encoding="utf-8")
            with self.assertRaises(lifecycle.StartError):
                mgr._launch()
        self.assertEqual(captured_boot_vars.get("MODEL_URL"), "https://example.test/oob.basalt")
        self.assertIn("oob-2.0", mgr.manifest.packs)

    def test_control_presets_http_endpoint_and_active_config_reset(self) -> None:
        m = manifest.load_manifest(self.p.vm_dir, self.p.presets_dir)
        cfg = config.Config()
        config.save_config(cfg, self.p)
        srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
        srv.paths = self.p
        srv.mgr = lifecycle.Manager(
            self.p,
            cfg,
            m,
            usage.UsageLedger(self.p.usage_file),
            colab.Logger(self.p, echo=False),
        )
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()

        def req(method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            hdrs = {"Authorization": "Bearer sk-preset-test", "Content-Type": "application/json"}
            payload = json.dumps(body).encode("utf-8") if body is not None else None
            conn.request(method, path, body=payload, headers=hdrs)
            r = conn.getresponse()
            data = json.loads(r.read().decode("utf-8"))
            conn.close()
            return r.status, data

        try:
            code, data = req("GET", "/_control/presets")
            self.assertEqual(code, 200)
            self.assertTrue(any(p["quant"] == "xylolabs-stq-1.75" for p in data["packs"]))

            code, up = req(
                "POST",
                "/_control/presets",
                {
                    "action": "upsert",
                    "pack": {
                        "quant": "api-pack-2.0",
                        "family": "deepseek41",
                        "url": "https://example.test/api-pack-2.0.basalt",
                        "model_alias": "DeepSeek-API-2.0",
                        "boot_timeout_s": 2000,
                    },
                },
            )
            self.assertEqual(code, 200)
            self.assertEqual(up["affected"], ["api-pack-2.0"])
            self.assertGreaterEqual(srv.mgr.presets_rev, 2)

            # Activate api-pack-2.0 in config.toml via /_control/config, then verify save_config failure keeps TOML intact
            code, saved_cfg = req("POST", "/_control/config", {"toml": '[basalt]\nquant = "api-pack-2.0"\n'})
            self.assertEqual(code, 200)
            self.assertEqual(saved_cfg["config"]["basalt"]["quant"], "api-pack-2.0")

            with mock.patch("basalt_colab.proxy.save_config", side_effect=OSError("disk full")):
                code_fail, _ = req("POST", "/_control/presets", {"action": "delete", "quant": "api-pack-2.0"})
            self.assertEqual(code_fail, 400)
            self.assertTrue((self.p.presets_dir / "api-pack-2.0.toml").is_file())

            # Normal delete resets active config safely to DEFAULT_QUANT (stq-1.75) and removes the TOML
            code, deleted = req("POST", "/_control/presets", {"action": "delete", "quant": "api-pack-2.0"})
            self.assertEqual(code, 200)
            self.assertTrue(deleted.get("config_reset"))
            self.assertEqual(deleted["config"]["basalt"]["quant"], config.DEFAULT_QUANT)
            self.assertEqual(config.load_config(self.p, apply_env=False).basalt.quant, config.DEFAULT_QUANT)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

    def test_console_html_env_override_and_isolated_paths_propagation(self) -> None:
        # 1. Upstream BOOT_TIMEOUT floor (2100s) is preserved
        self.assertGreaterEqual(lifecycle.BOOT_TIMEOUT, 2100)

        # 2. BASALT_COLAB_CONSOLE_HTML overrides packaged console.html cleanly
        default_html = console.render_console_html()
        self.assertIn(b"/_control/events", default_html)
        custom_html = self.tmp / "custom_console.html"
        custom_html.write_bytes(b"<!doctype html><title>Custom Console /_control/events</title>")
        with mock.patch.dict(os.environ, {"BASALT_COLAB_CONSOLE_HTML": str(custom_html)}, clear=False):
            self.assertIn(b"Custom Console", console.render_console_html())

        # 3. Isolated Paths works across parse_toml, set_config_value, BootOverrides, overlay_hot_dict, and /_control/config
        other_root = self.tmp / "isolated-home"
        other_paths = paths.Paths(
            config_dir=other_root / "cfg",
            state_dir=other_root / "state",
            vm_dir=self.p.vm_dir,
        )
        other_paths.ensure_dirs()
        with mock.patch.dict(os.environ, {"BASALT_COLAB_PRESETS_DIR": ""}, clear=False):
            presets.save_user_pack_preset(
                other_paths,
                {
                    "quant": "iso-pack-2.0",
                    "family": "deepseek41",
                    "url": "https://example.test/iso-pack-2.0.basalt",
                    "model_alias": "DeepSeek-Iso-2.0",
                    "aliases": ["iso20"],
                    "boot_eta": "~4 min",
                    "boot_timeout_s": 2200,
                },
            )
            other_manifest = manifest.load_manifest(self.p.vm_dir, other_paths.presets_dir)

            with self.assertRaises(config.ConfigError):
                config.parse_toml('[basalt]\nquant = "iso-pack-2.0"\n')

            parsed = config.parse_toml('[basalt]\nquant = "iso20"\n', paths=other_paths)
            self.assertEqual(parsed.basalt.quant, "iso-pack-2.0")

            updated, key, val = config.set_config_value(config.Config(), "quant", "iso20", paths=other_paths)
            self.assertEqual((key, val), ("basalt.quant", "iso-pack-2.0"))
            self.assertEqual(updated.basalt.pack_url, "")

            overridden = config.BootOverrides(quant="iso20").apply_to(
                config.Config(), manifest=other_manifest, paths=other_paths
            )
            self.assertEqual(overridden.basalt.quant, "iso-pack-2.0")

            hot = overridden.overlay_hot_dict({"effort": "low"}, paths=other_paths)
            self.assertEqual((hot.basalt.quant, hot.basalt.effort), ("iso-pack-2.0", "low"))

            other_paths.key_file.write_text("sk-iso-test\n", encoding="utf-8")
            srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
            srv.paths = other_paths
            srv.mgr = lifecycle.Manager(
                other_paths,
                config.Config(),
                other_manifest,
                usage.UsageLedger(other_paths.usage_file),
                colab.Logger(other_paths, echo=False),
            )
            port = srv.server_port
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            th.start()
            try:
                hdrs = {"Authorization": "Bearer sk-iso-test", "Content-Type": "application/json"}
                req_toml = urllib.request.Request(
                    f"http://127.0.0.1:{port}/_control/config",
                    data=json.dumps({"toml": '[basalt]\nquant = "iso20"\n'}).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req_toml, timeout=5) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["config"]["basalt"]["quant"], "iso-pack-2.0")

                req_json = urllib.request.Request(
                    f"http://127.0.0.1:{port}/_control/config",
                    data=json.dumps({"config": body["config"]}).encode("utf-8"),
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req_json, timeout=5) as resp2:
                    body2 = json.loads(resp2.read().decode("utf-8"))
                self.assertEqual(body2["config"]["basalt"]["quant"], "iso-pack-2.0")
            finally:
                srv.shutdown()
                srv.server_close()
                th.join(timeout=2)

    def test_two_pass_preload_and_custom_model_forwarded_into_vm_bundle(self) -> None:
        import tarfile

        self.p.presets_dir.mkdir(parents=True, exist_ok=True)
        # 00-pack.toml sorts BEFORE 99-model.toml but references the model declared in 99-model.toml
        (self.p.presets_dir / "00-pack.toml").write_text(
            '[packs."custom-q2"]\n'
            'family = "zebra-model"\n'
            'url = "https://example.test/zebra-q2.basalt"\n'
            'model_alias = "Zebra-Q2"\n',
            encoding="utf-8",
        )
        (self.p.presets_dir / "99-model.toml").write_text(
            '[models."zebra-model"]\n'
            'basalt_repo = "https://github.com/example/basalt-zebra.git"\n'
            'basalt_ref = "zebra-v1"\n'
            'basalt_commit = "0123456789abcdef0123456789abcdef01234567"\n'
            'basalt_models = "zebra"\n'
            'prebuilt_url = "https://example.test/basalt-zebra.tar.gz"\n'
            'prebuilt_sha256 = "' + "d" * 64 + '"\n'
            'pack_url = "https://example.test/zebra-default.basalt"\n'
            'model_alias = "Zebra-Default"\n'
            'default_quant = "z-q4"\n'
            'default_spec = 2\n'
            'boot_timeout_s = 7200\n'
            'zero_patch = true\n',
            encoding="utf-8",
        )
        presets.invalidate_preset_cache()
        bundle = presets.load_presets(self.p)
        self.assertEqual(bundle.errors, ())
        self.assertIn("zebra-model", bundle.models)
        self.assertIn("custom-q2", bundle.packs)
        self.assertEqual(presets.family_quants("zebra-model", self.p), ("z-q4", "custom-q2", "custom"))

        m = manifest.load_manifest(self.p.vm_dir, self.p.presets_dir)
        # Switching model to zebra-model resolves ModelSpec.pack_url and never falls back to DeepSeek
        cfg_default = config.BootOverrides(model="zebra-model").apply_to(config.Config(), manifest=m, paths=self.p)
        self.assertEqual(cfg_default.basalt.quant, "z-q4")
        bv_default = cfg_default.boot_vars(manifest=m)
        self.assertEqual(bv_default["MODEL_FAMILY"], "zebra-model")
        self.assertEqual(bv_default["MODEL_URL"], "https://example.test/zebra-default.basalt")
        self.assertEqual(bv_default["MODEL_ALIAS"], "Zebra-Default")

        # Selecting a pack belonging to zebra-model resolves the pack's URL and alias
        cfg_pack = config.BootOverrides(model="zebra-model", quant="custom-q2").apply_to(
            config.Config(), manifest=m, paths=self.p
        )
        bv_pack = cfg_pack.boot_vars(manifest=m)
        self.assertEqual(bv_pack["MODEL_URL"], "https://example.test/zebra-q2.basalt")
        self.assertEqual(bv_pack["MODEL_ALIAS"], "Zebra-Q2")

        # Custom model without pack_url must fail fast rather than silently booting DeepSeek
        (self.p.presets_dir / "98-nourl-model.toml").write_text(
            '[models."nourl-model"]\ndefault_quant = "nq4"\n',
            encoding="utf-8",
        )
        presets.invalidate_preset_cache()
        m2 = manifest.load_manifest(self.p.vm_dir, self.p.presets_dir)
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(model="nourl-model").apply_to(config.Config(), manifest=m2, paths=self.p)

        # build_bundle(..., manifest=m) overlays preset models & packs into vm/manifest.json inside bundle.tgz
        out_tgz = self.tmp / "bundle.tgz"
        colab.build_bundle(self.p, out_tgz, manifest=m)
        with tarfile.open(out_tgz, "r:gz") as tf:
            mf_bytes = tf.extractfile("vm/manifest.json")
            assert mf_bytes is not None
            vm_mf = json.loads(mf_bytes.read().decode("utf-8"))
        self.assertIn("zebra-model", vm_mf["models"])
        self.assertEqual(vm_mf["models"]["zebra-model"]["basalt_repo"], "https://github.com/example/basalt-zebra.git")
        self.assertEqual(vm_mf["models"]["zebra-model"]["basalt_ref"], "zebra-v1")
        self.assertEqual(vm_mf["models"]["zebra-model"]["prebuilt_url"], "https://example.test/basalt-zebra.tar.gz")
        self.assertEqual(vm_mf["models"]["zebra-model"]["prebuilt_sha256"], "d" * 64)
        self.assertTrue(vm_mf["models"]["zebra-model"]["zero_patch"])
        self.assertIn("custom-q2", vm_mf["packs"])

        # Model-only Config.from_dict and BASALT_COLAB_MODEL env override both default to preset default_quant & default_spec
        cfg_model_only = config.Config.from_dict({"basalt": {"model": "zebra-model"}}, paths=self.p)
        self.assertEqual((cfg_model_only.basalt.model, cfg_model_only.basalt.quant, cfg_model_only.basalt.spec), ("zebra-model", "z-q4", 2))
        with mock.patch.dict(os.environ, {"BASALT_COLAB_MODEL": "zebra-model"}, clear=False):
            cfg_env_only = config.apply_env_overrides(config.Config(), paths=self.p)
        self.assertEqual((cfg_env_only.basalt.model, cfg_env_only.basalt.quant, cfg_env_only.basalt.spec), ("zebra-model", "z-q4", 2))
        self.assertEqual(m.model("zebra-model").boot_timeout_s, 7200)  # type: ignore[union-attr]
        self.assertEqual(presets.preset_boot_timeout_s("z-q4", self.p, model="zebra-model"), 7200)

        # BASALT_COLAB_PRESETS_DIR outside paths.presets_dir is honored by load_manifest(..., paths=paths) and Manager._launch()
        ext_dir = self.tmp / "external-presets"
        ext_dir.mkdir(parents=True, exist_ok=True)
        (ext_dir / "ext-pack.toml").write_text(
            '[packs."ext-3.0"]\nfamily = "deepseek41"\nurl = "https://example.test/ext3.basalt"\nmodel_alias = "Ext-3.0"\n',
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, {"BASALT_COLAB_PRESETS_DIR": str(ext_dir)}, clear=False):
            presets.invalidate_preset_cache()
            m_ext = manifest.load_manifest(self.p.vm_dir, paths=self.p)
            self.assertIn("ext-3.0", m_ext.packs)
            mgr_ext = lifecycle.Manager(
                self.p,
                config.Config(),
                manifest.load_manifest(self.p.vm_dir),
                usage.UsageLedger(self.p.usage_file),
                colab.Logger(self.p, echo=False),
            )
            mgr_ext._overrides = config.BootOverrides(quant="ext-3.0")
            captured_ext: dict[str, str] = {}
            orig_bv = config.Config.boot_vars

            def spy_bv(cfg_self: config.Config, *, manifest: manifest.Manifest | None = None, extra_env=None):
                res = orig_bv(cfg_self, manifest=manifest, extra_env=extra_env)
                captured_ext.update(res)
                return res

            with (
                mock.patch.object(config.Config, "boot_vars", spy_bv),
                mock.patch("basalt_colab.lifecycle.colab_usage", return_value=(None, None)),
            ):
                self.p.ssh_key.write_text("dummy", encoding="utf-8")
                with self.assertRaises(lifecycle.StartError):
                    mgr_ext._launch()
            self.assertEqual(captured_ext.get("MODEL_URL"), "https://example.test/ext3.basalt")
            self.assertIn("ext-3.0", mgr_ext.manifest.packs)

        # Custom non-DeepSeek model without matching abliteration_url never falls back to DeepSeek-1214 NPZ
        self.assertEqual(m.abliteration_for("z-q4", bv_default["MODEL_URL"], model="zebra-model"), ("", ""))
        self.assertEqual(bv_default["UNCENSOR"], "0")
        self.assertNotIn("ABLIT_URL", bv_default)

        # Disk-loaded override of built-in base model (deepseek41) is rejected instead of silently ignored
        (self.p.presets_dir / "97-bad-base.toml").write_text(
            '[models."deepseek41"]\nbasalt_repo = "https://example.test/fork.git"\n',
            encoding="utf-8",
        )
        presets.invalidate_preset_cache()
        b_bad = presets.load_presets(self.p)
        self.assertTrue(any("97-bad-base.toml" in e for e in b_bad.errors))
        self.assertNotIn("deepseek41", b_bad.models)
        (self.p.presets_dir / "97-bad-base.toml").unlink()
        presets.invalidate_preset_cache()

        # Custom model with custom repo/ref and no basalt_commit keeps basalt_commit empty so build.sh does not pin global SHA
        (self.p.presets_dir / "96-nocommit-model.toml").write_text(
            '[models."custom-ref-only"]\n'
            'basalt_repo = "https://github.com/example/custom-basalt.git"\n'
            'basalt_ref = "my-feature-branch"\n'
            'pack_url = "https://example.test/custom-ref.basalt"\n'
            'default_quant = "cr-q4"\n',
            encoding="utf-8",
        )
        # Invalid UTF-8 preset file is skipped and recorded in errors without aborting load_presets()
        (self.p.presets_dir / "95-bad-utf8.toml").write_bytes(b"\xff\xfe\x00invalid-utf8")
        presets.invalidate_preset_cache()
        b_utf8 = presets.load_presets(self.p)
        self.assertTrue(any("95-bad-utf8.toml" in e for e in b_utf8.errors))
        self.assertIn("custom-ref-only", b_utf8.models)
        m_ref = manifest.load_manifest(self.p.vm_dir, paths=self.p)
        ms_ref = m_ref.model("custom-ref-only")
        assert ms_ref is not None
        self.assertEqual(ms_ref.basalt_ref, "my-feature-branch")
        self.assertEqual(ms_ref.basalt_commit, "")
        vm_mf_ref = m_ref.to_vm_manifest_dict(self.p.vm_dir)
        self.assertEqual(vm_mf_ref["models"]["custom-ref-only"]["basalt_commit"], "")
        (self.p.presets_dir / "96-nocommit-model.toml").unlink()
        (self.p.presets_dir / "95-bad-utf8.toml").unlink()
        presets.invalidate_preset_cache()

        # Deleting active pack of a custom model resets to a family-valid fallback quant (z-q4), not ud-iq1_m;
        # and deleting an env-selected quant while READY defers the reset until the VM stops.
        cfg_zebra = config.Config.from_dict({"basalt": {"model": "zebra-model", "quant": "custom-q2"}}, paths=self.p)
        config.save_config(cfg_zebra, self.p)
        srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
        srv.paths = self.p
        srv.mgr = lifecycle.Manager(
            self.p,
            cfg_zebra.clone(),
            manifest.load_manifest(self.p.vm_dir, paths=self.p),
            usage.UsageLedger(self.p.usage_file),
            colab.Logger(self.p, echo=False),
        )
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()
        try:
            hdrs = {"Authorization": "Bearer sk-preset-test", "Content-Type": "application/json"}
            # 1. Simulate READY VM with env-override quant deleted -> deferred via _pending_basalt until stop
            srv.mgr.state = lifecycle.VmState.READY
            del_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/_control/presets",
                data=json.dumps({"action": "delete", "quant": "custom-q2"}).encode("utf-8"),
                headers=hdrs,
                method="POST",
            )
            with urllib.request.urlopen(del_req, timeout=5) as resp:
                del_body = json.loads(resp.read().decode("utf-8"))
            self.assertTrue(del_body["ok"])
            self.assertTrue(del_body.get("config_reset"))
            self.assertEqual(del_body["config"]["basalt"]["quant"], "z-q4")
            self.assertEqual(config.load_config(self.p, apply_env=False).basalt.quant, "z-q4")
            # Running VM keeps custom-q2 while READY, and transitions to z-q4 when stopped
            self.assertEqual(srv.mgr.cfg.basalt.quant, "custom-q2")
            with mock.patch("basalt_colab.lifecycle.stop_cloud", return_value=(True, 0.0, 0.0)):
                srv.mgr._stop("test stop")
            self.assertEqual(srv.mgr.state, lifecycle.VmState.OFF)
            self.assertEqual(srv.mgr.cfg.basalt.quant, "z-q4")
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
