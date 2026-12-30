"""Cross-platform in-process tests for multi-user config locking, single-flight restart, atomic if_off, and cold-diff invariants."""
from __future__ import annotations

import http.client
import io
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basalt_colab import cli, colab, config, lifecycle, manifest, paths, proxy, usage  # noqa: E402


class MultiUserControlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="bcolab-mu-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.p = paths.get_paths(home_override=self.tmp, vm_override=ROOT / "basalt_colab" / "vm")
        self.p.ensure_dirs()
        self.api_key = "sk-ds41-" + "m" * 48
        self.p.key_file.write_text(self.api_key + "\n", encoding="utf-8")
        self.cfg = config.Config()
        config.save_config(self.cfg, self.p)
        self.manifest = manifest.load_manifest(self.p.vm_dir)
        self.logger = colab.Logger(self.p, echo=False)
        self.ledger = usage.UsageLedger(self.p.usage_file)
        self.mgr = lifecycle.Manager(self.p, self.cfg, self.manifest, self.ledger, self.logger)

        self.srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
        self.srv.paths = self.p
        self.srv.mgr = self.mgr
        self.port = self.srv.server_port
        self.thread = threading.Thread(target=self.srv.serve_forever, args=(0.05,), daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)

    def _stop_server(self) -> None:
        self.mgr.closing = True
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=3)

    def _req(self, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any] | str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        hdrs = {"Authorization": "Bearer " + self.api_key}
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body=raw, headers=hdrs)
            resp = conn.getresponse()
            data = resp.read().decode("utf-8", "replace")
            ctype = resp.getheader("Content-Type", "")
            if "application/json" in ctype:
                return resp.status, json.loads(data)
            return resp.status, data
        finally:
            conn.close()

    def test_config_rev_optimistic_locking_409_and_force(self) -> None:
        st, d0 = self._req("GET", "/_control/config")
        self.assertEqual(st, 200)
        assert isinstance(d0, dict)
        rev1 = d0["config_rev"]
        self.assertEqual(rev1, 1)

        # Tab A saves with expected_rev=1 -> 200, rev bumps to 2
        cfg_a = dict(d0["config"])
        cfg_a["colab"] = dict(cfg_a["colab"], idle_min=22.0)
        st_a, da = self._req("POST", "/_control/config", {"config": cfg_a, "expected_rev": rev1})
        self.assertEqual(st_a, 200)
        assert isinstance(da, dict)
        self.assertEqual(da["config_rev"], 2)

        # Tab B saves stale expected_rev=1 -> 409 Conflict, disk stays at Tab A's value (22.0)
        cfg_b = dict(d0["config"])
        cfg_b["colab"] = dict(cfg_b["colab"], idle_min=33.0)
        st_b, db = self._req("POST", "/_control/config", {"config": cfg_b, "expected_rev": rev1})
        self.assertEqual(st_b, 409)
        assert isinstance(db, dict)
        self.assertEqual(db["config_rev"], 2)
        self.assertEqual(db["config"]["colab"]["idle_min"], 22.0)
        self.assertEqual(config.load_config(self.p, apply_env=False).colab.idle_min, 22.0)

        # Tab B retries with force=True -> 200, rev bumps to 3, disk updated
        st_f, df = self._req("POST", "/_control/config", {"config": cfg_b, "expected_rev": rev1, "force": True})
        self.assertEqual(st_f, 200)
        assert isinstance(df, dict)
        self.assertEqual(df["config_rev"], 3)
        self.assertEqual(config.load_config(self.p, apply_env=False).colab.idle_min, 33.0)

    def test_external_disk_edit_syncs_config_rev_and_reload_does_not_falsely_bump(self) -> None:
        st0, s0 = self._req("GET", "/_control/status")
        self.assertEqual(st0, 200)
        assert isinstance(s0, dict)
        rev0 = s0["config_rev"]

        # Hot overlay via /_control/reload without touching config.toml must NOT falsely bump config_rev
        st_r, dr = self._req("POST", "/_control/reload", {"colab": {"idle_min": 19.0}})
        self.assertEqual(st_r, 200)
        assert isinstance(dr, dict)
        self.assertEqual(dr["config_rev"], rev0)
        self.assertEqual(self.mgr.cfg.colab.idle_min, 19.0)

        # External disk edit is detected by status() via sync_config_rev()
        ext = config.load_config(self.p, apply_env=False)
        ext.colab.idle_min = 44.0
        config.save_config(ext, self.p)
        st1, s1 = self._req("GET", "/_control/status")
        self.assertEqual(st1, 200)
        assert isinstance(s1, dict)
        self.assertGreater(s1["config_rev"], rev0)

    def test_corrupt_config_400_and_recovery(self) -> None:
        self.p.config_file.write_text("[basalt\nbroken = !!!\n", encoding="utf-8")
        st, d = self._req("GET", "/_control/config")
        self.assertEqual(st, 400)
        assert isinstance(d, dict)
        self.assertIn("broken = !!!", d["toml"])
        self.assertIn("error", d)
        self.assertIn("meta", d)
        self.assertIsInstance(d["config_rev"], int)

        # Saving valid TOML recovers cleanly
        good_toml = config.dump_toml(config.Config())
        st2, d2 = self._req("POST", "/_control/config", {"toml": good_toml, "expected_rev": d["config_rev"]})
        self.assertEqual(st2, 200)
        assert isinstance(d2, dict)
        self.assertGreater(d2["config_rev"], d["config_rev"])

    def test_pending_cold_fields_and_revert_invariant(self) -> None:
        # Simulate an active READY VM
        with self.mgr.cond:
            self.mgr.state = lifecycle.VmState.READY
            self.mgr.tunnel_ok = True

        st, d0 = self._req("GET", "/_control/config")
        self.assertEqual(st, 200)
        assert isinstance(d0, dict)

        # 1. Cold change while READY sets pending_cold_fields + restart_required
        cfg1 = dict(d0["config"])
        cfg1["basalt"] = dict(cfg1["basalt"], max_context=65536)
        st1, r1 = self._req("POST", "/_control/config", {"config": cfg1, "expected_rev": d0["config_rev"]})
        self.assertEqual(st1, 200)
        assert isinstance(r1, dict)
        self.assertTrue(r1["restart_required"])
        self.assertEqual(r1["cold_changed"], ["basalt.max_context"])

        _, s1 = self._req("GET", "/_control/status")
        assert isinstance(s1, dict)
        self.assertTrue(s1["config_restart_required"])
        self.assertEqual(s1["pending_cold_fields"], ["basalt.max_context"])

        # 2. Subsequent hot-only save reports restart_required=False for this save, while status() keeps pending_cold_fields
        cfg2 = dict(r1["config"])
        cfg2["colab"] = dict(cfg2["colab"], idle_min=25.0)
        st2, r2 = self._req("POST", "/_control/config", {"config": cfg2, "expected_rev": r1["config_rev"]})
        self.assertEqual(st2, 200)
        assert isinstance(r2, dict)
        self.assertFalse(r2["restart_required"])
        self.assertEqual(r2["cold_changed"], [])
        _, s2 = self._req("GET", "/_control/status")
        assert isinstance(s2, dict)
        self.assertTrue(s2["config_restart_required"])
        self.assertEqual(s2["pending_cold_fields"], ["basalt.max_context"])

        # 3. Reverting max_context back to running VM clears _pending_basalt AND pending_cold_fields
        cfg3 = dict(r2["config"])
        cfg3["basalt"] = dict(cfg3["basalt"], max_context=self.mgr.cfg.basalt.max_context)
        st3, r3 = self._req("POST", "/_control/config", {"config": cfg3, "expected_rev": r2["config_rev"]})
        self.assertEqual(st3, 200)
        assert isinstance(r3, dict)
        self.assertIsNone(self.mgr._pending_basalt)

        _, s3 = self._req("GET", "/_control/status")
        assert isinstance(s3, dict)
        self.assertFalse(s3["config_restart_required"])
        self.assertEqual(s3["pending_cold_fields"], [])

        # 4. Env override affects _pending_cold_fields (invalidates cache on env change)
        old_ctx = os.environ.get("BASALT_COLAB_MAX_CONTEXT")
        try:
            os.environ["BASALT_COLAB_MAX_CONTEXT"] = "65536"
            _, s4 = self._req("GET", "/_control/status")
            assert isinstance(s4, dict)
            self.assertTrue(s4["config_restart_required"])
            self.assertEqual(s4["pending_cold_fields"], ["basalt.max_context"])
        finally:
            if old_ctx is None:
                os.environ.pop("BASALT_COLAB_MAX_CONTEXT", None)
            else:
                os.environ["BASALT_COLAB_MAX_CONTEXT"] = old_ctx

    def test_single_flight_restart_and_atomic_if_off_and_redaction(self) -> None:
        # 1. Atomic if_off when READY returns ALREADY_ACTIVE immediately
        with self.mgr.cond:
            self.mgr.state = lifecycle.VmState.READY
            self.mgr.tunnel_ok = True
        st_up, body_up = self._req("POST", "/_control/up", {"if_off": True})
        self.assertEqual(st_up, 200)
        self.assertIn("ALREADY_ACTIVE ready", str(body_up))

        # 2. Single-flight restart: block first restart inside wait_off, send second restart & up(if_off=True)
        in_restart = threading.Event()
        release_restart = threading.Event()

        def fake_request_stop(reason: str, only_idle: bool = False) -> None:
            with self.mgr.cond:
                self.mgr.state = lifecycle.VmState.OFF
                self.mgr.tunnel_ok = False
                self.mgr._bump()

        def fake_wait_off(*args: Any, **kwargs: Any) -> bool:
            in_restart.set()
            release_restart.wait(timeout=5)
            return False

        orig_acquire = self.mgr.acquire

        def fake_acquire(*args: Any, **kwargs: Any) -> str | None:
            if not kwargs.get("from_restart"):
                return orig_acquire(*args, **kwargs)
            return f"bad proxy https://u:pass123@h.test/p?token=tok999 key={self.api_key}"

        results: dict[str, str] = {}
        with (
            mock.patch.object(self.mgr, "request_stop", side_effect=fake_request_stop),
            mock.patch.object(self.mgr, "wait_off", side_effect=fake_wait_off),
            mock.patch.object(self.mgr, "acquire", side_effect=fake_acquire),
        ):
            t1 = threading.Thread(
                target=lambda: results.setdefault("r1", str(self._req("POST", "/_control/restart", {})[1])),
                daemon=True,
            )
            t1.start()
            self.assertTrue(in_restart.wait(timeout=3), "first restart did not enter wait_off")

            # Status reports restarting=True
            _, st_mid = self._req("GET", "/_control/status")
            assert isinstance(st_mid, dict)
            self.assertTrue(st_mid["restarting"])

            # Concurrent second restart immediately gets ALREADY_RESTARTING
            _, r2 = self._req("POST", "/_control/restart", {})
            self.assertIn("ALREADY_RESTARTING", str(r2))

            # Concurrent up(if_off=True) also gets ALREADY_RESTARTING
            _, r_up = self._req("POST", "/_control/up", {"if_off": True})
            self.assertIn("ALREADY_RESTARTING", str(r_up))

            release_restart.set()
            t1.join(timeout=5)

        # First restart finishes, releases single-flight lock, and redacts secrets in FAILED output
        self.assertFalse(self.mgr.restarting)
        self.assertIn("FAILED ", results["r1"])
        self.assertNotIn(self.api_key, results["r1"])
        self.assertNotIn("pass123", results["r1"])
        self.assertNotIn("tok999", results["r1"])

    def test_cli_cmd_up_handles_already_active_and_already_restarting(self) -> None:
        class _FakeResp:
            def __init__(self, lines: list[bytes]) -> None:
                self.status = 200
                self._lines = lines

            def __iter__(self) -> Any:
                return iter(self._lines)

        class _FakeConn:
            def close(self) -> None:
                pass

        for wire_line, expected_substr in (
            (b"ALREADY_ACTIVE ready\n", "already ready"),
            (b"ALREADY_RESTARTING\n", "restart is already in progress"),
        ):
            buf = io.StringIO()
            with (
                mock.patch("basalt_colab.cli.ensure_setup", return_value=100.0),
                mock.patch("basalt_colab.cli.serve_running", return_value={"port": self.port}),
                mock.patch("basalt_colab.cli.control_call", return_value=(_FakeConn(), _FakeResp([wire_line]))),
                mock.patch("sys.stdout", buf),
            ):
                with self.assertRaises(SystemExit) as cm:
                    cli.cmd_up(self.p, self.cfg, self.manifest, detach=True, do_notify=False)
            self.assertIn(expected_substr, str(cm.exception).lower())


if __name__ == "__main__":
    unittest.main()
