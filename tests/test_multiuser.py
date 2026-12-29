"""Multi-user concurrency, single-flight lifecycle, and config optimistic locking tests."""
from __future__ import annotations

import http.client
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from basalt_colab.config import Config, save_config
from basalt_colab.lifecycle import Manager, VmState
from basalt_colab.manifest import load_manifest
from basalt_colab.paths import Paths
from basalt_colab.proxy import Handler, ProxyServer
from basalt_colab.usage import UsageLedger


class MultiUserConcurrencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.paths = Paths(config_dir=base / "cfg", state_dir=base / "state", vm_dir=Path("basalt_colab/vm").resolve())
        self.paths.ensure_dirs()
        self.api_key = "multiuser-test-key"
        self.paths.key_file.write_text(self.api_key, encoding="utf-8")
        self.cfg = Config()
        save_config(self.cfg, self.paths)
        self.manifest = load_manifest(self.paths.vm_dir)

        class _SilentLogger:
            def log(self, _msg: str, echo: bool = True) -> None:
                pass

        self.srv = ProxyServer(("127.0.0.1", 0), Handler)
        self.srv.paths = self.paths
        self.srv.mgr = Manager(
            self.paths,
            self.cfg,
            self.manifest,
            UsageLedger(self.paths.usage_file),
            _SilentLogger(),  # type: ignore[arg-type]
        )
        self.port = self.srv.server_port
        self.thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.mgr.closing = True
        with self.srv.mgr.cond:
            self.srv.mgr._bump()
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2)
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None) -> tuple[int, str]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        return resp.status, raw

    def test_if_off_prevents_duplicate_start_atomically(self) -> None:
        mgr = self.srv.mgr
        with mgr.cond:
            mgr.state = VmState.STARTING

        code, raw = self._req("POST", "/_control/up", {"if_off": True})
        self.assertEqual(code, 200)
        self.assertIn("ALREADY_ACTIVE starting", raw)

        # Atomic concurrent acquire(if_off=True) from OFF: exactly one begins, the other gets ALREADY_ACTIVE
        started_calls = 0
        orig_begin = mgr._begin

        def fake_begin(new: bool, explicit: bool = False) -> None:
            nonlocal started_calls
            started_calls += 1
            mgr.attempt += 1
            mgr.state = VmState.STARTING

            def finish() -> None:
                time.sleep(0.05)
                with mgr.cond:
                    mgr.state = VmState.READY
                    mgr.tunnel_ok = True
                    mgr._bump()

            threading.Thread(target=finish, daemon=True).start()

        with mgr.cond:
            mgr.state = VmState.OFF
        mgr._begin = fake_begin  # type: ignore[method-assign]
        try:
            barrier = threading.Barrier(2)
            results: list[str | None] = [None, None]

            def worker(idx: int) -> None:
                barrier.wait()
                results[idx] = mgr.acquire(explicit=True, if_off=True)
                if results[idx] is None:
                    mgr.leave(served=0)

            t1 = threading.Thread(target=worker, args=(0,))
            t2 = threading.Thread(target=worker, args=(1,))
            t1.start()
            t2.start()
            t1.join(timeout=3)
            t2.join(timeout=3)
            self.assertEqual(started_calls, 1)
            self.assertEqual(results.count(None), 1)
            rejected = [r for r in results if r is not None]
            self.assertEqual(rejected, ["ALREADY_ACTIVE starting"])
        finally:
            mgr._begin = orig_begin  # type: ignore[method-assign]

    def test_concurrent_restart_is_single_flight(self) -> None:
        mgr = self.srv.mgr
        self.assertTrue(mgr.try_begin_restart())
        self.assertFalse(mgr.try_begin_restart())
        try:
            code, raw = self._req("POST", "/_control/restart", {})
            self.assertEqual(code, 200)
            self.assertIn("ALREADY_RESTARTING", raw)

            # Non-if_off POST /_control/up must also respect active restarting state
            code_up, raw_up = self._req("POST", "/_control/up", {})
            self.assertEqual(code_up, 200)
            self.assertIn("ALREADY_RESTARTING", raw_up)
            self.assertEqual(mgr.acquire(explicit=True, if_off=False), "ALREADY_RESTARTING")
        finally:
            mgr.end_restart()
        self.assertFalse(mgr.restarting)

        # Restart reloading a cold basalt.* edit made directly on disk must still bump config_rev
        rev_before = mgr.config_rev
        edited = self.cfg.clone()
        edited.basalt.max_context = 131072
        save_config(edited, self.paths)
        orig_acquire = mgr.acquire
        mgr.acquire = lambda *a, **kw: "mocked-boot-stop"  # type: ignore[method-assign]
        try:
            code_r, raw_r = self._req("POST", "/_control/restart", {})
            self.assertEqual(code_r, 200)
            self.assertIn("FAILED mocked-boot-stop", raw_r)
        finally:
            mgr.acquire = orig_acquire  # type: ignore[method-assign]
        self.assertEqual(mgr.cfg.basalt.max_context, 131072)
        self.assertEqual(mgr.config_rev, rev_before + 1)

    def test_config_optimistic_locking_409_and_force(self) -> None:
        code, raw0 = self._req("GET", "/_control/config")
        self.assertEqual(code, 200)
        d0 = json.loads(raw0)
        rev0 = d0["config_rev"]
        self.assertEqual(rev0, 1)

        cfg_a = d0["config"]
        cfg_a["basalt"]["effort"] = "max"
        code, raw_a = self._req("POST", "/_control/config", {"config": cfg_a, "expected_rev": rev0})
        self.assertEqual(code, 200)
        da = json.loads(raw_a)
        self.assertEqual(da["config_rev"], 2)

        # Second client tries to save with stale expected_rev=1 -> 409 Conflict
        cfg_b = json.loads(raw0)["config"]
        cfg_b["basalt"]["effort"] = "low"
        code, raw_b = self._req("POST", "/_control/config", {"config": cfg_b, "expected_rev": rev0})
        self.assertEqual(code, 409)
        db = json.loads(raw_b)
        self.assertEqual(db["error"]["type"], "conflict_error")
        self.assertEqual(db["config_rev"], 2)
        self.assertEqual(db["config"]["basalt"]["effort"], "max")

        # Force overwrite succeeds and bumps to rev 3
        code, raw_f = self._req("POST", "/_control/config", {"config": cfg_b, "expected_rev": rev0, "force": True})
        self.assertEqual(code, 200)
        df = json.loads(raw_f)
        self.assertEqual(df["config_rev"], 3)
        self.assertEqual(df["config"]["basalt"]["effort"], "low")

        # Concurrent POST /_control/config with identical expected_rev=3: exactly one wins (200), one gets 409
        barrier = threading.Barrier(2)
        codes: list[int] = [0, 0]

        def save_worker(idx: int, effort_val: str) -> None:
            c = json.loads(raw_f)["config"]
            c["basalt"]["effort"] = effort_val
            barrier.wait()
            status_code, _ = self._req("POST", "/_control/config", {"config": c, "expected_rev": 3})
            codes[idx] = status_code

        t1 = threading.Thread(target=save_worker, args=(0, "high"))
        t2 = threading.Thread(target=save_worker, args=(1, "max"))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)
        self.assertEqual(sorted(codes), [200, 409])

        # Reload bumps config_rev and status exposes config_rev + restarting
        code_rel, raw_rel = self._req("POST", "/_control/reload", {"effort": "high"})
        self.assertEqual(code_rel, 200)
        self.assertGreater(json.loads(raw_rel)["config_rev"], 3)
        _, st_raw = self._req("GET", "/_control/status")
        st = json.loads(st_raw)
        self.assertIn("config_rev", st)
        self.assertIn("restarting", st)

    def test_external_disk_edit_triggers_409_and_corrupt_config_returns_structured_400(self) -> None:
        code, raw0 = self._req("GET", "/_control/config")
        self.assertEqual(code, 200)
        d0 = json.loads(raw0)
        rev0 = d0["config_rev"]

        # Simulate out-of-band CLI/editor edit to config.toml
        ext_cfg = self.cfg.clone()
        ext_cfg.basalt.effort = "low"
        save_config(ext_cfg, self.paths)

        # Stale browser save with rev0 must receive 409 Conflict instead of silently overwriting disk edit
        stale_cfg = d0["config"]
        stale_cfg["basalt"]["effort"] = "max"
        code_c, raw_c = self._req("POST", "/_control/config", {"config": stale_cfg, "expected_rev": rev0})
        self.assertEqual(code_c, 409)
        dc = json.loads(raw_c)
        self.assertEqual(dc["error"]["type"], "conflict_error")
        self.assertGreater(dc["config_rev"], rev0)
        self.assertEqual(dc["config"]["basalt"]["effort"], "low")

        # Corrupt config.toml on disk -> GET /_control/config returns structured 400 with raw TOML & config_rev
        self.paths.config_file.write_text("[basalt\nbroken = true\n", encoding="utf-8")
        code_bad, raw_bad = self._req("GET", "/_control/config")
        self.assertEqual(code_bad, 400)
        dbad = json.loads(raw_bad)
        self.assertEqual(dbad["error"]["type"], "config_error")
        self.assertIn("[basalt", dbad["toml"])
        self.assertGreater(dbad["config_rev"], dc["config_rev"])

        # Saving repaired TOML with the revision returned by the 400 error succeeds
        code_fix, raw_fix = self._req(
            "POST",
            "/_control/config",
            {"toml": '[basalt]\neffort = "high"\n', "expected_rev": dbad["config_rev"]},
        )
        self.assertEqual(code_fix, 200)
        dfix = json.loads(raw_fix)
        self.assertEqual(dfix["config"]["basalt"]["effort"], "high")


if __name__ == "__main__":
    unittest.main()
