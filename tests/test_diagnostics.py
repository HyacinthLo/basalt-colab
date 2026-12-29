"""Unit and Manager/HTTP tests for native structured diagnostics, 412 probe, and pending cold diff."""
from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

from basalt_colab import config, diagnostics, lifecycle, manifest, proxy
from basalt_colab.colab import Logger
from basalt_colab.paths import Paths
from basalt_colab.usage import UsageLedger

VM_DIR = Path(__file__).resolve().parent.parent / "basalt_colab" / "vm"


class TestNativeDiagnostics(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="bcolab-diag-")
        self.tmp = Path(self._td.name)
        self.p = Paths(config_dir=self.tmp / "cfg", state_dir=self.tmp / "state", vm_dir=VM_DIR)
        self.p.ensure_dirs()
        self.p.key_file.write_text("sk-ds41-diagtest\n", encoding="utf-8")
        self.man = manifest.load_manifest(VM_DIR, self.p.presets_dir)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_classify_error_disambiguates_precondition_redaction_and_vm_subkinds(self) -> None:
        # 1. Slow server hold (>=25s) + Precondition -> regional_stockout + retry_with_wait when wait_gpu=False
        t_stock = diagnostics.BootTrace(
            attempt=1,
            channel="mcp",
            alloc_backend="auto",
            wait_gpu=False,
            wait_gpu_min=120,
            balance_cu=894.37,
        )
        for dt in (35.0, 36.0, 37.0, 38.0):
            t_stock.record_alloc_failure(channel="mcp", elapsed_s=dt, kind="capacity", brief="Precondition check failed.")
        info = diagnostics.classify_error(
            "no G4 GPU from Colab MCP (none free, or plan has no compute units): Precondition check failed.",
            t_stock,
        )
        self.assertEqual(info["kind"], "regional_stockout")
        self.assertEqual(info["recovery_action"], "retry_with_wait")
        self.assertEqual(info["attempts"], 4)
        self.assertAlmostEqual(info["balance_cu"], 894.37, places=2)

        # Same stockout with wait_gpu=True -> no retry_with_wait button
        info_waited = diagnostics.classify_error(
            "no G4 GPU from Colab MCP: Precondition check failed.",
            t_stock,
            wait_gpu=True,
        )
        self.assertEqual(info_waited["kind"], "regional_stockout")
        self.assertEqual(info_waited["recovery_action"], "")

        # 2. Fast reject (<10s) with 0 active sessions -> precondition_fast_reject
        t_fast = diagnostics.BootTrace(
            attempt=2,
            channel="mcp",
            wait_gpu=False,
            active_sessions=[],
            active_sessions_checked=True,
        )
        t_fast.record_alloc_failure(channel="mcp", elapsed_s=1.1, kind="capacity", brief="Precondition check failed.")
        info_fast = diagnostics.classify_error(
            "no G4 GPU from Colab MCP: Precondition check failed.",
            t_fast,
        )
        self.assertEqual(info_fast["kind"], "precondition_fast_reject")
        self.assertTrue(info_fast["active_sessions_checked"])

        # 3. Active sessions present -> concurrency_conflict
        t_conc = diagnostics.BootTrace(
            attempt=3,
            channel="mcp",
            active_sessions=["other-session"],
            active_sessions_checked=True,
        )
        t_conc.record_alloc_failure(channel="mcp", elapsed_s=1.5, kind="capacity", brief="Precondition check failed.")
        info_conc = diagnostics.classify_error(
            "no G4 GPU from Colab MCP: Precondition check failed.",
            t_conc,
        )
        self.assertEqual(info_conc["kind"], "concurrency_conflict")
        self.assertEqual(info_conc["active_sessions"], ["other-session"])

        # 4. MCP unavailable in strict mcp mode suggests switching to auto
        info_mcp = diagnostics.classify_error(
            "MCP allocation unavailable: quota project not found",
            diagnostics.BootTrace(alloc_backend="mcp"),
        )
        self.assertEqual(info_mcp["kind"], "mcp_unavailable")
        self.assertEqual(info_mcp["recovery_action"], "switch_alloc_auto")

        # 5. Redaction runs BEFORE truncation so creds crossing index 240 cannot leak prefixes,
        # and also strips single-token authority URIs (vless UUID / http token) + sensitive VLESS query params
        pad = "x" * 225
        info_redacted = diagnostics.classify_error(
            f"{pad} http://alice:supersecret@proxy.test:8080 Bearer tok_12345 sk-ds41-diagtest",
            diagnostics.BootTrace(),
            paths=self.p,
        )
        self.assertNotIn("supersecret", info_redacted["raw"])
        self.assertNotIn("alice", info_redacted["raw"])
        self.assertNotIn("tok_12345", info_redacted["raw"])
        self.assertNotIn("sk-ds41-diagtest", info_redacted["raw"])

        vless_redacted = diagnostics.redact_error(
            "connect failed: vless://b831381d-6324-4d53-ad4f-8cda48b30811@198.51.100.42:443?pbk=MyPubKey&sid=deadbeef&spx=%2Fsec http://solo_tok@p.test:8080"
        )
        self.assertNotIn("b831381d-6324-4d53-ad4f-8cda48b30811", vless_redacted)
        self.assertNotIn("MyPubKey", vless_redacted)
        self.assertNotIn("deadbeef", vless_redacted)
        self.assertNotIn("%2Fsec", vless_redacted)
        self.assertNotIn("solo_tok", vless_redacted)
        self.assertIn("vless://***@198.51.100.42:443", vless_redacted)
        self.assertIn("http://***@p.test:8080", vless_redacted)

        # 6. Durations like `412s` / `503ms` must NOT false-match HTTP 412 / 503
        info_dur = diagnostics.classify_error("bundle upload failed: elapsed 412s (503ms retry)", diagnostics.BootTrace())
        self.assertEqual(info_dur["kind"], "unknown")

        # 7. VM subkind guards: `answer_room` != `oom`, `"state died"` != `"state D"` (`disk_stall`)
        info_room = diagnostics.classify_error("boot failed on VM: 10s invalid answer_room value", diagnostics.BootTrace())
        self.assertEqual((info_room["kind"], info_room["vm_subkind"]), ("vm_boot_failed", "engine"))

        info_died = diagnostics.classify_error("boot failed on VM: 40s worker state died unexpectedly", diagnostics.BootTrace())
        self.assertEqual(info_died["vm_subkind"], "engine")

        info_oom = diagnostics.classify_error("boot failed on VM: 150s OOM killer invoked", diagnostics.BootTrace())
        self.assertEqual(info_oom["vm_subkind"], "oom")

        info_stall = diagnostics.classify_error(
            "boot failed on VM: 200s basalt serve: error: stall report __iomap_dio_rw",
            diagnostics.BootTrace(),
        )
        self.assertEqual(info_stall["vm_subkind"], "disk_stall")

    def test_should_probe_fast_precondition_guards(self) -> None:
        # VM timestamp 412s must NOT trigger fast probe
        t_vm = diagnostics.BootTrace(attempt=1)
        self.assertFalse(diagnostics.should_probe_fast_precondition("boot failed on VM: 412s engine died", t_vm))

        # Slow hold (>=25s) must NOT trigger fast probe
        t_slow = diagnostics.BootTrace(attempt=1)
        t_slow.record_alloc_failure(channel="mcp", elapsed_s=35.0, kind="capacity", brief="Precondition check failed.")
        self.assertFalse(
            diagnostics.should_probe_fast_precondition("no G4 GPU from Colab MCP: Precondition check failed.", t_slow)
        )

        # Fast precondition reject (<25s) with unchecked sessions triggers probe
        t_fast = diagnostics.BootTrace(attempt=1)
        t_fast.record_alloc_failure(channel="mcp", elapsed_s=1.2, kind="capacity", brief="Precondition check failed.")
        self.assertTrue(
            diagnostics.should_probe_fast_precondition("no G4 GPU from Colab MCP: Precondition check failed.", t_fast)
        )

    def test_manager_native_trace_fast_probe_isolation_and_alloc_diag(self) -> None:
        cfg = config.Config()
        config.save_config(cfg, self.p)
        mgr = lifecycle.Manager(self.p, cfg, self.man, UsageLedger(self.p.usage_file), Logger(self.p, echo=False))

        # Simulate pre-alloc STARTING state with live retry trace -> alloc_diag populated, last_error_info is None
        with mgr.cond:
            mgr.attempt = 1
            mgr.state = lifecycle.VmState.STARTING
            mgr.steps = []
            mgr._trace = diagnostics.BootTrace(attempt=1, channel="mcp", balance_cu=180.5)
            mgr._trace.record_alloc_failure(
                channel="mcp", elapsed_s=34.5, kind="capacity", brief="Precondition check failed."
            )
        st_starting = mgr.status()
        self.assertIsNotNone(st_starting["alloc_diag"])
        self.assertEqual(st_starting["alloc_diag"]["last_kind"], "regional_stockout")
        self.assertEqual(st_starting["alloc_diag"]["attempts_failed"], 1)
        self.assertIsNone(st_starting["last_error_info"])

        # Simulate attempt-scoped fast 412 background probe: matching attempt updates trace; stale attempt is ignored!
        with mgr.cond:
            mgr.state = lifecycle.VmState.OFF
            mgr.attempt = 2
            mgr._trace = diagnostics.BootTrace(attempt=2, channel="mcp", wait_gpu=False)
            mgr._trace.record_alloc_failure(
                channel="mcp", elapsed_s=1.1, kind="capacity", brief="Precondition check failed."
            )
            mgr.fail_msg = "no G4 GPU from Colab MCP: Precondition check failed."

        # Stale probe for attempt=1 must NOT touch attempt=2 trace
        with mock.patch("basalt_colab.lifecycle.list_colab_sessions", return_value=(0, {"stale-sess"}, set())):
            mgr._run_fast_precondition_probe(attempt=1)
        self.assertFalse(mgr._trace.active_sessions_checked)
        self.assertEqual(mgr._trace.active_sessions, [])

        # Matching probe for attempt=2 populates concurrency_conflict cleanly
        with mock.patch("basalt_colab.lifecycle.list_colab_sessions", return_value=(0, {"active-gpu"}, set())):
            mgr._run_fast_precondition_probe(attempt=2)
        st_off = mgr.status()
        self.assertEqual(st_off["last_error_info"]["kind"], "concurrency_conflict")
        self.assertEqual(st_off["last_error_info"]["active_sessions"], ["active-gpu"])

        # Inline 412 check during CLI allocation also records pre-existing orphan runtimes
        cfg_cli = config.Config()
        cfg_cli.colab.alloc_backend = "cli"
        mgr_cli = lifecycle.Manager(self.p, cfg_cli, self.man, UsageLedger(self.p.usage_file), Logger(self.p, echo=False))
        self.p.ssh_key.write_text("dummy", encoding="utf-8")
        with (
            mock.patch("basalt_colab.lifecycle.colab_usage", return_value=(100.0, 12.35)),
            mock.patch("basalt_colab.lifecycle.spawn_watchdog", return_value=None),
            mock.patch("basalt_colab.lifecycle.colab_run", return_value=(1, "HTTP 412 Precondition failed")),
            mock.patch("basalt_colab.lifecycle.list_colab_sessions", return_value=(0, set(), {"m-s-orphan1"})),
            mock.patch.object(mgr_cli, "_sleep_cancelable", side_effect=lifecycle.StartError("start cancelled (test)")),
        ):
            with self.assertRaises(lifecycle.StartError):
                mgr_cli._launch(baseline_orphans={"m-s-orphan1"})
        self.assertTrue(mgr_cli._trace.active_sessions_checked)
        self.assertEqual(mgr_cli._trace.active_sessions, ["[?] m-s-orphan1"])
        info_orphan = diagnostics.classify_error(
            "no G4 GPU from Colab: HTTP 412 Precondition failed", mgr_cli._trace
        )
        self.assertEqual(info_orphan["kind"], "concurrency_conflict")

    def test_pending_cold_fields_and_http_redaction(self) -> None:
        running_cfg = config.Config()
        disk_cfg = config.Config()
        config.save_config(disk_cfg, self.p)
        self.assertEqual(diagnostics.compute_pending_cold_fields(self.p, running_cfg, "ready", config_rev=1), [])

        disk_cfg.basalt.max_running = 2
        config.save_config(disk_cfg, self.p)
        cold = diagnostics.compute_pending_cold_fields(self.p, running_cfg, "ready", config_rev=2)
        self.assertIn("basalt.max_running", cold)
        self.assertEqual(diagnostics.compute_pending_cold_fields(self.p, running_cfg, "off", config_rev=2), [])

        # HTTP /_control/up redacts credentials in FAILED line and /_control/status exposes config_restart_required
        srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
        srv.paths = self.p
        srv.mgr = lifecycle.Manager(
            self.p, running_cfg, self.man, UsageLedger(self.p.usage_file), Logger(self.p, echo=False)
        )
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        th.start()
        try:
            hdrs = {"Authorization": "Bearer sk-ds41-diagtest", "Content-Type": "application/json"}
            with srv.mgr.cond:
                srv.mgr.state = lifecycle.VmState.READY
                srv.mgr.tunnel_ok = True
                srv.mgr.config_rev = 2
            req_st = urllib.request.Request(f"http://127.0.0.1:{port}/_control/status", headers=hdrs)
            with urllib.request.urlopen(req_st, timeout=5) as r:
                st = json.loads(r.read().decode("utf-8"))
            self.assertTrue(st["config_restart_required"])
            self.assertIn("basalt.max_running", st["pending_cold_fields"])

            with srv.mgr.cond:
                srv.mgr.state = lifecycle.VmState.OFF
                srv.mgr.tunnel_ok = False
            orig_acq = srv.mgr.acquire
            srv.mgr.acquire = lambda *a, **kw: "failed via http://u:topsecret@proxy.test:8080 sk-ds41-diagtest"  # type: ignore[method-assign]
            try:
                req_up = urllib.request.Request(
                    f"http://127.0.0.1:{port}/_control/up",
                    data=b"{}",
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req_up, timeout=5) as r2:
                    up_txt = r2.read().decode("utf-8")
            finally:
                srv.mgr.acquire = orig_acq  # type: ignore[method-assign]
            self.assertIn("FAILED ", up_txt)
            self.assertNotIn("topsecret", up_txt)
            self.assertNotIn("sk-ds41-diagtest", up_txt)
            self.assertIn("***:***@", up_txt)

            # /_control/logs redacts URL credentials and sensitive VLESS query params too
            self.p.log_file.write_text(
                "line: vless://uuid-abc@1.2.3.4:443?pbk=LogSecretPbk&sid=beef sk-ds41-diagtest\n",
                encoding="utf-8",
            )
            req_logs = urllib.request.Request(f"http://127.0.0.1:{port}/_control/logs?vm=0", headers=hdrs)
            with urllib.request.urlopen(req_logs, timeout=5) as r_logs:
                logs_d = json.loads(r_logs.read().decode("utf-8"))
            self.assertNotIn("uuid-abc", logs_d["local"])
            self.assertNotIn("LogSecretPbk", logs_d["local"])
            self.assertNotIn("sk-ds41-diagtest", logs_d["local"])
            self.assertIn("vless://***@1.2.3.4:443", logs_d["local"])
        finally:
            srv.mgr.closing = True
            with srv.mgr.cond:
                srv.mgr._bump()
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)
            time.sleep(0.01)


if __name__ == "__main__":
    unittest.main()
