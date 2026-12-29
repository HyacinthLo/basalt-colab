"""Unit tests for pure in-memory failure attribution and pre-allocation diagnostics."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from basalt_colab import colab, config, diagnostics, lifecycle, manifest, paths, proxy, usage  # noqa: E402
from basalt_colab.diagnostics import (  # noqa: E402
    FAST_REJECT_THRESHOLD_S,
    SERVER_HOLD_THRESHOLD_S,
    BootTrace,
    build_alloc_diag,
    classify_error,
    should_probe_fast_precondition,
)


class DiagnosticsTests(unittest.TestCase):
    def test_boot_trace_snapshot_redaction_and_caps(self) -> None:
        tr = BootTrace(attempt=1, alloc_backend="auto", wait_gpu=False, wait_gpu_min=0.0)
        # Secret crossing index 240 must be redacted BEFORE clipping so no prefix leaks
        prefix = "x" * 230
        tr.record_alloc_failure(
            channel="mcp",
            elapsed_s=33.44,
            kind="capacity",
            brief=f"{prefix} https://u:topsecret@host.test/x?token=tok123 sk-live-secret-key",
            api_key="sk-live-secret-key",
        )
        self.assertEqual(tr.channel, "mcp")
        self.assertEqual(tr.alloc_attempts, 1)
        self.assertEqual(tr.last_attempt_s, 33.4)
        self.assertEqual(tr.avg_attempt_s, 33.4)
        self.assertLessEqual(len(tr.last_attempt_brief), 240)
        self.assertNotIn("topsecret", tr.last_attempt_brief)
        self.assertNotIn("tok123", tr.last_attempt_brief)
        self.assertNotIn("sk-live-secret-key", tr.last_attempt_brief)

        # Durations cap at 32 entries
        for i in range(40):
            tr.record_alloc_failure(channel="mcp", elapsed_s=float(i), kind="capacity", brief="503")
        self.assertEqual(tr.alloc_attempts, 41)
        self.assertEqual(len(tr.attempt_durations_s), 32)
        self.assertEqual(tr.last_attempt_s, 39.0)

        # VM error lines dedupe, cap at 5, and redact
        for i in range(7):
            tr.record_vm_error(f"line {i} Bearer secret_tok_{i}", api_key="sk-k")
            tr.record_vm_error(f"line {i} Bearer secret_tok_{i}", api_key="sk-k")
        self.assertEqual(len(tr.vm_error_lines), 5)
        self.assertTrue(all("secret_tok_" not in ln for ln in tr.vm_error_lines))

        # Snapshot is isolated from subsequent mutations
        snap = tr.snapshot()
        tr.active_sessions.append("other-sess")
        tr.vm_error_lines.append("extra")
        self.assertEqual(snap.active_sessions, [])
        self.assertEqual(len(snap.vm_error_lines), 5)

    def test_classify_error_matrix(self) -> None:
        # 1. Slow server hold (>=25s) on 412 -> regional_stockout + retry_with_wait when wait_gpu=False
        tr_hold = BootTrace(attempt=1, channel="mcp", wait_gpu=False)
        tr_hold.record_alloc_failure(channel="mcp", elapsed_s=SERVER_HOLD_THRESHOLD_S + 6.0, kind="capacity", brief="FAILED_PRECONDITION")
        info = classify_error(
            "no G4 GPU from Colab MCP (none free, or plan has no compute units): HTTP 412 FAILED_PRECONDITION",
            tr_hold,
        )
        self.assertEqual(info["kind"], "regional_stockout")
        self.assertEqual(info["channel"], "mcp")
        self.assertEqual(info["recovery_action"], "retry_with_wait")
        self.assertEqual(info["attempts"], 1)

        # Same slow hold when wait_gpu already enabled -> no redundant retry_with_wait CTA
        info_w = classify_error(
            "no G4 GPU from Colab MCP: HTTP 412 FAILED_PRECONDITION",
            tr_hold,
            wait_gpu=True,
        )
        self.assertEqual(info_w["kind"], "regional_stockout")
        self.assertEqual(info_w["recovery_action"], "")

        # 2. Active sessions beat timing -> concurrency_conflict
        tr_conc = BootTrace(attempt=1, channel="mcp", active_sessions=["other-g4"], active_sessions_checked=True)
        tr_conc.record_alloc_failure(channel="mcp", elapsed_s=2.0, kind="capacity", brief="HTTP 412")
        info_c = classify_error("no G4 GPU from Colab MCP: HTTP 412 FAILED_PRECONDITION", tr_conc)
        self.assertEqual(info_c["kind"], "concurrency_conflict")
        self.assertEqual(info_c["active_sessions"], ["other-g4"])
        self.assertTrue(info_c["active_sessions_checked"])

        # 3. Fast reject (<10s) with 412 and no active sessions -> precondition_fast_reject
        tr_fast = BootTrace(attempt=1, channel="cli", active_sessions_checked=True)
        tr_fast.record_alloc_failure(channel="cli", elapsed_s=FAST_REJECT_THRESHOLD_S - 6.0, kind="precondition", brief="HTTP 412")
        info_f = classify_error("no G4 GPU from Colab: HTTP 412 Precondition check failed", tr_fast)
        self.assertEqual(info_f["kind"], "precondition_fast_reject")
        self.assertEqual(info_f["recovery_action"], "")

        # 4. Mid duration (10..25s) 412 -> precondition_unknown with retry_with_wait
        tr_mid = BootTrace(attempt=1, channel="cli", wait_gpu=False)
        tr_mid.record_alloc_failure(channel="cli", elapsed_s=15.0, kind="precondition", brief="HTTP 412")
        info_m = classify_error("no G4 GPU from Colab: HTTP 412", tr_mid)
        self.assertEqual(info_m["kind"], "precondition_unknown")
        self.assertEqual(info_m["recovery_action"], "retry_with_wait")

        # 5. HTTP 503 -> regional_stockout
        info_503 = classify_error("no G4 GPU from Colab: HTTP 503 UNAVAILABLE", BootTrace(channel="cli", wait_gpu=False))
        self.assertEqual(info_503["kind"], "regional_stockout")
        self.assertEqual(info_503["recovery_action"], "retry_with_wait")

        # 6. Rate limit / deadline / auth / low_balance / orphan / takeover / mcp_unavailable / cancelled / timeout / tunnel
        self.assertEqual(classify_error("no G4 GPU from Colab MCP: RESOURCE_EXHAUSTED")["kind"], "rate_limit")
        self.assertEqual(classify_error("no G4 GPU from Colab MCP: DEADLINE_EXCEEDED")["kind"], "deadline")
        self.assertEqual(classify_error("the Colab CLI cannot read your balance (login expired?)")["kind"], "auth")
        self.assertEqual(classify_error("Colab balance 2.00 compute units is below min_balance 5")["kind"], "low_balance")
        self.assertEqual(classify_error("unmanaged orphan runtime [?] m-s-abc")["kind"], "orphan_runtime")
        self.assertEqual(classify_error("colab CLI takeover check failed after MCP allocation (rc=1)")["kind"], "cli_takeover_failed")
        self.assertEqual(classify_error("start cancelled (down)")["kind"], "cancelled")
        self.assertEqual(classify_error("boot did not finish in 35 min")["kind"], "boot_timeout")
        self.assertEqual(classify_error("tunnel kept failing or the VM disappeared during boot")["kind"], "tunnel_lost")
        self.assertEqual(classify_error("stop in progress")["kind"], "stop_in_progress")

        mcp_unavail = classify_error("MCP allocation unavailable: no quota project", alloc_backend="mcp")
        self.assertEqual((mcp_unavail["kind"], mcp_unavail["recovery_action"]), ("mcp_unavailable", "switch_alloc_auto"))
        mcp_unavail_auto = classify_error("MCP allocation unavailable: no quota project", alloc_backend="auto")
        self.assertEqual((mcp_unavail_auto["kind"], mcp_unavail_auto["recovery_action"]), ("mcp_unavailable", ""))

        # 7. Boundary safety: durations like "412s" or hex IDs containing "503" must NOT false-trigger
        self.assertEqual(classify_error("unexpected failure after 412s on job ab503cd")["kind"], "unknown")

    def test_vm_boot_failed_subkinds_use_basalt_cpp_cuda_signals(self) -> None:
        cases = [
            ("boot failed on VM: 12s [PATCH FAIL] abliteration sha mismatch", [], "patch"),
            ("boot failed on VM: 45s GUARD stall report state D __iomap_dio_rw", [], "disk_stall"),
            ("boot failed on VM: 30s FAILED", ["29s write failed: No space left on device"], "disk_full"),
            ("boot failed on VM: 60s engine died", ["59s Out of memory: Killed process basalt"], "oom"),
            ("boot failed on VM: 10s PLAN ERROR pack exceeds zero-ssd-expert limit", [], "plan"),
            ("boot failed on VM: 25s FAILED stage_flash download engram error", [], "download"),
            ("boot failed on VM: 80s FAILED cmake / nvcc ninja build failed", [], "build"),
            ("boot failed on VM: 90s basalt server died unexpectedly", [], "engine"),
        ]
        for err, lines, want_sub in cases:
            tr = BootTrace(attempt=1, vm_error_lines=lines)
            info = classify_error(err, tr)
            self.assertEqual((info["kind"], info["vm_subkind"]), ("vm_boot_failed", want_sub), err)

    def test_should_probe_fast_precondition_and_build_alloc_diag(self) -> None:
        tr_fast = BootTrace(attempt=1, channel="mcp")
        tr_fast.record_alloc_failure(channel="mcp", elapsed_s=3.2, kind="capacity", brief="HTTP 412 FAILED_PRECONDITION")
        self.assertTrue(should_probe_fast_precondition("no G4 GPU from Colab MCP: HTTP 412 FAILED_PRECONDITION", tr_fast))

        # Already checked -> no duplicate probe
        tr_fast.active_sessions_checked = True
        self.assertFalse(should_probe_fast_precondition("no G4 GPU from Colab MCP: HTTP 412 FAILED_PRECONDITION", tr_fast))

        # Slow hold -> no probe (server held for regional stockout)
        tr_slow = BootTrace(attempt=1, channel="mcp")
        tr_slow.record_alloc_failure(channel="mcp", elapsed_s=31.0, kind="capacity", brief="HTTP 412 FAILED_PRECONDITION")
        self.assertFalse(should_probe_fast_precondition("no G4 GPU from Colab MCP: HTTP 412 FAILED_PRECONDITION", tr_slow))

        # Non-precondition errors guarded even if "412" appears in message
        tr_other = BootTrace(attempt=1, channel="cli")
        tr_other.record_alloc_failure(channel="cli", elapsed_s=1.0, kind="precondition", brief="412")
        self.assertFalse(should_probe_fast_precondition("boot failed on VM: 412 FAILED", tr_other))
        self.assertFalse(should_probe_fast_precondition("start cancelled (412)", tr_other))

        # Live alloc_diag classification
        self.assertEqual(build_alloc_diag(tr_slow)["last_kind"], "regional_stockout")
        tr_fast_diag = BootTrace(attempt=1, channel="cli")
        tr_fast_diag.record_alloc_failure(channel="cli", elapsed_s=2.1, kind="precondition", brief="HTTP 412")
        self.assertEqual(build_alloc_diag(tr_fast_diag)["last_kind"], "precondition_fast_reject")
        tr_fast_diag.active_sessions = ["busy-vm"]
        self.assertEqual(build_alloc_diag(tr_fast_diag)["last_kind"], "concurrency_conflict")

        tr_rl = BootTrace(attempt=1, channel="mcp")
        tr_rl.record_alloc_failure(channel="mcp", elapsed_s=0.8, kind="rate_limit", brief="HTTP 429")
        self.assertEqual(build_alloc_diag(tr_rl)["last_kind"], "rate_limit")

    def test_async_fast_precondition_probe_respects_closing_and_attempt(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="bcolab-diag-"))
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        p = paths.get_paths(home_override=tmp, vm_override=ROOT / "basalt_colab" / "vm")
        p.ensure_dirs()
        p.key_file.write_text("sk-ds41-" + "d" * 48 + "\n", encoding="utf-8")
        cfg = config.Config()
        m = manifest.load_manifest(p.vm_dir)
        mgr = lifecycle.Manager(p, cfg, m, usage.UsageLedger(p.usage_file), colab.Logger(p, echo=False))
        mgr._trace = BootTrace(attempt=2, channel="mcp")

        with mock.patch("basalt_colab.lifecycle.list_colab_sessions", return_value=(0, {"other-sess"}, {"m-s-orphan"})):
            mgr._run_fast_precondition_probe(attempt=2)
        self.assertTrue(mgr._trace.active_sessions_checked)
        self.assertEqual(mgr._trace.active_sessions, ["other-sess", "[?] m-s-orphan"])

        # Mismatched attempt or closing manager must NOT overwrite newer trace
        mgr._trace = BootTrace(attempt=3, channel="mcp")
        with mock.patch("basalt_colab.lifecycle.list_colab_sessions", return_value=(0, {"stale"}, set())):
            mgr._run_fast_precondition_probe(attempt=2)
            self.assertFalse(mgr._trace.active_sessions_checked)
            mgr.closing = True
            mgr._run_fast_precondition_probe(attempt=3)
            self.assertFalse(mgr._trace.active_sessions_checked)

        # Ensure diagnostics module exposes no global mutable cache
        self.assertFalse(hasattr(diagnostics, "_CFG_CACHE"))

    def test_proxy_preflight_and_historical_proxy_failure_attribution(self) -> None:
        # 1. Preflight detects installing / errored / stopped VLESS core
        self.assertIsNone(diagnostics.preflight_proxy_check_summary(None))
        self.assertIsNone(diagnostics.preflight_proxy_check_summary({"id": "", "kind": "direct"}))
        self.assertIn(
            "installing",
            diagnostics.preflight_proxy_check_summary(
                {"id": "n1", "name": "US-VLESS", "kind": "vless", "core_installing": True, "running": False}
            )
            or "",
        )
        self.assertIn(
            "not running",
            diagnostics.preflight_proxy_check_summary(
                {"id": "n1", "name": "US-VLESS", "kind": "vless", "core_installing": False, "running": False}
            )
            or "",
        )
        self.assertIn(
            "bad port",
            diagnostics.preflight_proxy_check_summary(
                {"id": "n1", "name": "US-VLESS", "kind": "vless", "error": "bad port", "running": False}
            )
            or "",
        )
        self.assertIn(
            "corrupt proxy_nodes.json",
            diagnostics.preflight_proxy_check_summary(
                {"id": "", "name": "Direct (default)", "kind": "direct", "error": "corrupt proxy_nodes.json", "running": False}
            )
            or "",
        )

        # 2. Failed boot via exit proxy is attributed to proxy_node_error (not OAuth expiry)
        t_proxy = diagnostics.BootTrace(
            attempt=1,
            channel="cli",
            exit_node_id="node-us",
            exit_node="US East",
        )
        active_proxy = {"id": "node-us", "name": "US East", "kind": "vless", "running": True, "error": ""}
        info_active = diagnostics.classify_error(
            "the Colab CLI cannot read your balance (login expired?); run: basalt-colab setup",
            t_proxy,
            proxy_summary=active_proxy,
        )
        self.assertEqual(info_active["kind"], "proxy_node_error")
        self.assertEqual(info_active["recovery_action"], "switch_direct")
        self.assertEqual(info_active["exit_node_id"], "node-us")
        self.assertFalse(info_active["switched_to_direct"])

        # 3. Switching back to direct preserves historical proxy attribution and clears switch_direct CTA
        direct_proxy = {"id": "", "name": "Direct (default)", "kind": "direct", "running": True, "error": ""}
        info_switched = diagnostics.classify_error(
            "the Colab CLI cannot read your balance (login expired?); run: basalt-colab setup",
            t_proxy,
            proxy_summary=direct_proxy,
        )
        self.assertEqual(info_switched["kind"], "proxy_node_error")
        self.assertEqual(info_switched["recovery_action"], "")
        self.assertTrue(info_switched["switched_to_direct"])
        self.assertEqual(info_switched["exit_node"], "US East")

        # 3b. Explicit HTTP 401/403 Unauthorized while an exit node is active must still classify as auth (not proxy)
        info_401 = diagnostics.classify_error(
            "cannot read your balance: HTTP 401 Unauthorized",
            t_proxy,
            proxy_summary=active_proxy,
        )
        self.assertEqual(info_401["kind"], "auth")
        self.assertEqual(info_401["recovery_action"], "")

        # 4. Restart preflight failure preserves a running G4 VM instead of stopping it
        with tempfile.TemporaryDirectory() as td:
            p = paths.get_paths(home_override=td, vm_override=ROOT / "basalt_colab" / "vm")
            p.ensure_dirs()
            p.key_file.write_text("sk-ds41-diagtest\n", encoding="utf-8")
            man = manifest.load_manifest(p.vm_dir)
            cfg = config.Config()
            config.save_config(cfg, p)

            class _BrokenProxyNodes:
                def summary(self) -> dict[str, object]:
                    return {
                        "id": "node-bad",
                        "name": "Broken VLESS",
                        "kind": "vless",
                        "running": False,
                        "core_installing": False,
                        "error": "",
                    }

            srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
            srv.paths = p
            srv.proxy_nodes = _BrokenProxyNodes()  # type: ignore[assignment]
            srv.mgr = lifecycle.Manager(
                p,
                cfg,
                man,
                usage.UsageLedger(p.usage_file),
                colab.Logger(p, echo=False),
                proxy_nodes=srv.proxy_nodes,
            )
            port = srv.server_port
            th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            th.start()
            try:
                hdrs = {"Authorization": "Bearer sk-ds41-diagtest", "Content-Type": "application/json"}
                with srv.mgr.cond:
                    srv.mgr.state = lifecycle.VmState.READY
                    srv.mgr.tunnel_ok = True
                req_r = urllib.request.Request(
                    f"http://127.0.0.1:{port}/_control/restart",
                    data=b"{}",
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req_r, timeout=5) as resp_r:
                    out_r = resp_r.read().decode("utf-8")
                self.assertIn("FAILED proxy node not ready", out_r)
                # Running G4 VM must stay READY!
                self.assertIs(srv.mgr.state, lifecycle.VmState.READY)

                # When OFF, /_control/up records preflight_error and /_control/status classifies it
                with srv.mgr.cond:
                    srv.mgr.state = lifecycle.VmState.OFF
                    srv.mgr.tunnel_ok = False
                req_u = urllib.request.Request(
                    f"http://127.0.0.1:{port}/_control/up",
                    data=b"{}",
                    headers=hdrs,
                    method="POST",
                )
                with urllib.request.urlopen(req_u, timeout=5) as resp_u:
                    out_u = resp_u.read().decode("utf-8")
                self.assertIn("FAILED proxy node not ready", out_u)

                req_s = urllib.request.Request(f"http://127.0.0.1:{port}/_control/status", headers=hdrs)
                with urllib.request.urlopen(req_s, timeout=5) as resp_s:
                    st = json.loads(resp_s.read().decode("utf-8"))
                self.assertEqual(st["last_error_info"]["kind"], "proxy_node_error")
                self.assertEqual(st["last_error_info"]["recovery_action"], "switch_direct")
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
