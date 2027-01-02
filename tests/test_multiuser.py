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

    def test_sse_keepalive_prefill_midstream_and_fast_error(self) -> None:
        import http.server
        import socket
        import socketserver
        import time

        up_stop = threading.Event()

        class _MockUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                mode = str(body.get("mode") or "")
                if mode == "fast_400":
                    err = json.dumps({"error": {"message": "bad request"}}).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                if mode == "delayed_429":
                    time.sleep(0.16)
                    err = json.dumps({"error": {"message": "queue full"}}).encode()
                    self.send_response(429)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "5")
                    self.send_header("Content-Length", str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                if mode == "count_tokens_slow":
                    time.sleep(0.40)
                    out = json.dumps({"input_tokens": 42}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if mode == "disconnect_wait":
                    up_stop.wait(5.0)
                    return
                if mode == "moderate_headers":
                    time.sleep(0.16)
                elif mode == "slow_prefill":
                    time.sleep(0.42)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("X-Request-Id", "req-upstream-123")
                self.send_header("X-Basalt-Image-Session", "img-sess-9")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send_chunk(chunk: bytes) -> None:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()

                if mode in ("slow_prefill", "moderate_headers"):
                    send_chunk(b'data: {"ok":1}\n\n')
                    send_chunk(b"data: [DONE]\n\n")
                elif mode == "mid_pause":
                    send_chunk(b'data: {"p":1}\n\n')
                    time.sleep(0.24)
                    send_chunk(b'data: {"p":2}\n\n')
                    send_chunk(b"data: [DONE]\n\n")
                elif mode == "partial_line":
                    send_chunk(b'data: {"part":')
                    time.sleep(0.22)
                    send_chunk(b'"ok"}\n\n')
                    send_chunk(b"data: [DONE]\n\n")
                elif mode == "multiline_event":
                    send_chunk(b"event: content_block_delta\n")
                    time.sleep(0.24)
                    send_chunk(b'data: {"delta":"ok"}\n\n')
                    send_chunk(b"data: [DONE]\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        up = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _MockUpstream)
        up_th = threading.Thread(target=up.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        up_th.start()
        self.addCleanup(lambda: (up_stop.set(), up.shutdown(), up.server_close(), up_th.join(timeout=2)))

        with self.mgr.cond:
            self.mgr.state = lifecycle.VmState.READY
            self.mgr.tunnel_ok = True
            self.mgr.port = up.server_address[1]

        def _raw_post(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, str], str]:
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            hdrs = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            conn.request("POST", path, body=json.dumps(payload).encode(), headers=hdrs)
            r = conn.getresponse()
            raw = r.read().decode("utf-8", "replace")
            res_hdrs = {k.lower(): v for k, v in r.getheaders()}
            conn.close()
            return r.status, res_hdrs, raw

        with (
            mock.patch.object(proxy, "SSE_KEEPALIVE_S", 0.08),
            mock.patch.object(proxy, "SSE_PREHEADER_KEEPALIVE_S", 0.28),
        ):
            # 1. Very slow prefill (> SSE_PREHEADER_KEEPALIVE_S): emits synthetic SSE + X-Accel-Buffering: no + keepalive
            st1, h1, body1 = _raw_post("/v1/chat/completions", {"stream": True, "mode": "slow_prefill"})
            self.assertEqual(st1, 200)
            self.assertEqual(h1.get("x-accel-buffering"), "no")
            self.assertIn(": keepalive\n\n", body1)
            self.assertIn('data: {"ok":1}\n\n', body1)
            self.assertIn("data: [DONE]\n\n", body1)

            # 2. Moderate header delay (SSE_KEEPALIVE_S < dt < SSE_PREHEADER_KEEPALIVE_S):
            #    MUST preserve native upstream headers (X-Request-Id, X-Basalt-Image-Session) + add X-Accel-Buffering: no
            st_mh, h_mh, body_mh = _raw_post("/v1/chat/completions", {"stream": True, "mode": "moderate_headers"})
            self.assertEqual(st_mh, 200)
            self.assertEqual(h_mh.get("x-request-id"), "req-upstream-123")
            self.assertEqual(h_mh.get("x-basalt-image-session"), "img-sess-9")
            self.assertEqual(h_mh.get("x-accel-buffering"), "no")
            self.assertNotIn(": keepalive", body_mh)
            self.assertIn('data: {"ok":1}\n\n', body_mh)

            # 3. Delayed 429 (SSE_KEEPALIVE_S < dt < SSE_PREHEADER_KEEPALIVE_S): preserves HTTP 429 & Retry-After
            st_429, h_429, body_429 = _raw_post("/v1/chat/completions", {"stream": True, "mode": "delayed_429"})
            self.assertEqual(st_429, 429)
            self.assertEqual(h_429.get("retry-after"), "5")
            self.assertEqual(json.loads(body_429), {"error": {"message": "queue full"}})

            # 4. Non-SSE endpoint (/v1/messages/count_tokens) is NOT hijacked into SSE even with stream=True
            st_ct, h_ct, body_ct = _raw_post("/v1/messages/count_tokens", {"stream": True, "mode": "count_tokens_slow"})
            self.assertEqual(st_ct, 200)
            self.assertIn("application/json", h_ct.get("content-type", ""))
            self.assertEqual(json.loads(body_ct), {"input_tokens": 42})

            # 5. Mid-stream pause (> SSE_KEEPALIVE_S): emits keepalive between complete SSE frames
            st2, h2, body2 = _raw_post("/v1/chat/completions", {"stream": True, "mode": "mid_pause"})
            self.assertEqual(st2, 200)
            self.assertEqual(h2.get("x-accel-buffering"), "no")
            self.assertIn(": keepalive\n\n", body2)
            self.assertIn('data: {"p":1}\n\n', body2)
            self.assertIn('data: {"p":2}\n\n', body2)

            # 6. Pause mid-line (no trailing newline yet): MUST NOT corrupt the in-flight JSON line
            st3, _, body3 = _raw_post("/v1/chat/completions", {"stream": True, "mode": "partial_line"})
            self.assertEqual(st3, 200)
            self.assertNotIn(": keepalive", body3)
            self.assertIn('data: {"part":"ok"}\n\n', body3)

            # 7. Multi-line SSE event split after event: line: emits single-line `: keepalive\n`
            #    WITHOUT inserting a blank line `\n\n` that would prematurely dispatch an empty event.
            st4m, _, body4m = _raw_post("/v1/messages", {"stream": True, "mode": "multiline_event"})
            self.assertEqual(st4m, 200)
            self.assertIn("event: content_block_delta\n: keepalive\n", body4m)
            self.assertNotIn("event: content_block_delta\n: keepalive\n\n", body4m)
            self.assertIn('data: {"delta":"ok"}\n\n', body4m)

            # 8. Fast 400 error: preserves native HTTP 400 status & JSON body
            st4, _, body4 = _raw_post("/v1/chat/completions", {"stream": True, "mode": "fast_400"})
            self.assertEqual(st4, 400)
            self.assertEqual(json.loads(body4), {"error": {"message": "bad request"}})

        # 9. Client disconnect during Phase A wakes immediately via abort_r (NOT waiting SSE_PREHEADER_KEEPALIVE_S)
        with mock.patch.object(proxy, "SSE_PREHEADER_KEEPALIVE_S", 10.0):
            s = socket.create_connection(("127.0.0.1", self.port), timeout=5)
            payload_b = json.dumps({"stream": True, "mode": "disconnect_wait"}).encode()
            req_b = (
                f"POST /v1/chat/completions HTTP/1.1\r\n"
                f"Host: 127.0.0.1:{self.port}\r\n"
                f"Authorization: Bearer {self.api_key}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload_b)}\r\n\r\n"
            ).encode() + payload_b
            s.sendall(req_b)
            # Wait briefly for proxy to enter Phase A (mgr.active > 0), then hang up immediately
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with self.mgr.cond:
                    if self.mgr.active > 0:
                        break
                time.sleep(0.02)
            self.assertGreater(self.mgr.active, 0)
            t_close = time.monotonic()
            s.close()
            while time.monotonic() - t_close < 2.0:
                with self.mgr.cond:
                    if self.mgr.active == 0:
                        break
                time.sleep(0.02)
            release_dt = time.monotonic() - t_close
            self.assertEqual(self.mgr.active, 0)
            self.assertLess(release_dt, 1.5, f"Phase A disconnect took {release_dt:.2f}s (epoll stall!)")


if __name__ == "__main__":
    unittest.main()
