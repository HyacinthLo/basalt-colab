"""Cross-platform tests for colab.control_proxy routing isolation, preflight fail-fast, and billing-safe teardown."""
from __future__ import annotations

import gzip
import http.client
import json
import os
import shutil
import socket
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

from basalt_colab import colab, config, console, diagnostics, lifecycle, manifest, mcp, paths, proxy, usage  # noqa: E402


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class ControlProxyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="bcolab-cproxy-"))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        self.p = paths.get_paths(home_override=self.tmp, vm_override=ROOT / "basalt_colab" / "vm")
        self.p.ensure_dirs()
        self.api_key = "sk-ds41-" + "p" * 48
        self.p.key_file.write_text(self.api_key + "\n", encoding="utf-8")

    def test_validation_roundtrip_hot_field_and_env_override(self) -> None:
        self.assertIn("colab.control_proxy", config.HOT_FIELDS)
        self.assertEqual(colab.normalize_control_proxy(""), "")
        self.assertEqual(colab.normalize_control_proxy("direct"), "")
        self.assertEqual(colab.normalize_control_proxy("none"), "")
        self.assertEqual(colab.normalize_control_proxy("-"), "")
        self.assertEqual(colab.normalize_control_proxy("http://127.0.0.1:7890"), "http://127.0.0.1:7890")
        self.assertEqual(
            colab.normalize_control_proxy("https://u:p@proxy.example.com:8443"),
            "https://u:p@proxy.example.com:8443",
        )
        for bad in (
            "socks5://127.0.0.1:1080",
            "vless://uuid@host:443",
            "http://",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:7890 bad",
        ):
            with self.assertRaises(ValueError, msg=bad):
                colab.normalize_control_proxy(bad)

        cfg = config.Config()
        cfg2, canonical, val = config.set_config_value(cfg, "control_proxy", "http://127.0.0.1:7890")
        self.assertEqual((canonical, val), ("colab.control_proxy", "http://127.0.0.1:7890"))
        config.save_config(cfg2, self.p)
        reloaded = config.load_config(self.p, apply_env=False)
        self.assertEqual(reloaded.colab.control_proxy, "http://127.0.0.1:7890")
        self.assertEqual(colab.resolve_control_proxy(self.p), "http://127.0.0.1:7890")

        # Clearing via 'direct' resets to ""
        cfg3, _, val3 = config.set_config_value(reloaded, "control_proxy", "direct")
        self.assertEqual(val3, "")
        self.assertEqual(cfg3.colab.control_proxy, "")

        # BootOverrides validation & override
        ov = config.BootOverrides(control_proxy="http://127.0.0.1:8888")
        self.assertEqual(ov.resolve_control_proxy(cfg3), "http://127.0.0.1:8888")
        self.assertEqual(config.BootOverrides(control_proxy="direct").resolve_control_proxy(cfg2), "")
        with self.assertRaises(config.ConfigError):
            config.BootOverrides(control_proxy="socks5://127.0.0.1:1080").resolve_control_proxy(cfg3)

        # Env override BASALT_COLAB_CONTROL_PROXY
        old = os.environ.get("BASALT_COLAB_CONTROL_PROXY")
        try:
            os.environ["BASALT_COLAB_CONTROL_PROXY"] = "http://127.0.0.1:9001"
            self.assertEqual(config.apply_env_overrides(cfg3).colab.control_proxy, "http://127.0.0.1:9001")
            self.assertEqual(colab.resolve_control_proxy(self.p), "http://127.0.0.1:9001")
            os.environ["BASALT_COLAB_CONTROL_PROXY"] = "direct"
            self.assertEqual(colab.resolve_control_proxy(self.p), "")
        finally:
            if old is None:
                os.environ.pop("BASALT_COLAB_CONTROL_PROXY", None)
            else:
                os.environ["BASALT_COLAB_CONTROL_PROXY"] = old

    def test_colab_env_isolates_control_plane_from_ssh_tunnel(self) -> None:
        old_env = {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY", "no_proxy", "BASALT_COLAB_CONTROL_PROXY")}
        try:
            for k in old_env:
                os.environ.pop(k, None)
            os.environ["BASALT_COLAB_CONTROL_PROXY"] = "http://127.0.0.1:7890"

            # Control-plane env receives control_proxy + loopback NO_PROXY
            ctrl = colab.colab_env()
            self.assertEqual(ctrl.get("HTTPS_PROXY"), "http://127.0.0.1:7890")
            self.assertEqual(ctrl.get("HTTP_PROXY"), "http://127.0.0.1:7890")
            self.assertIn("127.0.0.1", ctrl.get("NO_PROXY", ""))
            self.assertIn("localhost", ctrl.get("NO_PROXY", ""))

            # Explicit direct override ("") skips control_proxy injection
            direct = colab.colab_env(control_proxy="")
            self.assertNotIn("HTTPS_PROXY", direct)

            # SSH tunnel (include_proxy=False) skips control_proxy injection...
            ssh_e = colab.colab_env(include_proxy=False)
            self.assertNotIn("HTTPS_PROXY", ssh_e)

            # ...but preserves user's own system HTTPS_PROXY if exported in the shell
            os.environ["HTTPS_PROXY"] = "http://127.0.0.1:10809"
            ssh_sys = colab.colab_env(include_proxy=False)
            self.assertEqual(ssh_sys.get("HTTPS_PROXY"), "http://127.0.0.1:10809")
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_tcp_preflight_mcp_proxy_and_diagnostics(self) -> None:
        # Listening socket -> reachable
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            ok, ms, err = colab.check_control_proxy_tcp(f"http://127.0.0.1:{port}", timeout=2.0)
            self.assertTrue(ok, err)
            self.assertIsNotNone(ms)

        # Unused port -> unreachable
        dead_port = _unused_loopback_port()
        ok2, ms2, err2 = colab.check_control_proxy_tcp(f"http://127.0.0.1:{dead_port}", timeout=1.0)
        self.assertFalse(ok2)
        self.assertIsNone(ms2)
        self.assertTrue(bool(err2))

        # Loopback URLs bypass proxy in ColabMcpClient; remote URLs use ProxyHandler
        self.assertTrue(colab.is_loopback_url("http://127.0.0.1:18080/mcp"))
        self.assertTrue(colab.is_loopback_url("http://localhost:8080/mcp"))
        self.assertFalse(colab.is_loopback_url("https://colaboratory.googleapis.com/mcp"))

        # Proxy error classification in MCP and diagnostics
        res_407 = mcp.McpCallResult(http_status=407, is_error=True, text="HTTP 407 Proxy Authentication Required")
        self.assertIs(mcp.classify_mcp_error(res_407), mcp.McpErrorKind.PERMANENT)
        res_tun = mcp.McpCallResult(http_status=0, is_error=True, text="EXC: Tunnel connection failed: 502")
        self.assertIs(mcp.classify_mcp_error(res_tun), mcp.McpErrorKind.PERMANENT)

        info = diagnostics.classify_error(
            f"control_proxy unreachable (http://u:secret@127.0.0.1:{dead_port}): ConnectionRefusedError"
        )
        self.assertEqual(info["kind"], "proxy_error")
        self.assertNotIn("secret", info["raw"])
        self.assertFalse(diagnostics.should_probe_fast_precondition("control_proxy unreachable (412)", diagnostics.BootTrace()))

    def test_restart_preflight_preserves_running_g4_and_status_redacts_proxy(self) -> None:
        dead_port = _unused_loopback_port()
        cfg = config.Config()
        cfg.colab.control_proxy = f"http://alice:topsecret@127.0.0.1:{dead_port}"
        config.save_config(cfg, self.p)

        m = manifest.load_manifest(self.p.vm_dir)
        logger = colab.Logger(self.p, echo=False)
        ledger = usage.UsageLedger(self.p.usage_file)
        mgr = lifecycle.Manager(self.p, cfg, m, ledger, logger)
        with mgr.cond:
            mgr.state = lifecycle.VmState.READY
            mgr.tunnel_ok = True

        # Status redacts proxy credentials
        st = mgr.status()
        self.assertEqual(st["control_proxy"], f"http://***:***@127.0.0.1:{dead_port}")
        self.assertNotIn("topsecret", json.dumps(st))

        # /_control/restart with unreachable control_proxy fails BEFORE stopping the running G4
        srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
        srv.paths = self.p
        srv.mgr = mgr
        th = threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True)
        th.start()
        try:
            with mock.patch.object(mgr, "request_stop") as m_stop:
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                conn.request(
                    "POST",
                    "/_control/restart",
                    body=b"{}",
                    headers={"Authorization": "Bearer " + self.api_key, "Content-Type": "application/json"},
                )
                resp = conn.getresponse()
                body = resp.read().decode("utf-8", "replace")
                conn.close()
            self.assertEqual(resp.status, 200)
            self.assertIn("FAILED control_proxy unreachable", body)
            self.assertNotIn("topsecret", body)
            m_stop.assert_not_called()
            self.assertIs(mgr.state, lifecycle.VmState.READY)
            self.assertFalse(mgr.restarting)
        finally:
            mgr.closing = True
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3)

    def test_stop_cloud_falls_back_direct_when_control_proxy_is_dead(self) -> None:
        dead_port = _unused_loopback_port()
        cfg = config.Config()
        cfg.colab.control_proxy = f"http://127.0.0.1:{dead_port}"
        config.save_config(cfg, self.p)

        m = manifest.load_manifest(self.p.vm_dir)
        logger = colab.Logger(self.p, echo=False)
        ledger = usage.UsageLedger(self.p.usage_file)
        sess: dict[str, Any] = {
            "name": cfg.colab.session,
            "t0": 1000.0,
            "allocated_ts": 1000.0,
            "mcp_runtime_name": "projects/p/locations/us/runtimes/r1",
            "mcp_quota_project": "p",
        }

        stop_calls: list[tuple[list[str], Any]] = []
        alive_calls = [True, False, False]

        def fake_session_alive(session: str, *, control_proxy: str | None = None) -> bool:
            self.assertEqual(control_proxy, "")
            return alive_calls.pop(0) if alive_calls else False

        def fake_colab_run(
            args: list[str],
            timeout: float = 120,
            input_text: str | None = None,
            extra_env: dict[str, str] | None = None,
            *,
            control_proxy: str | None = None,
        ) -> tuple[int, str]:
            stop_calls.append((args, control_proxy))
            return 0, "OK"

        with (
            mock.patch("basalt_colab.allocator.session_alive", side_effect=fake_session_alive),
            mock.patch("basalt_colab.allocator.colab_run", side_effect=fake_colab_run),
            mock.patch("basalt_colab.allocator.ensure_mcp_runtime_deleted", return_value=False) as m_mcp,
            mock.patch("basalt_colab.allocator.colab_usage", return_value=(100.0, 12.35)) as m_usage,
        ):
            still, _, _ = lifecycle.stop_cloud(self.p, cfg, m, ledger, logger, sess, "down")

        self.assertFalse(still)
        self.assertTrue(any(args[:2] == ["stop", "-s"] and cp == "" for args, cp in stop_calls), stop_calls)
        m_mcp.assert_called_once()
        self.assertEqual(m_mcp.call_args.kwargs.get("proxy_url"), "")
        m_usage.assert_called_once_with(control_proxy="")

    def test_console_etag_cache_control_gzip_and_head(self) -> None:
        cfg = config.Config()
        config.save_config(cfg, self.p)
        m = manifest.load_manifest(self.p.vm_dir)
        logger = colab.Logger(self.p, echo=False)
        ledger = usage.UsageLedger(self.p.usage_file)
        mgr = lifecycle.Manager(self.p, cfg, m, ledger, logger)

        srv = proxy.ProxyServer(("127.0.0.1", 0), proxy.Handler)
        srv.paths = self.p
        srv.mgr = mgr
        th = threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True)
        th.start()
        raw_expected = console.render_console_html()
        try:
            # 1. Uncompressed GET /_console returns ETag, Cache-Control, Vary
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            conn.request("GET", "/_console", headers={"Accept-Encoding": "identity"})
            r1 = conn.getresponse()
            b1 = r1.read()
            conn.close()
            self.assertEqual(r1.status, 200)
            self.assertEqual(b1, raw_expected)
            etag = r1.getheader("ETag") or ""
            self.assertTrue(etag.startswith('W/"') and etag.endswith('"'), etag)
            self.assertEqual(proxy.CONSOLE_CACHE_CONTROL, "public, no-cache")
            self.assertEqual(r1.getheader("Cache-Control"), proxy.CONSOLE_CACHE_CONTROL)
            self.assertEqual(r1.getheader("Vary"), "Accept-Encoding")
            self.assertIsNone(r1.getheader("Content-Encoding"))

            # 2. Gzip GET /_console returns pre-compressed payload
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            conn.request("GET", "/_console", headers={"Accept-Encoding": "gzip, deflate, br"})
            r2 = conn.getresponse()
            b2 = r2.read()
            conn.close()
            self.assertEqual(r2.status, 200)
            self.assertEqual(r2.getheader("Content-Encoding"), "gzip")
            self.assertLess(len(b2), len(raw_expected) // 2)
            self.assertEqual(gzip.decompress(b2), raw_expected)

            # 3. gzip;q=0 stays uncompressed
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            conn.request("GET", "/_console", headers={"Accept-Encoding": "gzip;q=0"})
            r3 = conn.getresponse()
            b3 = r3.read()
            conn.close()
            self.assertEqual(r3.status, 200)
            self.assertIsNone(r3.getheader("Content-Encoding"))
            self.assertEqual(b3, raw_expected)

            # 4. If-None-Match (weak, strong, and comma-separated) returns 304 with empty body
            strong_etag = etag[2:]
            for inm in (etag, strong_etag, f'"other", {etag}', "*"):
                conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
                conn.request("GET", "/_console", headers={"If-None-Match": inm, "Accept-Encoding": "gzip"})
                r4 = conn.getresponse()
                b4 = r4.read()
                conn.close()
                self.assertEqual(r4.status, 304, inm)
                self.assertEqual(b4, b"", inm)
                self.assertEqual(r4.getheader("ETag"), etag)
                self.assertEqual(r4.getheader("Cache-Control"), proxy.CONSOLE_CACHE_CONTROL)

            # 5. HEAD /_console works without body
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            conn.request("HEAD", "/_console", headers={"Accept-Encoding": "gzip"})
            r5 = conn.getresponse()
            b5 = r5.read()
            conn.close()
            self.assertEqual(r5.status, 200)
            self.assertEqual(b5, b"")
            self.assertEqual(r5.getheader("Content-Encoding"), "gzip")
            self.assertEqual(int(r5.getheader("Content-Length") or "0"), len(b2))

            # 6. GET / while GPU is off uses Cache-Control: no-cache (not max-age) + ETag 304
            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            conn.request("GET", "/", headers={"Accept-Encoding": "gzip"})
            r6 = conn.getresponse()
            b6 = r6.read()
            conn.close()
            self.assertEqual(r6.status, 200)
            self.assertEqual(r6.getheader("Cache-Control"), "no-cache")
            self.assertEqual(gzip.decompress(b6), raw_expected)

            conn = http.client.HTTPConnection("127.0.0.1", srv.server_port, timeout=10)
            conn.request("GET", "/", headers={"If-None-Match": etag})
            r7 = conn.getresponse()
            b7 = r7.read()
            conn.close()
            self.assertEqual(r7.status, 304)
            self.assertEqual(b7, b"")
        finally:
            mgr.closing = True
            srv.shutdown()
            srv.server_close()
            th.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
