"""Unit and integration tests for basalt_colab.proxy_nodes and /_control/nodes."""
from __future__ import annotations

import hashlib
import http.client
import io
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

from basalt_colab.colab import Logger, colab_env, colab_run, save_session
from basalt_colab.config import Config
from basalt_colab.lifecycle import Manager, StartError, stop_cloud
from basalt_colab.manifest import load_manifest
from basalt_colab.mcp import ColabMcpClient, McpCallResult, McpErrorKind, classify_mcp_error
from basalt_colab.paths import Paths, get_paths
from basalt_colab.proxy import Handler, ProxyServer
from basalt_colab.proxy_nodes import (
    CoreInfo,
    ProxyNodeError,
    ProxyNodeManager,
    active_proxy_context,
    build_singbox_config,
    build_xray_config,
    describe_configured_proxy,
    install_latest_xray,
    is_loopback_url,
    merge_no_proxy,
    parse_node_uri,
    resolve_active_proxy_url,
)
from basalt_colab.proxy_nodes.manager import _probe_exit_via_proxy
from basalt_colab.proxy_nodes.core import (
    _NoHttpsDowngradeRedirectHandler,
    _parse_xray_dgst_sha256,
    _resolve_latest_xray_tag,
    _xray_release_asset,
)
from basalt_colab.usage import UsageLedger

SAMPLE_VLESS_REALITY = (
    "vless://b831381d-6324-4d53-ad4f-8cda48b30811@198.51.100.42:443"
    "?encryption=none&security=reality&sni=www.microsoft.com&fp=chrome"
    "&pbk=TestPublicKey1234567890&sid=0123abcd&spx=%2F&type=tcp"
    "&flow=xtls-rprx-vision#US%20Exit%20Node"
)

SAMPLE_VLESS_WS_TLS = (
    "vless://11111111-2222-3333-4444-555555555555@us.example.com:443"
    "?encryption=none&security=tls&sni=us.example.com&type=ws"
    "&host=cdn.example.com&path=%2Fws%3Fed%3D2048&alpn=h2,http/1.1#US-WS"
)

SAMPLE_VLESS_XHTTP = (
    "vless://11111111-2222-3333-4444-555555555555@xhttp.example.com:443"
    "?security=reality&sni=dl.google.com&fp=firefox&pbk=PubKeyXhttp"
    "&sid=aa11&type=xhttp&path=%2Fxh&host=xhttp.example.com&mode=auto#US-XHTTP"
)


class ProxyNodeParsingTests(unittest.TestCase):
    def test_parse_vless_reality_and_configs(self) -> None:
        p = parse_node_uri(SAMPLE_VLESS_REALITY)
        self.assertEqual(p.kind, "vless")
        self.assertEqual(p.host, "198.51.100.42")
        self.assertEqual(p.port, 443)
        self.assertEqual(p.default_name, "US Exit Node")
        self.assertEqual(p.security, "reality")
        self.assertEqual(p.transport, "tcp")
        self.assertEqual(p.flow, "xtls-rprx-vision")
        self.assertEqual(p.sni, "www.microsoft.com")
        self.assertEqual(p.pbk, "TestPublicKey1234567890")
        self.assertEqual(p.sid, "0123abcd")
        self.assertEqual(p.spx, "/")
        self.assertIn("REALITY", p.protocol_summary)
        self.assertNotIn("b831381d-6324-4d53-ad4f-8cda48b30811", p.masked_uri)

        xray_cfg = build_xray_config(p, 18999, xray_version="Xray 26.12.22 (Xray, Penetrates Everything.)")
        self.assertEqual(xray_cfg["inbounds"][0]["listen"], "127.0.0.1")
        self.assertEqual(xray_cfg["inbounds"][0]["port"], 18999)
        self.assertEqual(xray_cfg["inbounds"][0]["protocol"], "http")
        out0 = xray_cfg["outbounds"][0]
        self.assertEqual(out0["protocol"], "vless")
        self.assertEqual(out0["settings"]["address"], "198.51.100.42")
        self.assertEqual(out0["settings"]["port"], 443)
        self.assertEqual(out0["settings"]["id"], "b831381d-6324-4d53-ad4f-8cda48b30811")
        self.assertEqual(out0["settings"]["flow"], "xtls-rprx-vision")
        self.assertNotIn("vnext", out0["settings"])
        self.assertEqual(out0["streamSettings"]["security"], "reality")
        self.assertEqual(out0["streamSettings"]["realitySettings"]["publicKey"], "TestPublicKey1234567890")

        # Legacy Xray < 26 still gets settings.vnext
        xray_old = build_xray_config(p, 18999, xray_version="Xray 25.8.3 (Xray, Penetrates Everything.)")
        self.assertEqual(
            xray_old["outbounds"][0]["settings"]["vnext"][0]["users"][0]["flow"],
            "xtls-rprx-vision",
        )

        sb_cfg = build_singbox_config(p, 18999)
        self.assertEqual(sb_cfg["inbounds"][0]["type"], "http")
        self.assertEqual(sb_cfg["inbounds"][0]["listen_port"], 18999)
        # No deprecated 1.11 inbound sniffing keys
        self.assertNotIn("sniff", sb_cfg["inbounds"][0])
        self.assertEqual(sb_cfg["outbounds"][0]["tls"]["reality"]["public_key"], "TestPublicKey1234567890")
        self.assertEqual(sb_cfg["outbounds"][0]["tls"]["utls"]["fingerprint"], "chrome")

    def test_parse_vless_ws_tls_and_xhttp(self) -> None:
        ws = parse_node_uri(SAMPLE_VLESS_WS_TLS)
        self.assertEqual(ws.transport, "ws")
        self.assertEqual(ws.security, "tls")
        self.assertEqual(ws.ws_host, "cdn.example.com")
        self.assertEqual(ws.path, "/ws?ed=2048")
        self.assertEqual(ws.alpn, ("h2", "http/1.1"))
        x_ws = build_xray_config(ws, 18001)
        self.assertEqual(x_ws["outbounds"][0]["streamSettings"]["wsSettings"]["host"], "cdn.example.com")
        self.assertNotIn("allowInsecure", x_ws["outbounds"][0]["streamSettings"]["tlsSettings"])
        x_ws_old = build_xray_config(ws, 18001, xray_version="Xray 25.1.1")
        self.assertEqual(
            x_ws_old["outbounds"][0]["streamSettings"]["wsSettings"]["headers"]["Host"],
            "cdn.example.com",
        )
        self.assertIs(x_ws_old["outbounds"][0]["streamSettings"]["tlsSettings"]["allowInsecure"], False)

        ws_insecure = parse_node_uri(SAMPLE_VLESS_WS_TLS.replace("#US-WS", "&allowInsecure=1#US-WS"))
        self.assertTrue(ws_insecure.allow_insecure)
        with self.assertRaises(ProxyNodeError):
            build_xray_config(ws_insecure, 18001)
        x_ws_insecure_old = build_xray_config(ws_insecure, 18001, xray_version="Xray 25.1.1")
        self.assertIs(x_ws_insecure_old["outbounds"][0]["streamSettings"]["tlsSettings"]["allowInsecure"], True)

        s_ws = build_singbox_config(ws, 18001)
        self.assertEqual(s_ws["outbounds"][0]["transport"]["type"], "ws")

        xh = parse_node_uri(SAMPLE_VLESS_XHTTP)
        self.assertEqual(xh.transport, "xhttp")
        x_xh = build_xray_config(xh, 18002)
        self.assertEqual(x_xh["outbounds"][0]["streamSettings"]["network"], "xhttp")
        self.assertEqual(x_xh["outbounds"][0]["streamSettings"]["xhttpSettings"]["mode"], "auto")
        with self.assertRaises(ProxyNodeError):
            build_singbox_config(xh, 18002)

    def test_parse_http_proxy_and_masking(self) -> None:
        p = parse_node_uri("http://alice:supersecret@10.0.0.5:10809#US%20Proxy")
        self.assertEqual(p.kind, "http")
        self.assertEqual(p.default_name, "US Proxy")
        self.assertEqual(p.protocol_summary, "HTTP proxy")
        self.assertEqual(p.uri, "http://alice:supersecret@10.0.0.5:10809")
        self.assertEqual(p.masked_uri, "http://***@10.0.0.5:10809")
        self.assertNotIn("supersecret", p.masked_uri)

    def test_reject_invalid_uris(self) -> None:
        for bad in (
            "",
            "socks5://127.0.0.1:1080",
            "vless://@1.2.3.4:443?type=tcp",
            "vless://uuid@1.2.3.4:443?security=reality&sni=example.com",  # missing pbk
            "vless://uuid@1.2.3.4:443?security=reality&pbk=abc",  # missing sni
            "vless://uuid@1.2.3.4:443?type=kcp",
            "http://1.2.3.4:99999",
            "vless://uuid@1.2.3.4:443\n#bad",
        ):
            with self.assertRaises(ProxyNodeError, msg=f"expected failure for {bad!r}"):
                parse_node_uri(bad)

    def test_helpers(self) -> None:
        self.assertTrue(is_loopback_url("http://127.0.0.1:18080/mcp"))
        self.assertTrue(is_loopback_url("http://localhost:9999/test"))
        self.assertFalse(is_loopback_url("https://colaboratory.googleapis.com/mcp"))
        self.assertEqual(merge_no_proxy("example.com"), "example.com,127.0.0.1,localhost,::1")
        self.assertEqual(merge_no_proxy("127.0.0.1,localhost"), "127.0.0.1,localhost,::1")


class _FakeHttpResp:
    def __init__(self, data: bytes, *, url: str = "", headers: dict[str, str] | None = None) -> None:
        self._buf = io.BytesIO(data)
        self._url = url
        self.headers = headers or {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> _FakeHttpResp:
        return self

    def __exit__(self, *args: object) -> None:
        pass


class XrayInstallerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.paths = Paths(
            config_dir=base / "cfg",
            state_dir=base / "state",
            vm_dir=Path("basalt_colab/vm").resolve(),
        )
        self.paths.ensure_dirs()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_release_asset_mapping_and_dgst_parsing(self) -> None:
        self.assertEqual(_xray_release_asset("linux", "x86_64"), ("Xray-linux-64.zip", "xray"))
        self.assertEqual(_xray_release_asset("linux", "aarch64"), ("Xray-linux-arm64-v8a.zip", "xray"))
        self.assertEqual(_xray_release_asset("darwin", "arm64"), ("Xray-macos-arm64-v8a.zip", "xray"))
        self.assertEqual(_xray_release_asset("darwin", "x86_64"), ("Xray-macos-64.zip", "xray"))
        self.assertEqual(_xray_release_asset("win32", "AMD64"), ("Xray-windows-64.zip", "xray.exe"))
        self.assertEqual(_xray_release_asset("win32", "ARM64"), ("Xray-windows-arm64-v8a.zip", "xray.exe"))
        self.assertIsNone(_xray_release_asset("linux", "riscv64"))

        digest = "a" * 64
        dgst_sample = f"MD5= 1234\nSHA1= 5678\nSHA2-256= {digest.upper()}\nSHA2-512= 9999\n"
        self.assertEqual(_parse_xray_dgst_sha256(dgst_sample), digest)
        self.assertEqual(_parse_xray_dgst_sha256(f"SHA256={digest}\n"), digest)
        with self.assertRaises(ProxyNodeError):
            _parse_xray_dgst_sha256("no checksum here")

    def test_resolve_latest_tag_from_redirect_without_api(self) -> None:
        class _FakeOpener:
            def open(self, req: object, timeout: float = 15.0) -> _FakeHttpResp:
                raise urllib.error.HTTPError(
                    "https://github.com/XTLS/Xray-core/releases/latest",
                    302,
                    "Found",
                    {"Location": "https://github.com/XTLS/Xray-core/releases/tag/v25.6.8"},  # type: ignore[arg-type]
                    None,
                )

        with mock.patch("urllib.request.build_opener", return_value=_FakeOpener()):
            self.assertEqual(_resolve_latest_xray_tag(), "v25.6.8")

        with mock.patch.dict(os.environ, {"BASALT_COLAB_XRAY_VERSION": "v25.1.1"}, clear=False):
            self.assertEqual(_resolve_latest_xray_tag(), "v25.1.1")

        # Reject path-traversal / dot-prefixed tags in BASALT_COLAB_XRAY_VERSION
        for bad_tag in (".", "..", ".hidden"):
            with mock.patch.dict(os.environ, {"BASALT_COLAB_XRAY_VERSION": bad_tag}, clear=False):
                with self.assertRaises(ProxyNodeError):
                    _resolve_latest_xray_tag()

    def test_install_latest_xray_verifies_sha256_and_extracts_binary(self) -> None:
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("README.md", b"ignored")
            zf.writestr("xray", b"FAKE_XRAY_BINARY_PAYLOAD")
        zip_bytes = zip_buf.getvalue()
        good_sha = hashlib.sha256(zip_bytes).hexdigest()
        dgst_bytes = f"SHA2-256= {good_sha}\n".encode()

        def fake_urlopen(req: object, timeout: float = 60.0) -> _FakeHttpResp:
            url = getattr(req, "full_url", str(req))
            if url.endswith(".dgst"):
                return _FakeHttpResp(dgst_bytes, url=url)
            return _FakeHttpResp(zip_bytes, url=url)

        with (
            mock.patch("basalt_colab.proxy_nodes.core._xray_release_asset", return_value=("Xray-linux-64.zip", "xray")),
            mock.patch("basalt_colab.proxy_nodes.core._resolve_latest_xray_tag", return_value="v25.6.8"),
            mock.patch("basalt_colab.proxy_nodes.core._xray_urlopen", side_effect=fake_urlopen),
            mock.patch(
                "basalt_colab.proxy_nodes.core._detect_core_kind_and_version",
                return_value=("xray", "Xray 25.6.8"),
            ),
        ):
            info = install_latest_xray(self.paths)
            self.assertTrue(info.available)
            self.assertEqual(info.kind, "xray")
            self.assertEqual(info.version, "Xray 25.6.8")
            installed = self.paths.state_dir / "bin" / "xray"
            self.assertTrue(installed.is_file())
            self.assertEqual(installed.read_bytes(), b"FAKE_XRAY_BINARY_PAYLOAD")

        # Loopback http:// mirror is allowed, while remote http:// mirror is rejected
        with (
            mock.patch("basalt_colab.proxy_nodes.core._xray_release_asset", return_value=("Xray-linux-64.zip", "xray")),
            mock.patch("basalt_colab.proxy_nodes.core._resolve_latest_xray_tag", return_value="v25.6.8"),
            mock.patch("basalt_colab.proxy_nodes.core._xray_urlopen", side_effect=fake_urlopen),
            mock.patch(
                "basalt_colab.proxy_nodes.core._detect_core_kind_and_version",
                return_value=("xray", "Xray 25.6.8"),
            ),
            mock.patch.dict(os.environ, {"BASALT_COLAB_XRAY_MIRROR": "http://127.0.0.1:8088/mirror"}, clear=False),
        ):
            info_loop = install_latest_xray(self.paths)
            self.assertTrue(info_loop.available)

        with (
            mock.patch("basalt_colab.proxy_nodes.core._xray_release_asset", return_value=("Xray-linux-64.zip", "xray")),
            mock.patch("basalt_colab.proxy_nodes.core._resolve_latest_xray_tag", return_value="v25.6.8"),
            mock.patch.dict(os.environ, {"BASALT_COLAB_XRAY_MIRROR": "http://evil.example.com/mirror"}, clear=False),
        ):
            with self.assertRaises(ProxyNodeError) as ctx_http:
                install_latest_xray(self.paths)
            self.assertIn("https://", str(ctx_http.exception))

        # Redirect hardening: remote HTTPS -> remote HTTP, remote HTTPS -> loopback HTTP,
        # and loopback HTTP -> remote HTTP must all be blocked; loopback -> loopback is allowed.
        redir_handler = _NoHttpsDowngradeRedirectHandler()
        https_req = urllib.request.Request("https://mirror.example.com/v25.6.8/Xray-linux-64.zip")
        with self.assertRaises(ProxyNodeError):
            redir_handler.redirect_request(
                https_req, None, 302, "Found", {}, "http://evil.example.com/Xray-linux-64.zip"
            )
        with self.assertRaises(ProxyNodeError):
            redir_handler.redirect_request(
                https_req, None, 302, "Found", {}, "http://127.0.0.1:8080/Xray-linux-64.zip"
            )
        loop_req = urllib.request.Request("http://127.0.0.1:8088/v25.6.8/Xray-linux-64.zip")
        with self.assertRaises(ProxyNodeError):
            redir_handler.redirect_request(
                loop_req, None, 302, "Found", {}, "http://evil.example.com/Xray-linux-64.zip"
            )
        ok_loop = redir_handler.redirect_request(
            loop_req, None, 302, "Found", {}, "http://127.0.0.1:8088/mirror/Xray.zip"
        )
        self.assertIsNotNone(ok_loop)

        # Extracted binary exceeding size cap must be rejected
        with (
            mock.patch("basalt_colab.proxy_nodes.core._xray_release_asset", return_value=("Xray-linux-64.zip", "xray")),
            mock.patch("basalt_colab.proxy_nodes.core._resolve_latest_xray_tag", return_value="v25.6.8"),
            mock.patch("basalt_colab.proxy_nodes.core._xray_urlopen", side_effect=fake_urlopen),
            mock.patch("basalt_colab.proxy_nodes.core._XRAY_MAX_BIN_BYTES", 8),
        ):
            with self.assertRaises(ProxyNodeError) as ctx_big:
                install_latest_xray(self.paths)
            self.assertIn("size limit", str(ctx_big.exception))

        # Tampered archive must fail SHA-256 check and leave no temp artifacts
        bad_dgst = f"SHA2-256= {'0' * 64}\n".encode()

        def bad_urlopen(req: object, timeout: float = 60.0) -> _FakeHttpResp:
            url = getattr(req, "full_url", str(req))
            if url.endswith(".dgst"):
                return _FakeHttpResp(bad_dgst, url=url)
            return _FakeHttpResp(zip_bytes, url=url)

        with (
            mock.patch("basalt_colab.proxy_nodes.core._xray_release_asset", return_value=("Xray-linux-64.zip", "xray")),
            mock.patch("basalt_colab.proxy_nodes.core._resolve_latest_xray_tag", return_value="v25.6.8"),
            mock.patch("basalt_colab.proxy_nodes.core._xray_urlopen", side_effect=bad_urlopen),
        ):
            with self.assertRaises(ProxyNodeError) as ctx:
                install_latest_xray(self.paths)
            self.assertIn("SHA-256", str(ctx.exception))
            leftovers = [p.name for p in (self.paths.state_dir / "bin").iterdir() if p.name.startswith(".xray-")]
            self.assertEqual(leftovers, [])


class ProxyNodeManagerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.paths = Paths(
            config_dir=base / "cfg",
            state_dir=base / "state",
            vm_dir=Path("basalt_colab/vm").resolve(),
        )
        self.paths.ensure_dirs()
        self.mgr = ProxyNodeManager(self.paths, auto_install_core=False)
        self.mgr.startup()

    def tearDown(self) -> None:
        self.mgr.shutdown()
        self._tmp.cleanup()

    def test_http_node_lifecycle_and_colab_env_injection(self) -> None:
        snap = self.mgr.add_node(uri="http://user:pw@198.51.100.10:8080#US-HTTP", activate=True)
        self.assertEqual(len(snap["nodes"]), 1)
        nid = snap["added_id"]
        self.assertEqual(snap["active_id"], nid)
        self.assertEqual(snap["nodes"][0]["masked_uri"], "http://***@198.51.100.10:8080")
        self.assertNotIn("pw", json.dumps(snap))

        self.assertEqual(resolve_active_proxy_url(self.paths), "http://user:pw@198.51.100.10:8080")
        with mock.patch.dict(os.environ, {"BASALT_COLAB_HOME": str(self.paths.config_dir)}, clear=False):
            env_paths = get_paths()
            mgr2 = ProxyNodeManager(env_paths, auto_install_core=False)
            mgr2.startup()
            try:
                mgr2.add_node(uri="http://198.51.100.10:8080#US", activate=True)
                env = colab_env()
                self.assertEqual(env.get("HTTPS_PROXY"), "http://198.51.100.10:8080")
                self.assertIn("127.0.0.1", env.get("NO_PROXY", ""))
                # SSH inference tunnel must bypass active exit proxy when include_proxy=False
                env_no_proxy = colab_env(include_proxy=False)
                self.assertNotEqual(env_no_proxy.get("HTTPS_PROXY"), "http://198.51.100.10:8080")
                mgr2.select_node("")
                env_direct = colab_env()
                self.assertNotEqual(env_direct.get("HTTPS_PROXY"), "http://198.51.100.10:8080")
            finally:
                mgr2.shutdown()

        # Rename and delete active -> falls back to direct
        renamed = self.mgr.rename_node(nid, "US East")
        self.assertEqual(renamed["nodes"][0]["name"], "US East")
        deleted = self.mgr.delete_node(nid)
        self.assertEqual(deleted["active_id"], "")
        self.assertEqual(deleted["nodes"], [])
        self.assertIsNone(resolve_active_proxy_url(self.paths))

    def test_vless_node_saved_even_when_core_missing(self) -> None:
        with mock.patch(
            "basalt_colab.proxy_nodes.manager.find_proxy_core",
            return_value=CoreInfo(False, None, "", ""),
        ):
            snap = self.mgr.add_node(uri=SAMPLE_VLESS_REALITY, activate=True)
            self.assertEqual(len(snap["nodes"]), 1)
            self.assertEqual(snap["active_id"], "")
            self.assertIn("xray", snap.get("warning", "").lower())
            with self.assertRaises(ProxyNodeError):
                self.mgr.select_node(snap["added_id"])

    def test_fail_closed_when_active_vless_core_missing_or_crashed(self) -> None:
        # Save an active VLESS node on disk while core is missing
        with mock.patch(
            "basalt_colab.proxy_nodes.manager.find_proxy_core",
            return_value=CoreInfo(False, None, "", ""),
        ):
            snap = self.mgr.add_node(uri=SAMPLE_VLESS_REALITY, activate=False)
            nid = snap["added_id"]
            self.mgr._state["active_id"] = nid
            self.mgr._save_disk()
            self.assertIn("US Exit Node", describe_configured_proxy(self.paths))

            # active_proxy_url() and resolve_active_proxy_url() MUST fail closed (never return None)
            with self.assertRaises(ProxyNodeError):
                self.mgr.active_proxy_url()
            with self.assertRaises(ProxyNodeError):
                resolve_active_proxy_url(self.paths)

            # colab_run() and ColabMcpClient._http_json() MUST abort without leaking real IP
            with (
                mock.patch("basalt_colab.colab.get_paths", return_value=self.paths),
                mock.patch("basalt_colab.colab.run_cmd") as mock_run_cmd,
            ):
                rc, out = colab_run(["usage"], 10)
                self.assertNotEqual(rc, 0)
                self.assertIn("proxy node error:", out.lower())
                mock_run_cmd.assert_not_called()

            client = ColabMcpClient(lambda _force: ("tok", time.time() + 3600), paths=self.paths)
            with mock.patch("urllib.request.urlopen") as mock_urlopen:
                st, body, _ = client._http_json("GET", "https://colaboratory.googleapis.com/mcp")
                self.assertEqual(st, 0)
                self.assertIn("proxy node error:", str(body.get("raw_text", "")).lower())
                mock_urlopen.assert_not_called()

            # Standalone CLI path (unregistered manager) also fails closed when runtime loopback is absent
            self.mgr.unregister()
            try:
                with self.assertRaises(ProxyNodeError):
                    resolve_active_proxy_url(self.paths)
                self.assertIsNone(resolve_active_proxy_url(self.paths, allow_unavailable=True))
            finally:
                self.mgr.register()

    def test_proxy_fail_closed_edge_cases_stop_billing_mcp_start_and_corrupt_json(self) -> None:
        # 1. stop_cloud() under proxy_blocked must NOT append duplicate usage.jsonl entries across retries
        cfg = Config()
        man = load_manifest(self.paths.vm_dir)
        ledger = UsageLedger(self.paths.usage_file)
        logger = Logger(self.paths, echo=False)
        sess = {
            "name": cfg.colab.session,
            "t0": time.time() - 600.0,
            "allocated_ts": time.time() - 550.0,
            "balance_start": 100.0,
            "stages": {"allocated": 50.0},
        }
        save_session(self.paths, sess)
        with (
            mock.patch(
                "basalt_colab.lifecycle.colab_run",
                return_value=(1, "proxy node error: active VLESS core stopped"),
            ),
            mock.patch("basalt_colab.lifecycle.colab_usage") as mock_usage,
        ):
            still1, cu1, ran1 = stop_cloud(self.paths, cfg, man, ledger, logger, dict(sess), "retrying the stop")
            still2, cu2, ran2 = stop_cloud(self.paths, cfg, man, ledger, logger, dict(sess), "retrying the stop")
        self.assertTrue(still1 and still2)
        self.assertIsNone(cu1)
        self.assertIsNone(ran1)
        self.assertIsNone(cu2)
        self.assertIsNone(ran2)
        mock_usage.assert_not_called()
        self.assertFalse(self.paths.usage_file.exists())
        self.assertTrue(self.paths.session_file.exists())

        # 2. classify_mcp_error() classifies proxy node failures as PERMANENT (abort immediately, no retry loop)
        proxy_res = McpCallResult(http_status=0, is_error=True, text="proxy node error: core not running")
        self.assertEqual(classify_mcp_error(proxy_res), McpErrorKind.PERMANENT)

        # 3. Manager._start() preserves session.json when list_colab_sessions() fails or active proxy breaks
        mgr_vm = Manager(self.paths, cfg, man, ledger, logger, proxy_nodes=self.mgr)
        with mock.patch("basalt_colab.lifecycle.list_colab_sessions", return_value=(1, set(), set())):
            with self.assertRaises(StartError):
                mgr_vm._start(new=False)
            self.assertTrue(self.paths.session_file.exists())
            with self.assertRaises(StartError):
                mgr_vm._start(new=True)
            self.assertTrue(self.paths.session_file.exists())

        # 4. Corrupt proxy_nodes.json fails closed (never silently Direct) and recovers on explicit select("")
        self.mgr.shutdown()
        self.paths.proxy_nodes_file.write_text("{corrupt json", encoding="utf-8")
        self.assertIn("invalid", describe_configured_proxy(self.paths))
        with self.assertRaises(ProxyNodeError):
            resolve_active_proxy_url(self.paths)
        with self.assertRaises(ProxyNodeError):
            with active_proxy_context(self.paths):
                pass
        corrupt_mgr = ProxyNodeManager(self.paths, auto_install_core=False)
        corrupt_mgr.startup()
        try:
            self.assertFalse(corrupt_mgr.summary()["running"])
            self.assertIn("corrupt", corrupt_mgr.summary()["error"])
            with self.assertRaises(ProxyNodeError):
                corrupt_mgr.active_proxy_url()
            # Explicit recovery to Direct clears disk error and rewrites clean proxy_nodes.json
            snap_ok = corrupt_mgr.select_node("")
            self.assertTrue(snap_ok["active"]["running"])
            self.assertEqual(snap_ok["active"]["error"], "")
            self.assertIsNone(corrupt_mgr.active_proxy_url())
        finally:
            corrupt_mgr.shutdown()

        # 5. startup() redacts secrets in _last_error if core launch fails with leaked URI params
        self.paths.proxy_nodes_file.write_text(
            json.dumps(
                {
                    "version": 1,
                    "active_id": "v1",
                    "nodes": [
                        {
                            "id": "v1",
                            "name": "Leaky",
                            "kind": "vless",
                            "uri": SAMPLE_VLESS_REALITY,
                            "host": "198.51.100.42",
                            "port": 443,
                            "protocol_summary": "VLESS",
                            "masked_uri": "vless://***@198.51.100.42:443",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        with (
            mock.patch(
                "basalt_colab.proxy_nodes.manager.find_proxy_core",
                return_value=CoreInfo(True, "xray", "/usr/bin/xray", "Xray 26.2.6"),
            ),
            mock.patch(
                "basalt_colab.proxy_nodes.manager._launch_vless_core",
                side_effect=ProxyNodeError(f"launch failed for {SAMPLE_VLESS_REALITY}"),
            ),
        ):
            leaky_mgr = ProxyNodeManager(self.paths, auto_install_core=False)
            leaky_mgr.startup()
            try:
                err_txt = leaky_mgr.summary()["error"]
                self.assertNotIn("b831381d-6324-4d53-ad4f-8cda48b30811", err_txt)
                self.assertNotIn("TestPublicKey1234567890", err_txt)
            finally:
                leaky_mgr.shutdown()

    def test_failed_add_node_preserves_running_vless_core_and_probe_redacts_secrets(self) -> None:
        class _FakeProc:
            def __init__(self, pid: int = 4242) -> None:
                self.pid = pid
                self.terminated = False
                self.stdout = None

            def poll(self) -> int | None:
                return 0 if self.terminated else None

            def terminate(self) -> None:
                self.terminated = True

            def wait(self, timeout: float = 1.0) -> int:
                self.terminated = True
                return 0

        fake_proc = _FakeProc()
        singbox_core = CoreInfo(True, "sing-box", "/usr/bin/sing-box", "sing-box 1.11")
        with (
            mock.patch("basalt_colab.proxy_nodes.manager.find_proxy_core", return_value=singbox_core),
            mock.patch("basalt_colab.proxy_nodes.manager._launch_vless_core", return_value=(fake_proc, 18991)),
        ):
            first = self.mgr.add_node(uri=SAMPLE_VLESS_REALITY, activate=True)
            first_id = first["added_id"]
            self.assertEqual(first["active_id"], first_id)
            self.assertTrue(first["active"]["running"])

            # Adding an incompatible xhttp VLESS node with activate=True must NOT kill the running node
            second = self.mgr.add_node(uri=SAMPLE_VLESS_XHTTP, activate=True)
            self.assertEqual(second["active_id"], first_id)
            self.assertTrue(second["active"]["running"])
            self.assertFalse(fake_proc.terminated)
            self.assertIn("sing-box", second.get("warning", "").lower())

        # _probe_exit_via_proxy() redacts credentials embedded in proxy transport exceptions
        class _LeakyOpener:
            def open(self, _req: object, timeout: float = 10.0) -> object:
                raise urllib.error.URLError(
                    "proxy http://alice:topsecret@10.0.0.1:8080 failed "
                    "vless://uuid-1234@1.2.3.4:443?pbk=MySecretPbk&sid=abcd Bearer tok_999"
                )

        with mock.patch("urllib.request.build_opener", return_value=_LeakyOpener()):
            res = _probe_exit_via_proxy("http://alice:topsecret@10.0.0.1:8080", timeout=2.0)
        self.assertFalse(res["ok"])
        for secret in ("topsecret", "alice", "uuid-1234", "MySecretPbk", "tok_999"):
            self.assertNotIn(secret, res["error"])
        self.assertIn("***:***@", res["error"])

    def test_startup_performs_zero_downloads_by_default_and_supports_explicit_install(self) -> None:
        install_calls = 0
        installed_flag = False
        gate = threading.Event()

        def fake_find(_paths: Paths | None = None) -> CoreInfo:
            if installed_flag:
                return CoreInfo(True, "xray", str(self.paths.state_dir / "bin" / "xray"), "Xray 26.2.6")
            return CoreInfo(False, None, "", "")

        def fake_install(_paths: Paths, *, logger: object = None, timeout: float = 60.0) -> CoreInfo:
            nonlocal install_calls, installed_flag
            install_calls += 1
            gate.wait(timeout=2.0)
            installed_flag = True
            return CoreInfo(True, "xray", str(self.paths.state_dir / "bin" / "xray"), "Xray 26.2.6")

        env_clean = {k: v for k, v in os.environ.items() if k != "BASALT_COLAB_AUTO_INSTALL_XRAY"}
        with (
            mock.patch.dict(os.environ, env_clean, clear=True),
            mock.patch("basalt_colab.proxy_nodes.manager.find_proxy_core", side_effect=fake_find),
            mock.patch("basalt_colab.proxy_nodes.manager.install_latest_xray", side_effect=fake_install) as mock_dl,
        ):
            changed = threading.Event()
            mgr = ProxyNodeManager(self.paths, on_change=changed.set)
            mgr.startup()
            # Default startup MUST NOT perform silent background downloads
            mock_dl.assert_not_called()
            self.assertFalse(mgr.snapshot()["core"]["installing"])

            # Explicit opt-in install_core() triggers single-flight background install
            snap_mid = mgr.install_core()
            self.assertTrue(snap_mid["core"]["installing"])
            # Second concurrent call joins the exact same in-flight install
            snap_dup = mgr.install_core()
            self.assertTrue(snap_dup["core"]["installing"])

            gate.set()
            core = mgr._ensure_core_ready(wait_timeout=3.0)
            self.assertTrue(core.available)
            self.assertEqual(install_calls, 1)
            self.assertTrue(changed.wait(timeout=1.0))

            # Subsequent install_core() returns already_installed without downloading again
            snap_done = mgr.install_core()
            self.assertTrue(snap_done.get("already_installed"))
            self.assertEqual(install_calls, 1)
            mgr.shutdown()

    def test_opt_in_auto_install_env_preinstalls_non_blocking(self) -> None:
        install_calls = 0
        installed_flag = False
        gate = threading.Event()

        def fake_find(_paths: Paths | None = None) -> CoreInfo:
            if installed_flag:
                return CoreInfo(True, "xray", str(self.paths.state_dir / "bin" / "xray"), "Xray 26.2.6")
            return CoreInfo(False, None, "", "")

        def fake_install(_paths: Paths, *, logger: object = None, timeout: float = 60.0) -> CoreInfo:
            nonlocal install_calls, installed_flag
            install_calls += 1
            gate.wait(timeout=2.0)
            installed_flag = True
            return CoreInfo(True, "xray", str(self.paths.state_dir / "bin" / "xray"), "Xray 26.2.6")

        with (
            mock.patch.dict(os.environ, {"BASALT_COLAB_AUTO_INSTALL_XRAY": "1"}, clear=False),
            mock.patch("basalt_colab.proxy_nodes.manager.find_proxy_core", side_effect=fake_find),
            mock.patch("basalt_colab.proxy_nodes.manager.install_latest_xray", side_effect=fake_install),
        ):
            mgr = ProxyNodeManager(self.paths)
            t0 = time.monotonic()
            mgr.startup()
            self.assertLess(time.monotonic() - t0, 0.5)
            self.assertTrue(mgr.snapshot()["core"]["installing"])
            gate.set()
            core = mgr._ensure_core_ready(wait_timeout=3.0)
            self.assertTrue(core.available)
            self.assertEqual(install_calls, 1)
            mgr.shutdown()


class ControlNodesEndpointTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.paths = Paths(
            config_dir=base / "cfg",
            state_dir=base / "state",
            vm_dir=Path("basalt_colab/vm").resolve(),
        )
        self.paths.ensure_dirs()
        self.api_key = "test-secret-key-123"
        self.paths.key_file.write_text(self.api_key, encoding="utf-8")
        self.cfg = Config()
        self.manifest = load_manifest(self.paths.vm_dir)
        self.pn = ProxyNodeManager(self.paths, auto_install_core=False)
        self.pn.startup()

        class _SilentLogger:
            def log(self, _msg: str, echo: bool = True) -> None:
                pass

        self.srv = ProxyServer(("127.0.0.1", 0), Handler)
        self.srv.paths = self.paths
        self.srv.proxy_nodes = self.pn
        self.srv.mgr = Manager(
            self.paths,
            self.cfg,
            self.manifest,
            UsageLedger(self.paths.usage_file),
            _SilentLogger(),  # type: ignore[arg-type]
            proxy_nodes=self.pn,
        )
        self.pn.set_on_change(lambda: self.srv.mgr.bump_revisions(nodes=True))
        self.port = self.srv.server_port
        self.thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.thread.join(timeout=2)
        self.pn.shutdown()
        self._tmp.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, auth: bool = True) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        headers = {"Content-Type": "application/json"}
        if auth:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = json.dumps(body).encode("utf-8") if body is not None else None
        conn.request(method, path, body=payload, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", "replace")
        conn.close()
        return resp.status, json.loads(raw)

    def test_nodes_api_crud_status_summary_and_install_core(self) -> None:
        code, _ = self._req("GET", "/_control/nodes", auth=False)
        self.assertEqual(code, 401)

        code, data = self._req("GET", "/_control/nodes")
        self.assertEqual(code, 200)
        self.assertEqual(data["active_id"], "")
        self.assertEqual(data["nodes"], [])
        self.assertEqual(data["active"]["name"], "Direct (default)")

        code, st0 = self._req("GET", "/_control/status")
        self.assertEqual(code, 200)
        rev0 = st0["nodes_rev"]

        code, added = self._req(
            "POST",
            "/_control/nodes",
            {"action": "add", "uri": "http://198.51.100.77:10809#US-East", "activate": True},
        )
        self.assertEqual(code, 200)
        self.assertTrue(added["ok"])
        nid = added["added_id"]
        self.assertEqual(added["active_id"], nid)

        # Status endpoint embeds active proxy_node summary and increments nodes_rev
        code, st = self._req("GET", "/_control/status")
        self.assertEqual(code, 200)
        self.assertEqual(st["proxy_node"]["id"], nid)
        self.assertEqual(st["proxy_node"]["name"], "US-East")
        self.assertGreater(st["nodes_rev"], rev0)

        # Test endpoint (mocked external probe -> 0 network dependency)
        fake_probe = {
            "ok": True,
            "latency_ms": 128,
            "ip": "198.51.100.77",
            "country": "US",
            "region": "Virginia",
            "city": "Ashburn",
            "org": "AS15169",
            "colab_ok": True,
            "tested_at": 1798450000,
            "error": "",
        }
        with mock.patch("basalt_colab.proxy_nodes.manager._probe_exit_via_proxy", return_value=fake_probe):
            code, tested = self._req("POST", "/_control/nodes", {"action": "test", "id": nid})
            self.assertEqual(code, 200)
            self.assertEqual(tested["test"]["country"], "US")
            self.assertEqual(tested["nodes"][0]["last_test"]["latency_ms"], 128)

        # Explicit install_core action reuses active HTTP proxy node if configured
        done_evt = threading.Event()
        seen_proxy_urls: list[str | None] = []

        def fake_install(
            _paths: Paths,
            *,
            logger: object = None,
            timeout: float = 60.0,
            proxy_url: str | None = None,
        ) -> CoreInfo:
            seen_proxy_urls.append(proxy_url)
            done_evt.set()
            return CoreInfo(True, "xray", str(self.paths.state_dir / "bin" / "xray"), "Xray 26.2.6")

        with (
            mock.patch(
                "basalt_colab.proxy_nodes.manager.find_proxy_core",
                return_value=CoreInfo(False, None, "", ""),
            ),
            mock.patch("basalt_colab.proxy_nodes.manager.install_latest_xray", side_effect=fake_install),
        ):
            code, inst = self._req("POST", "/_control/nodes", {"action": "install_core"})
            self.assertEqual(code, 200)
            self.assertTrue(inst["ok"])
            self.assertTrue(done_evt.wait(timeout=2.0))
            self.assertEqual(seen_proxy_urls, ["http://198.51.100.77:10809"])

        # Select direct, then delete
        code, sel = self._req("POST", "/_control/nodes", {"action": "select", "id": ""})
        self.assertEqual(code, 200)
        self.assertEqual(sel["active_id"], "")

        code, deleted = self._req("POST", "/_control/nodes", {"action": "delete", "id": nid})
        self.assertEqual(code, 200)
        self.assertEqual(deleted["nodes"], [])


if __name__ == "__main__":
    unittest.main()
