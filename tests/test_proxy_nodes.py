"""Unit tests for basalt_colab.proxy_nodes URI parsing and Xray/sing-box core helpers."""
from __future__ import annotations

import hashlib
import io
import os
import tempfile
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

from basalt_colab.paths import Paths
from basalt_colab.proxy_nodes import (
    ProxyNodeError,
    build_singbox_config,
    build_xray_config,
    install_latest_xray,
    is_loopback_url,
    merge_no_proxy,
    parse_node_uri,
)
from basalt_colab.proxy_nodes.core import (
    _NoHttpsDowngradeRedirectHandler,
    _parse_xray_dgst_sha256,
    _resolve_latest_xray_tag,
    _xray_release_asset,
)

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


if __name__ == "__main__":
    unittest.main()
