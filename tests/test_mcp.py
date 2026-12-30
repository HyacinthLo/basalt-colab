"""Unit and offline HTTP-server integration tests for Colab Remote MCP allocation and 12.35 CU/hr billing."""
from __future__ import annotations

import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from io import StringIO
from pathlib import Path
from typing import Any
from unittest import mock

from basalt_colab import allocator, cli, config, lifecycle, manifest, mcp
from basalt_colab.colab import Logger, load_session
from basalt_colab.paths import Paths
from basalt_colab.usage import UsageLedger

VM_DIR = Path(__file__).resolve().parent.parent / "basalt_colab" / "vm"


class _MockMcpState:
    def __init__(self) -> None:
        self.projects: list[str] = ["proj-denied", "proj-ok"]
        self.allowed_projects: set[str] = {"proj-ok"}
        self.require_token: str = "tok-initial"
        self.crm_calls: int = 0
        self.mcp_calls: list[dict[str, Any]] = []
        self.create_script: list[tuple[int, dict[str, Any]]] = []
        self.runtimes: list[dict[str, Any]] = []
        self.get_runtime_map: dict[str, dict[str, Any]] = {}
        self.deleted_names: list[str] = []


def _start_mock_server(state: _MockMcpState) -> tuple[http.server.ThreadingHTTPServer, str, str]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {state.require_token}":
                self._send_json(401, {"error": {"status": "UNAUTHENTICATED", "message": "expired"}})
                return
            state.crm_calls += 1
            self._send_json(200, {"projects": [{"projectId": p} for p in state.projects]})

        def do_POST(self) -> None:
            if self.headers.get("Authorization") != f"Bearer {state.require_token}":
                self._send_json(401, {"error": {"status": "UNAUTHENTICATED", "message": "expired"}})
                return
            qp = self.headers.get("X-Goog-User-Project", "")
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            params = body.get("params") or {}
            tool = params.get("name", "")
            args = params.get("arguments") or {}
            state.mcp_calls.append({"tool": tool, "args": args, "qp": qp})

            if qp not in state.allowed_projects:
                self._send_json(
                    403,
                    {"error": {"code": 403, "status": "PERMISSION_DENIED", "message": "USER_PROJECT_DENIED"}},
                )
                return

            if tool == "list_runtimes":
                self._send_json(200, {"jsonrpc": "2.0", "id": body.get("id", 1), "result": {
                    "isError": False,
                    "structuredContent": {"runtimes": list(state.runtimes)},
                }})
                return

            if tool == "create_runtime":
                if state.create_script:
                    code, payload = state.create_script.pop(0)
                    # Optional side-effect hook embedded as "_add_runtime" for deadline reconciliation tests.
                    add_rt = payload.pop("_add_runtime", None) if isinstance(payload, dict) else None
                    if isinstance(add_rt, dict):
                        state.runtimes.append(add_rt)
                    self._send_json(code, payload)
                    return
                rt = {
                    "name": "runtimes/g4-default",
                    "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
                    "connectionInfo": {
                        "url": "https://g4-default.proxy.test",
                        "token": "rt-secret-token",
                        "expireTime": "2030-01-01T01:00:00Z",
                    },
                }
                state.runtimes.append(rt)
                self._send_json(200, {"jsonrpc": "2.0", "id": body.get("id", 1), "result": {
                    "isError": False,
                    "structuredContent": rt,
                }})
                return

            if tool == "get_runtime":
                name = str(args.get("name") or "")
                rt = state.get_runtime_map.get(name) or next((r for r in state.runtimes if r.get("name") == name), None)
                if rt:
                    self._send_json(200, {"jsonrpc": "2.0", "id": body.get("id", 1), "result": {
                        "isError": False,
                        "structuredContent": rt,
                    }})
                else:
                    self._send_json(200, {"jsonrpc": "2.0", "id": body.get("id", 1), "result": {
                        "isError": True,
                        "content": [{"type": "text", "text": "NOT_FOUND"}],
                    }})
                return

            if tool == "delete_runtime":
                name = str(args.get("name") or "")
                state.deleted_names.append(name)
                state.runtimes = [r for r in state.runtimes if r.get("name") != name]
                self._send_json(200, {"jsonrpc": "2.0", "id": body.get("id", 1), "result": {
                    "isError": False,
                    "structuredContent": {},
                }})
                return

            self._send_json(400, {"error": {"message": f"unknown tool {tool}"}})

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}/mcp", f"http://127.0.0.1:{port}/v1/projects"


class TestColabMcpAndRates(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory(prefix="bcolab-mcp-")
        self.tmp = Path(self._td.name)
        self.p = Paths(config_dir=self.tmp / "cfg", state_dir=self.tmp / "state", vm_dir=VM_DIR)
        self.p.ensure_dirs()
        self.p.key_file.write_text("sk-ds41-testkey\n", encoding="utf-8")
        self.p.ssh_key.write_text("KEY\n", encoding="utf-8")
        self.man = manifest.load_manifest(VM_DIR)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_manifest_g4_rate_and_alloc_config(self) -> None:
        self.assertAlmostEqual(self.man.g4_cu_per_hour, 12.35, places=2)

        cfg = config.Config()
        self.assertEqual(cfg.colab.alloc_backend, "auto")
        self.assertEqual(cfg.colab.mcp_quota_project, "")
        self.assertIn("colab.alloc_backend", config.HOT_FIELDS)
        self.assertIn("colab.mcp_quota_project", config.HOT_FIELDS)
        self.assertEqual(config.config_meta()["alloc_backends"], ["auto", "mcp", "cli"])

        # Aliases, TOML round-trip, clearing via "-", and validation
        self.assertEqual(config.alloc_backend_value("mcp-first"), "auto")
        self.assertEqual(config.alloc_backend_value("mcp-only"), "mcp")
        self.assertEqual(config.alloc_backend_value("legacy"), "cli")
        self.assertIsNone(config.alloc_backend_value("bogus"))

        updated, key, val = config.set_config_value(cfg, "alloc_backend", "mcp")
        self.assertEqual((key, val), ("colab.alloc_backend", "mcp"))
        updated, key2, val2 = config.set_config_value(updated, "mcp_quota_project", "proj-12345")
        self.assertEqual((key2, val2), ("colab.mcp_quota_project", "proj-12345"))
        reparsed = config.parse_toml(config.dump_toml(updated))
        self.assertEqual(reparsed.colab.alloc_backend, "mcp")
        self.assertEqual(reparsed.colab.mcp_quota_project, "proj-12345")

        cleared, _, cval = config.set_config_value(reparsed, "mcp_quota_project", "-")
        self.assertEqual(cval, "")
        self.assertEqual(cleared.colab.mcp_quota_project, "")

        with self.assertRaises(config.ConfigError):
            config.set_config_value(cfg, "alloc_backend", "invalid")
        with self.assertRaises(config.ConfigError):
            config.set_config_value(cfg, "mcp_quota_project", "bad project\nheader")

        # Env overrides + BootOverrides + CLI parser
        with mock.patch.dict(
            os.environ,
            {"BASALT_COLAB_ALLOC_BACKEND": "cli", "BASALT_COLAB_MCP_QUOTA_PROJECT": "proj-env"},
            clear=False,
        ):
            env_cfg = config.apply_env_overrides(cfg)
            self.assertEqual(env_cfg.colab.alloc_backend, "cli")
            self.assertEqual(env_cfg.colab.mcp_quota_project, "proj-env")

        ov = config.BootOverrides.from_dict({"alloc_backend": "mcp"})
        self.assertEqual(ov.resolve_alloc_backend(cfg), "mcp")
        self.assertEqual(ov.apply_to(cfg).colab.alloc_backend, "mcp")
        ns = cli.build_parser().parse_args(["up", "--alloc-backend", "cli"])
        self.assertEqual(ns.alloc_backend, "cli")

    def test_mcp_error_classification_and_extract_structured(self) -> None:
        is_err, sc, txt = mcp.extract_structured({"error": {"code": -32000, "message": "boom"}})
        self.assertTrue(is_err)
        self.assertEqual(sc, {})
        self.assertIn("boom", txt)

        is_err2, sc2, _ = mcp.extract_structured({
            "result": {"isError": False, "content": [{"type": "text", "text": '{"name": "runtimes/abc"}'}]}
        })
        self.assertFalse(is_err2)
        self.assertEqual(sc2["name"], "runtimes/abc")

        # Crucial: MCP FAILED_PRECONDITION (and live server's bare "Precondition check failed.") is CAPACITY, NOT RATE_LIMIT
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(200, True, {}, "FAILED_PRECONDITION: Precondition check failed.")),
            mcp.McpErrorKind.CAPACITY,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(200, True, {}, "Precondition check failed.")),
            mcp.McpErrorKind.CAPACITY,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(200, True, {}, "DEADLINE_EXCEEDED: operation timed out")),
            mcp.McpErrorKind.DEADLINE,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(200, True, {}, "RESOURCE_EXHAUSTED: rate limit")),
            mcp.McpErrorKind.RATE_LIMIT,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(429, True, {}, "Too Many Requests")),
            mcp.McpErrorKind.RATE_LIMIT,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(403, True, {}, "PERMISSION_DENIED: USER_PROJECT_DENIED")),
            mcp.McpErrorKind.UNAVAILABLE_BACKEND,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(403, True, {}, "PERMISSION_DENIED: insufficient compute units")),
            mcp.McpErrorKind.PERMANENT,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(401, True, {}, "UNAUTHENTICATED")),
            mcp.McpErrorKind.AUTH,
        )
        self.assertIs(
            mcp.classify_mcp_error(mcp.McpCallResult(0, True, {}, "EXC: connection reset")),
            mcp.McpErrorKind.UNCERTAIN,
        )

    def test_find_colab_python_resolution(self) -> None:
        # Non-colab BASALT_COLAB_CLI (like offline fake_colab.py) returns None so tests never leak to real MCP
        with mock.patch.dict(os.environ, {"BASALT_COLAB_CLI": f"{sys.executable} -B fake_colab.py"}, clear=False):
            os.environ.pop("BASALT_COLAB_MCP_PYTHON", None)
            self.assertIsNone(mcp.find_colab_python())

        # Nonexistent explicit path returns None
        self.assertIsNone(mcp.find_colab_python(colab_exe=str(self.tmp / "nonexistent-colab")))

        # Script shebang extracts target Python cleanly (on POSIX and Windows Git Bash / text scripts)
        fake_py = self.tmp / "python3"
        fake_py.write_text("", encoding="utf-8")
        fake_colab_script = self.tmp / "colab"
        fake_colab_script.write_text(f"#!{fake_py}\nimport sys\n", encoding="utf-8")
        got_script = mcp.find_colab_python(colab_exe=str(fake_colab_script))
        self.assertIsNotNone(got_script)
        self.assertEqual(Path(got_script or "").resolve(), fake_py.resolve())

        # pip/uv space-safe wrapper script
        spaced_dir = self.tmp / "with space"
        spaced_dir.mkdir()
        spaced_py = spaced_dir / "python3"
        spaced_py.write_text("", encoding="utf-8")
        trampoline = self.tmp / "colab_trampoline"
        trampoline.write_text(f"#!/bin/sh\n'''exec' '{spaced_py}' \"$0\" \"$@\"\n' '''\n", encoding="utf-8")
        got_tramp = mcp.find_colab_python(colab_exe=str(trampoline))
        self.assertIsNotNone(got_tramp)
        self.assertEqual(Path(got_tramp or "").resolve(), spaced_py.resolve())

        # Windows .exe launcher: sibling python.exe and embedded #!...python.exe trailer
        win_venv = self.tmp / "win_venv"
        win_venv.mkdir()
        win_py = win_venv / "python.exe"
        win_py.write_bytes(b"MZ")
        win_colab = win_venv / "colab.exe"
        win_colab.write_bytes(b"MZ")
        got_sib = mcp.find_colab_python(colab_exe=str(win_colab))
        self.assertIsNotNone(got_sib)
        self.assertEqual(Path(got_sib or "").resolve(), win_py.resolve())

        win_bin = self.tmp / "win_bin"
        win_bin.mkdir()
        win_tramp = win_bin / "colab.exe"
        win_tramp.write_bytes(b"MZ\x00\x00#!" + str(win_py).encode("utf-8") + b"\r\nPK\x03\x04")
        got_embed = mcp.find_colab_python(colab_exe=str(win_tramp))
        self.assertIsNotNone(got_embed)
        self.assertEqual(Path(got_embed or "").resolve(), win_py.resolve())

        # Simulate Windows mode (IS_WIN=True) on text shebang scripts too
        with mock.patch.object(mcp, "IS_WIN", True):
            got_win_script = mcp.find_colab_python(colab_exe=str(fake_colab_script))
            self.assertIsNotNone(got_win_script)
            self.assertEqual(Path(got_win_script or "").resolve(), fake_py.resolve())

    def test_mcp_discovery_token_refresh_retries_handover_and_dual_teardown(self) -> None:
        state = _MockMcpState()
        # Pre-existing unrelated G4 runtime owned by another user session: must NEVER be hijacked!
        state.runtimes.append({
            "name": "runtimes/other-user-g4",
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
            "connectionInfo": {"url": "https://other.proxy.test", "token": "other-tok", "expireTime": "2030-01-01T01:00:00Z"},
        })
        # Script 3 create_runtime calls:
        # 1) FAILED_PRECONDITION (capacity -> new requestId)
        # 2) DEADLINE_EXCEEDED (must preserve requestId on call 3 + check list_runtimes)
        # 3) Success returning name without connectionInfo -> must fetch get_runtime!
        state.create_script = [
            (200, {"jsonrpc": "2.0", "id": 1, "result": {
                "isError": True,
                "content": [{"type": "text", "text": "FAILED_PRECONDITION: Precondition check failed."}],
            }}),
            (200, {"jsonrpc": "2.0", "id": 2, "result": {
                "isError": True,
                "content": [{"type": "text", "text": "DEADLINE_EXCEEDED: backend timed out"}],
            }}),
            (200, {"jsonrpc": "2.0", "id": 3, "result": {
                "isError": False,
                "structuredContent": {"name": "runtimes/g4-ours"},
            }}),
        ]
        rt_full = {
            "name": "runtimes/g4-ours",
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
            "connectionInfo": {
                "url": "https://g4-ours.proxy.test",
                "token": "rt-super-secret-token",
                "expireTime": "2030-01-01T01:00:00Z",
            },
        }
        state.get_runtime_map["runtimes/g4-ours"] = rt_full

        srv, m_url, c_url = _start_mock_server(state)
        try:
            # Token provider simulates 401 -> force_refresh -> valid token!
            state.require_token = "tok-refreshed"
            token_calls: list[bool] = []

            def fake_token_provider(force: bool) -> tuple[str, float | None]:
                token_calls.append(force)
                return ("tok-refreshed" if force else "tok-stale"), None

            registered: list[dict[str, Any]] = []
            refreshed: list[dict[str, Any]] = []

            def fake_register(sess: str, rt: dict[str, Any], accel: str, shape: str, base_eps: list[str]) -> dict[str, Any]:
                registered.append({"session": sess, "rt": rt, "accel": accel, "shape": shape})
                # Make runtime appear active on server for subsequent teardown verification.
                state.runtimes.append(rt)
                return {
                    "runtime_name": rt["name"],
                    "endpoint": "gpu-g4-reconciled-ep",
                    "session": sess,
                    "url": rt["connectionInfo"]["url"],
                    "expire_time": rt["connectionInfo"]["expireTime"],
                    "reconciled": True,
                }

            def fake_refresh(sess: str, conn: dict[str, Any]) -> bool:
                refreshed.append({"session": sess, "conn": conn})
                return True

            bridge = mcp.ColabCliBridge(
                python_exe=sys.executable,
                get_token_fn=fake_token_provider,
                register_fn=fake_register,
                refresh_fn=fake_refresh,
            )
            client = mcp.ColabMcpClient(bridge.get_access_token, endpoint_url=m_url, crm_endpoint_url=c_url)

            cfg = config.Config()
            logger = Logger(self.p, echo=False)
            ledger = UsageLedger(self.p.usage_file)
            mgr = lifecycle.Manager(self.p, cfg, self.man, ledger, logger)
            sess_dict: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}

            with (
                mock.patch.object(
                    allocator,
                    "prepare_mcp_client",
                    side_effect=lambda p, c: mcp.prepare_mcp_client(p, c, bridge=bridge, client=client),
                ),
                mock.patch.object(allocator, "colab_run", return_value=(0, "CLI_TAKEOVER_OK\n")),
                mock.patch.object(mgr, "_sleep_cancelable", return_value=None),
            ):
                ok = mgr._alloc_via_mcp(
                    cfg=cfg,
                    session=cfg.colab.session,
                    s=sess_dict,
                    alloc_backend="auto",
                    wait_gpu=True,
                    wait_limit_min=10.0,
                    alloc_start=0.0,
                    deadline=None,
                    max_attempts=None,
                    delay_scale=0.02,
                    baseline_endpoints=set(),
                )
            self.assertTrue(ok)
            # Token was auto-refreshed on first 401
            self.assertIn(True, token_calls)
            # Quota project auto-discovered ("proj-ok") and cached in mcp_state.json
            self.assertEqual(mcp.load_mcp_state(self.p).get("quota_project"), "proj-ok")
            # Second prepare_mcp_client reuses cached quota_project with 0 additional CRM calls!
            crm_before = state.crm_calls
            _, _, qp2, _ = mcp.prepare_mcp_client(self.p, cfg, bridge=bridge, client=client)
            self.assertEqual(qp2, "proj-ok")
            self.assertEqual(state.crm_calls, crm_before)

            # Verify create_runtime requestId semantics:
            # attempt 1 != attempt 2 (FAILED_PRECONDITION -> fresh UUID4)
            # attempt 2 == attempt 3 (DEADLINE_EXCEEDED -> identical UUID4 reused!)
            create_calls = [c for c in state.mcp_calls if c["tool"] == "create_runtime"]
            self.assertEqual(len(create_calls), 3)
            r1 = create_calls[0]["args"]["requestId"]
            r2 = create_calls[1]["args"]["requestId"]
            r3 = create_calls[2]["args"]["requestId"]
            self.assertNotEqual(r1, r2)
            self.assertEqual(r2, r3)

            # Pre-existing other-user-g4 was NOT hijacked; our runtime was fetched via get_runtime & registered
            self.assertEqual(len(registered), 1)
            self.assertEqual(registered[0]["rt"]["name"], "runtimes/g4-ours")
            self.assertEqual(sess_dict["mcp_runtime_name"], "runtimes/g4-ours")
            self.assertEqual(sess_dict["mcp_quota_project"], "proj-ok")
            self.assertEqual(sess_dict["mcp_endpoint"], "gpu-g4-reconciled-ep")

            # Verify ZERO secrets leaked into session.json or local log!
            saved = load_session(self.p) or {}
            self.assertNotIn("rt-super-secret-token", json.dumps(saved))
            self.assertNotIn("tok-refreshed", json.dumps(saved))
            log_text = self.p.log_file.read_text(encoding="utf-8") if self.p.log_file.exists() else ""
            self.assertNotIn("rt-super-secret-token", log_text)
            self.assertNotIn("tok-refreshed", log_text)

            # Proxy token refresh (>60 min sessions) calls get_runtime and updates bridge
            rt_refreshed = dict(rt_full, connectionInfo={
                "url": "https://g4-ours.proxy.test",
                "token": "rt-refreshed-tok-2",
                "expireTime": "2030-01-01T02:00:00Z",
            })
            state.get_runtime_map["runtimes/g4-ours"] = rt_refreshed
            self.assertTrue(mcp.refresh_mcp_session_token(self.p, sess_dict, logger, client=client, bridge=bridge))
            self.assertEqual(len(refreshed), 1)
            self.assertEqual(sess_dict["mcp_token_expires_at"], "2030-01-01T02:00:00Z")

            # Dual teardown: even if `colab sessions` no longer shows the session, stop_cloud()
            # checks MCP list_runtimes and calls delete_runtime for runtimes/g4-ours (leaving other-user-g4 intact!)
            with (
                mock.patch.object(allocator, "session_alive", return_value=False),
                mock.patch.object(allocator, "colab_usage", return_value=(100.0, 0.0)),
                mock.patch.object(
                    allocator,
                    "ensure_mcp_runtime_deleted",
                    side_effect=lambda p, s_arg, lg: mcp.ensure_mcp_runtime_deleted(
                        p, s_arg, lg, client=client, bridge=bridge, retry_sleep_s=0.0
                    ),
                ),
            ):
                still, cu, ran = lifecycle.stop_cloud(self.p, cfg, self.man, ledger, logger, sess_dict, "down")
            self.assertFalse(still)
            self.assertIsNotNone(cu)
            self.assertIsNotNone(ran)
            self.assertIn("runtimes/g4-ours", state.deleted_names)
            self.assertEqual([r["name"] for r in state.runtimes], ["runtimes/other-user-g4"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_deadline_reconciliation_orphan_guard_and_zero_leak_takeover_failure(self) -> None:
        state = _MockMcpState()
        state.require_token = "tok-ok"
        new_g4 = {
            "name": "runtimes/g4-reconciled",
            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
            "connectionInfo": {"url": "https://rec.proxy.test", "token": "tok-rec", "expireTime": "2030-01-01T01:00:00Z"},
        }
        state.create_script = [
            (200, {
                "jsonrpc": "2.0",
                "id": 1,
                "_add_runtime": new_g4,
                "result": {"isError": True, "content": [{"type": "text", "text": "DEADLINE_EXCEEDED"}]},
            }),
        ]
        srv, m_url, c_url = _start_mock_server(state)
        try:
            bridge = mcp.ColabCliBridge(
                python_exe=sys.executable,
                get_token_fn=lambda _f: ("tok-ok", None),
                register_fn=lambda sess, rt, _a, _s, _b: {
                    "runtime_name": rt["name"],
                    "endpoint": "ep-rec",
                    "session": sess,
                    "url": rt["connectionInfo"]["url"],
                    "expire_time": rt["connectionInfo"]["expireTime"],
                    "reconciled": True,
                },
            )
            client = mcp.ColabMcpClient(bridge.get_access_token, endpoint_url=m_url, crm_endpoint_url=c_url)
            cfg = config.Config()
            logger = Logger(self.p, echo=False)
            mgr = lifecycle.Manager(self.p, cfg, self.man, UsageLedger(self.p.usage_file), logger)

            # 1) DEADLINE_EXCEEDED reconciled via list_runtimes -> succeeds!
            s1: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}
            with (
                mock.patch.object(allocator, "prepare_mcp_client", return_value=(client, bridge, "proj-ok", 0)),
                mock.patch.object(allocator, "colab_run", return_value=(0, "CLI_TAKEOVER_OK\n")),
            ):
                self.assertTrue(mgr._alloc_via_mcp(
                    cfg=cfg, session=cfg.colab.session, s=s1, alloc_backend="auto",
                    wait_gpu=False, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                    max_attempts=2, delay_scale=0.02, baseline_endpoints=set(),
                ))
            self.assertEqual(s1["mcp_runtime_name"], "runtimes/g4-reconciled")

            # 2) Unexpected non-G4 runtime after DEADLINE_EXCEEDED -> orphan guard aborts immediately
            state.runtimes.clear()
            state.create_script = [
                (200, {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "_add_runtime": {
                        "name": "runtimes/t4-orphan",
                        "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                    },
                    "result": {"isError": True, "content": [{"type": "text", "text": "DEADLINE_EXCEEDED"}]},
                }),
            ]
            s2: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}
            with mock.patch.object(allocator, "prepare_mcp_client", return_value=(client, bridge, "proj-ok", 0)):
                with self.assertRaises(lifecycle.StartError) as ctx:
                    mgr._alloc_via_mcp(
                        cfg=cfg, session=cfg.colab.session, s=s2, alloc_backend="auto",
                        wait_gpu=False, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                        max_attempts=2, delay_scale=0.02, baseline_endpoints=set(),
                    )
            self.assertIn("runtimes/t4-orphan", str(ctx.exception))

            # 3) If colab exec takeover fails, runtime is immediately deleted via MCP (0 CU leak!)
            state.runtimes.clear()
            state.deleted_names.clear()
            s3: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}
            with (
                mock.patch.object(allocator, "prepare_mcp_client", return_value=(client, bridge, "proj-ok", 0)),
                mock.patch.object(allocator, "colab_run", return_value=(1, "session broken")),
            ):
                with self.assertRaises(lifecycle.StartError):
                    mgr._alloc_via_mcp(
                        cfg=cfg, session=cfg.colab.session, s=s3, alloc_backend="auto",
                        wait_gpu=False, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                        max_attempts=2, delay_scale=0.02, baseline_endpoints=set(),
                    )
            self.assertIn("runtimes/g4-default", state.deleted_names)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_auto_fallback_strict_mcp_and_doctor(self) -> None:
        cfg = config.Config()
        logger = Logger(self.p, echo=False)
        mgr = lifecycle.Manager(self.p, cfg, self.man, UsageLedger(self.p.usage_file), logger)
        s: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}

        # auto mode falls back cleanly (returns False) when MCP is unavailable
        with mock.patch.object(allocator, "prepare_mcp_client", side_effect=mcp.McpUnavailableError("no project")):
            res = mgr._alloc_via_mcp(
                cfg=cfg, session=cfg.colab.session, s=s, alloc_backend="auto",
                wait_gpu=False, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                max_attempts=2, delay_scale=0.02, baseline_endpoints=set(),
            )
        self.assertFalse(res)

        # strict mcp mode raises StartError instead of falling back
        with mock.patch.object(allocator, "prepare_mcp_client", side_effect=mcp.McpUnavailableError("no project")):
            with self.assertRaises(lifecycle.StartError):
                mgr._alloc_via_mcp(
                    cfg=cfg, session=cfg.colab.session, s=s, alloc_backend="mcp",
                    wait_gpu=False, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                    max_attempts=2, delay_scale=0.02, baseline_endpoints=set(),
                )

        # doctor output under auto (ready vs warn), cli (disabled), and strict mcp (fail)
        def run_doctor(alloc_backend: str, mcp_ret: tuple[bool, str]) -> tuple[int, str]:
            c = config.Config()
            c.colab.alloc_backend = alloc_backend
            buf = StringIO()
            rc = 0
            with (
                mock.patch.object(cli.shutil, "which", return_value="/usr/bin/ssh"),
                mock.patch.object(cli, "colab_present", return_value=True),
                mock.patch.object(cli, "colab_cmd", return_value=["/usr/bin/colab", "--auth", "oauth2"]),
                mock.patch.object(cli, "colab_version", return_value="0.8.0"),
                mock.patch.object(cli, "colab_usage", return_value=(100.0, 0.0)),
                mock.patch.object(cli, "mcp_doctor_status", return_value=mcp_ret),
                mock.patch.object(cli, "serve_running", return_value={"port": 18080, "pid": 123}),
                mock.patch("sys.stdout", buf),
            ):
                try:
                    cli.cmd_doctor(self.p, c, self.man)
                except SystemExit as exc:
                    rc = int(exc.code) if isinstance(exc.code, int) else 1
            return rc, buf.getvalue()

        rc1, out1 = run_doctor("auto", (True, "ready (quota_project=proj-ok, 0 active runtimes)"))
        self.assertEqual(rc1, 0)
        self.assertIn("Colab MCP", out1)
        self.assertIn("quota_project=proj-ok", out1)

        rc2, out2 = run_doctor("auto", (False, "no active GCP project"))
        self.assertEqual(rc2, 0)
        self.assertIn("will fall back to colab CLI", out2)

        rc3, out3 = run_doctor("mcp", (False, "no active GCP project"))
        self.assertEqual(rc3, 1)
        self.assertIn("unavailable", out3)

        rc4, out4 = run_doctor("cli", (False, "should not be called"))
        self.assertEqual(rc4, 0)
        self.assertIn("disabled (colab.alloc_backend = cli)", out4)

    def test_parent_oauth_refresh_caching_and_grace_period(self) -> None:
        import time
        from datetime import UTC, datetime

        calls: list[str] = []
        mode = {"step": 0}

        class OAuthHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                body = self.rfile.read(length).decode("utf-8")
                calls.append(body)
                mode["step"] += 1
                if mode["step"] == 1:
                    self.send_response(500)
                    self.end_headers()
                    self.wfile.write(b'{"error":"server_error"}')
                    return
                if mode["step"] == 2:
                    raw = json.dumps({
                        "access_token": "tok-fresh-1",
                        "expires_in": 3600,
                        "refresh_token": "rt-rotated-1",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                raw = b'{"error":"invalid_grant","error_description":"revoked"}'
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OAuthHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            oauth_base: dict[str, Any] = {
                "token_uri": f"http://127.0.0.1:{port}/token",
                "client_id": "cid-test",
                "client_secret": "csec-test",
                "refresh_token": "rt-orig",
                "token": "tok-old",
                "expiry": datetime.fromtimestamp(time.time() + 90.0, tz=UTC).isoformat().replace("+00:00", "Z"),
            }
            # 1) Retries transient HTTP 500 and succeeds, updating token + rotated refresh_token
            tok, exp_ts, updated = mcp.refresh_oauth_token_http(oauth_base, attempts=2)
            self.assertEqual(tok, "tok-fresh-1")
            self.assertIsNotNone(exp_ts)
            self.assertEqual(updated["refresh_token"], "rt-rotated-1")
            self.assertEqual(len(calls), 2)

            # 2) invalid_grant raises McpAuthError immediately (no useless retry)
            with self.assertRaises(mcp.McpAuthError):
                mcp.refresh_oauth_token_http(oauth_base, attempts=3)
            self.assertEqual(len(calls), 3)

            # 3) ColabCliBridge reads keyring purely locally, caches in memory, and keeps grace-period token on soft error
            bridge = mcp.ColabCliBridge(python_exe=sys.executable, paths=self.p)
            bridge_actions: list[str] = []

            def fake_run_bridge(payload: dict[str, Any], timeout: float = 25.0, attempts: int = 2) -> dict[str, Any]:
                act = str(payload.get("action"))
                bridge_actions.append(act)
                if act == "read_oauth_json":
                    return {"ok": True, "raw": json.dumps(oauth_base)}
                if act == "write_oauth_json":
                    return {"ok": True, "saved": True}
                raise AssertionError(f"unexpected bridge action {act}")

            with (
                mock.patch.object(bridge, "_run_bridge", side_effect=fake_run_bridge),
                mock.patch.object(mcp, "refresh_oauth_token_http", side_effect=mcp.McpUnavailableError("offline")) as m_ref,
            ):
                # Token has ~90s remaining (> OAUTH_GRACE_MARGIN_S=30s): proactive refresh fails softly, returns old token
                got_tok, _ = bridge.get_access_token(force_refresh=False)
                self.assertEqual(got_tok, "tok-old")
                self.assertEqual(m_ref.call_count, 1)
                self.assertEqual(bridge_actions, ["read_oauth_json"])

                # force_refresh=True must NOT swallow refresh failure
                with self.assertRaises(mcp.McpUnavailableError):
                    bridge.get_access_token(force_refresh=True)

            # Healthy valid token (> TOKEN_REFRESH_MARGIN_S) hits memory cache with 0 subprocess spawns
            oauth_valid = dict(
                oauth_base,
                token="tok-valid-cached",
                expiry=datetime.fromtimestamp(time.time() + 1800.0, tz=UTC).isoformat().replace("+00:00", "Z"),
            )
            bridge2 = mcp.ColabCliBridge(python_exe=sys.executable, paths=self.p)
            calls2: list[str] = []

            def fake_run_bridge2(payload: dict[str, Any], timeout: float = 25.0, attempts: int = 2) -> dict[str, Any]:
                calls2.append(str(payload.get("action")))
                return {"ok": True, "raw": json.dumps(oauth_valid)}

            with mock.patch.object(bridge2, "_run_bridge", side_effect=fake_run_bridge2):
                self.assertEqual(bridge2.get_access_token()[0], "tok-valid-cached")
                self.assertEqual(bridge2.get_access_token()[0], "tok-valid-cached")
            self.assertEqual(calls2, ["read_oauth_json"])

            # Verify ColabCliBridge._run_bridge sets COLAB_CLI_REQUEST_TIMEOUT safety net and no list_assignments in bridge script
            self.assertNotIn("list_assignments", mcp._BRIDGE_SCRIPT)
            seen_env: dict[str, str] = {}

            class _FakeProc:
                returncode = 0

                def communicate(self, data: bytes, timeout: float = 0.0) -> tuple[bytes, bytes]:
                    return b'{"ok": true}\n', b""

            def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
                seen_env.update(kwargs.get("env") or {})
                return _FakeProc()

            with mock.patch.object(mcp.subprocess, "Popen", side_effect=fake_popen):
                bridge2._run_bridge({"action": "write_oauth_json", "raw": "{}"}, attempts=1)
            self.assertEqual(seen_env.get("COLAB_CLI_REQUEST_TIMEOUT"), "15")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_reconcile_runtime_endpoint_and_skip_token_when_present(self) -> None:
        resp_state = {"mode": "url_match"}

        class AssignHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                if resp_state["mode"] == "error":
                    self.send_response(503)
                    self.end_headers()
                    return
                if resp_state["mode"] == "url_match":
                    body = ")]}'\n" + json.dumps({
                        "assignments": [
                            {"endpoint": "ep-other", "runtimeProxyInfo": {"url": "https://other.test"}},
                            {"endpoint": "ep-match", "runtimeProxyInfo": {"url": "https://ours.test"}},
                        ]
                    })
                else:
                    body = ")]}'\n" + json.dumps({
                        "assignments": [
                            {"endpoint": "ep-old", "runtimeProxyInfo": {"url": "https://old.test"}},
                            {"endpoint": "ep-new-only", "runtimeProxyInfo": {"url": "https://alt.test"}},
                        ]
                    })
                raw = body.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), AssignHandler)
        port = srv.server_address[1]
        a_url = f"http://127.0.0.1:{port}/tun/m/assignments"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            rt = {
                "name": "runtimes/rt-123",
                "connectionInfo": {"url": "https://ours.test", "token": "t"},
            }
            # 1) XSSI prefix stripped + exact proxy URL match
            self.assertEqual(
                mcp.reconcile_runtime_endpoint(rt, token="tok", assignments_url=a_url, timeout=3.0),
                ("ep-match", True),
            )
            # 2) Single new endpoint outside baseline_endpoints
            resp_state["mode"] = "new_only"
            self.assertEqual(
                mcp.reconcile_runtime_endpoint(
                    rt, token="tok", baseline_endpoints={"ep-old"}, assignments_url=a_url, timeout=3.0
                ),
                ("ep-new-only", True),
            )
            # 3) HTTP error falls back non-fatally to rt_id
            resp_state["mode"] = "error"
            with mock.patch.object(mcp.time, "sleep", return_value=None):
                self.assertEqual(
                    mcp.reconcile_runtime_endpoint(rt, token="tok", assignments_url=a_url, timeout=3.0),
                    ("rt-123", False),
                )
            # 4) connectionInfo.endpoint short-circuits both HTTP and token lookup in register_session
            rt_ep = {
                "name": "runtimes/rt-direct",
                "connectionInfo": {"url": "https://direct.test", "token": "t", "endpoint": "ep-direct"},
            }
            bridge = mcp.ColabCliBridge(python_exe=sys.executable, paths=self.p)
            with (
                mock.patch.object(bridge, "get_access_token", side_effect=AssertionError("should not fetch token")),
                mock.patch.object(bridge, "_run_bridge", return_value={"ok": True, "endpoint": "ep-direct", "reconciled": True}) as m_br,
            ):
                res = bridge.register_session("s1", rt_ep)
            self.assertEqual(res["endpoint"], "ep-direct")
            self.assertTrue(m_br.call_args.args[0]["reconciled"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_alloc_via_mcp_retries_transient_bridge_errors_and_handover_sets_allocated_ts(self) -> None:
        cfg = config.Config()
        logger = Logger(self.p, echo=False)
        mgr = lifecycle.Manager(self.p, cfg, self.man, UsageLedger(self.p.usage_file), logger)

        # 1) alloc_via_mcp survives 3 transient McpUnavailableError calls, then succeeds on 4th
        rt_ok = {
            "name": "runtimes/g4-ok",
            "connectionInfo": {"url": "https://ok.test", "token": "t", "expireTime": "2030-01-01T00:00:00Z"},
        }
        client_mock = mock.Mock()
        client_mock.list_runtimes.return_value = (True, [], "")
        client_mock.create_runtime.side_effect = [
            mcp.McpUnavailableError("blip 1"),
            mcp.McpUnavailableError("blip 2"),
            mcp.McpUnavailableError("blip 3"),
            mcp.McpCallResult(200, False, rt_ok, ""),
        ]
        bridge_mock = mock.Mock()
        bridge_mock.register_session.return_value = {
            "runtime_name": "runtimes/g4-ok",
            "endpoint": "ep-ok",
            "expire_time": "2030-01-01T00:00:00Z",
            "reconciled": True,
        }
        s1: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}
        with (
            mock.patch.object(allocator, "prepare_mcp_client", return_value=(client_mock, bridge_mock, "proj-ok", 0)),
            mock.patch.object(allocator, "colab_run", return_value=(0, "CLI_TAKEOVER_OK\n")),
            mock.patch.object(mgr, "_sleep_cancelable", return_value=None),
        ):
            self.assertTrue(mgr._alloc_via_mcp(
                cfg=cfg, session=cfg.colab.session, s=s1, alloc_backend="auto",
                wait_gpu=True, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                max_attempts=None, delay_scale=0.02, baseline_endpoints=set(),
            ))
        self.assertEqual(client_mock.create_runtime.call_count, 4)

        # 2) 4 consecutive transient bridge errors fall back to CLI in auto mode (False), raise in strict mcp mode
        client_fail = mock.Mock()
        client_fail.list_runtimes.return_value = (True, [], "")
        client_fail.create_runtime.side_effect = mcp.McpUnavailableError("persistent timeout")
        with (
            mock.patch.object(allocator, "prepare_mcp_client", return_value=(client_fail, bridge_mock, "proj-ok", 0)),
            mock.patch.object(mgr, "_sleep_cancelable", return_value=None),
        ):
            self.assertFalse(mgr._alloc_via_mcp(
                cfg=cfg, session=cfg.colab.session, s=dict(s1), alloc_backend="auto",
                wait_gpu=True, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                max_attempts=None, delay_scale=0.02, baseline_endpoints=set(),
            ))
            with self.assertRaises(lifecycle.StartError):
                mgr._alloc_via_mcp(
                    cfg=cfg, session=cfg.colab.session, s=dict(s1), alloc_backend="mcp",
                    wait_gpu=True, wait_limit_min=10.0, alloc_start=0.0, deadline=None,
                    max_attempts=None, delay_scale=0.02, baseline_endpoints=set(),
                )

        # 3) handover_mcp_runtime sets allocated_ts BEFORE register_session and retries both register & exec once
        s2: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}
        bridge_retry = mock.Mock()
        bridge_retry.register_session.side_effect = [
            mcp.McpUnavailableError("ipc hiccup"),
            {"endpoint": "ep-retry", "expire_time": "2030-01-01T00:00:00Z", "reconciled": True},
        ]
        with (
            mock.patch.object(allocator.time, "sleep", return_value=None),
            mock.patch.object(
                allocator,
                "colab_run",
                side_effect=[(1, "warming up"), (0, "CLI_TAKEOVER_OK\n")],
            ) as m_exec,
        ):
            allocator.handover_mcp_runtime(
                paths=self.p,
                logger=logger,
                client=client_mock,
                bridge=bridge_retry,
                quota_project="proj-ok",
                session=cfg.colab.session,
                s=s2,
                rt=rt_ok,
                baseline_endpoints=set(),
                check_stop=lambda: None,
            )
        self.assertGreater(float(s2.get("allocated_ts") or 0.0), 100.0)
        self.assertEqual(bridge_retry.register_session.call_count, 2)
        self.assertEqual(m_exec.call_count, 2)

        # Even if handover aborts immediately inside register_session, allocated_ts is already persisted
        s3: dict[str, Any] = {"name": cfg.colab.session, "stages": {}, "t0": 100.0}
        bridge_boom = mock.Mock()
        bridge_boom.register_session.side_effect = mcp.McpUnavailableError("bridge dead")
        client_del = mock.Mock()
        client_del.delete_runtime.return_value = mcp.McpCallResult(200, False, {}, "")
        with mock.patch.object(allocator.time, "sleep", return_value=None):
            with self.assertRaises(mcp.McpUnavailableError):
                allocator.handover_mcp_runtime(
                    paths=self.p,
                    logger=logger,
                    client=client_del,
                    bridge=bridge_boom,
                    quota_project="proj-ok",
                    session=cfg.colab.session,
                    s=s3,
                    rt=rt_ok,
                    baseline_endpoints=set(),
                    check_stop=lambda: None,
                )
        self.assertGreater(float(s3.get("allocated_ts") or 0.0), 100.0)
        saved_s3 = load_session(self.p) or {}
        self.assertGreater(float(saved_s3.get("allocated_ts") or 0.0), 100.0)
        client_del.delete_runtime.assert_called_once()


if __name__ == "__main__":
    unittest.main()
