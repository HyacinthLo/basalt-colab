#!/usr/bin/env python3
"""Shared zero-dependency utilities for Basalt VM staging, HTTP Range, and shell orchestration.

Imported by basalt_jobs.py, pfetch.py, stage_flash.py, and abliterate_basalt.py, and invoked
as a tiny CLI helper from boot.sh, build.sh, and serve.sh to eliminate inline Python heredocs.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import importlib.metadata
import json
import os
import shlex
import struct
import time
import tomllib
import urllib.parse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

HEADER_BYTES = 65536
GIB = 1024**3
MIB = 1024**2


def parse_basalt_header(data: bytes) -> tuple[int, list[dict[str, Any]]]:
    """Parses a 64 KiB BASALTMF v2/v3 header and validates single-part pack invariants."""
    if len(data) != HEADER_BYTES:
        raise ValueError(f"expected {HEADER_BYTES} header bytes, got {len(data)}")
    magic, version, n_sections, file_bytes, part, extra_parts = struct.unpack_from("<8sIIQBB", data, 0)
    if magic != b"BASALTMF" or version not in (2, 3):
        raise ValueError(f"bad basalt header: magic={magic!r} version={version}")
    if version == 3 and (part != 0 or extra_parts != 0):
        raise ValueError(
            f"multi-part BASALTMF v3 pack (part={part}, extra_parts={extra_parts}) is not supported for single-file G4 staging"
        )
    sections: list[dict[str, Any]] = []
    for i in range(n_sections):
        entry_off = 64 + i * 128
        if entry_off + 112 > len(data):
            raise ValueError("section table exceeds 64 KiB header")
        name_b, s_off, s_bytes, sha = struct.unpack_from("<64sQQ32s", data, entry_off)
        name = name_b.split(b"\x00", 1)[0].decode("utf-8")
        sections.append({
            "name": name,
            "offset": s_off,
            "bytes": s_bytes,
            "sha256": sha.hex(),
            "entry_off": entry_off,
        })
    return file_bytes, sections


def load_auth_headers(hdr_file: str | None = None, *, fallback_env: bool = False) -> dict[str, str]:
    """Loads HTTP auth headers from a curl `-H @file` header file (or optional HF_TOKEN env)."""
    headers: dict[str, str] = {}
    if hdr_file and os.path.isfile(hdr_file):
        with open(hdr_file, encoding="utf-8") as f:
            for line in f:
                raw = line.strip()
                if not raw:
                    continue
                if ":" in raw:
                    k, _, v = raw.partition(":")
                    if k.strip():
                        headers[k.strip()] = v.strip()
                else:
                    headers["Authorization"] = f"Bearer {raw}"
    if not headers and fallback_env:
        tok = os.environ.get("HF_TOKEN", "").strip()
        if tok:
            headers["Authorization"] = f"Bearer {tok}"
    return headers


def load_auth_header(auth_file: str | None = None) -> str | None:
    """Returns a single `Authorization: ...` header line from auth_file or HF_TOKEN env, or None."""
    hdrs = load_auth_headers(auth_file, fallback_env=True)
    for k, v in hdrs.items():
        if k.lower() == "authorization":
            return f"{k}: {v}"
    return None


def auth_header_to_dict(auth_header: str | None) -> dict[str, str]:
    if not auth_header:
        return {}
    k, _, v = auth_header.partition(":")
    if k.strip():
        return {k.strip(): v.strip()}
    return {}


def origin_of(url: str) -> tuple[str, str]:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme.lower(), parts.netloc.lower()


def resolve_redirect_url(
    url: str,
    *,
    auth_headers: Mapping[str, str] | None = None,
    user_agent: str = "basalt-vm/1.0",
    timeout: int = 30,
    max_hops: int = 8,
) -> tuple[str, bool]:
    """Resolves 30x redirects via `GET Range: bytes=0-0`, stripping auth on cross-origin hops."""
    cur = url
    orig_origin = origin_of(url)
    same_origin = True
    for _ in range(max_hops):
        parts = urllib.parse.urlsplit(cur)
        conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parts.netloc, timeout=timeout)
        req_hdrs = {"Range": "bytes=0-0", "User-Agent": user_agent}
        if same_origin and auth_headers:
            req_hdrs.update(auth_headers)
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        try:
            conn.request("GET", path, headers=req_hdrs)
            resp = conn.getresponse()
            resp.read()
            loc = resp.getheader("Location")
            if resp.status in (301, 302, 303, 307, 308) and loc:
                cur = urllib.parse.urljoin(cur, loc)
                if origin_of(cur) != orig_origin:
                    same_origin = False
                continue
            if resp.status not in (200, 206):
                raise RuntimeError(f"HTTP {resp.status} resolving {url}")
            return cur, same_origin
        finally:
            conn.close()
    return cur, same_origin


def fetch_range_bytes(
    url: str,
    start: int,
    length: int,
    *,
    auth_headers: Mapping[str, str] | None = None,
    timeout: int = 60,
    retries: int = 5,
    user_agent: str = "basalt-vm/1.0",
) -> bytes:
    """Fetches exact `[start, start + length)` bytes over HTTP Range with redirect auth isolation and retries."""
    start_i = int(start)
    length_i = int(length)
    end_i = start_i + length_i - 1
    last_err: Exception | None = None
    for attempt in range(max(1, int(retries))):
        try:
            resolved, same_origin = resolve_redirect_url(
                url, auth_headers=auth_headers, user_agent=user_agent, timeout=min(timeout, 30),
            )
            parts = urllib.parse.urlsplit(resolved)
            conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(parts.netloc, timeout=timeout)
            req_hdrs = {"Range": f"bytes={start_i}-{end_i}", "User-Agent": user_agent}
            if same_origin and auth_headers:
                req_hdrs.update(auth_headers)
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            try:
                conn.request("GET", path, headers=req_hdrs)
                resp = conn.getresponse()
                if resp.status == 206 or (resp.status == 200 and start_i == 0):
                    data = resp.read(length_i + 1)
                    if resp.status == 200 and len(data) > length_i:
                        data = data[:length_i]
                else:
                    resp.read()
                    raise RuntimeError(f"HTTP {resp.status} for range {start_i}-{end_i}")
            finally:
                conn.close()
            if len(data) != length_i:
                raise RuntimeError(f"short HTTP range read: got {len(data)} bytes, expected {length_i}")
            return data
        except Exception as e:
            last_err = e
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"HTTP range {start_i}-{end_i} failed after {retries} attempts: {last_err}")


def pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    """Writes all bytes at `offset` via `os.pwrite`, looping cleanly on POSIX short writes."""
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError("short os.pwrite() wrote 0 bytes")
        written += n


def verify_section_sha256(file_path: Path, rel_offset: int, length: int, expected_hex: str, name: str) -> None:
    """Streams a section from `file_path` and raises RuntimeError on SHA-256 mismatch."""
    if not expected_hex or expected_hex == "0" * 64:
        return
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        f.seek(rel_offset)
        rem = length
        while rem > 0:
            chunk = f.read(min(8 * MIB, rem))
            if not chunk:
                raise RuntimeError(f"unexpected EOF verifying {name}")
            h.update(chunk)
            rem -= len(chunk)
    got = h.hexdigest()
    if got != expected_hex:
        raise RuntimeError(f"SHA256 mismatch on {name}: expected {expected_hex}, got {got}")
    print(f"[stage] verified SHA256 ok: {name} ({length / MIB:.2f} MiB)", flush=True)


def render_serve_config(env: Mapping[str, str]) -> dict[str, Any]:
    """Builds the Basalt v0.12.0 v2 JSON server configuration from VM environment variables."""
    fam = env.get("MODEL_FAMILY", "deepseek41").strip().lower()
    is_m5 = fam == "mistral5-flash"
    ar = env.get("ANSWER_ROOM", "auto")
    spec = int(env.get("SPEC_MAX", "6"))
    max_running = int(env.get("MAX_RUNNING", "0"))
    kvr = env.get("KV_RESIDENT", "auto").strip().lower()
    model: dict[str, Any] = {
        "model": env.get("MODEL_PATH", "/mnt/ram/model.basalt"),
        "alias": env.get("MODEL_ALIAS", "DeepSeek-V4.1-Flash-1214-STQ-1.75"),
        "gpu": "0",
        "max-context": int(env.get("CTX", "262144")),
        "kv": env.get("KV_TYPE", "fp8"),
        "vision": env.get("VISION_MODE", "dynamic"),
        "spec": spec,
        "answer-room": int(ar) if ar.isdigit() else ar,
        "idle-unload": 0,
    }
    if is_m5:
        if kvr in ("", "auto", "host", "ram"):
            model["kv-resident"] = "host"
    else:
        model["draft-experts"] = int(env.get("DRAFT_EXPERTS", "32")) if spec > 0 else 0
    if max_running > 0:
        model["max-running"] = max_running
    sampling_raw = env.get("BASALT_SAMPLING_JSON", "").strip()
    if sampling_raw:
        for k, v in json.loads(sampling_raw).items():
            model[k] = v

    engine: dict[str, Any] = {
        "vram-reserve-mib": int(env.get("VRAM_RESERVE", "450")),
    }
    if int(env.get("RAM_BUDGET", "0")) > 0:
        engine["resident-budget-gib"] = int(env["RAM_BUDGET"])
    if int(env.get("POOL_WORKERS", "0")) > 0:
        engine["pool-workers"] = int(env["POOL_WORKERS"])
    rt = env.get("ROUTING_MODE", "exact").strip().lower()
    if not is_m5 and rt == "balanced":
        engine["route-prior"] = 0.1
        engine["route-tail-skip"] = 5
    if int(env.get("CONV_CACHE_MIB", "32768")) > 0:
        engine["conversation-cache-disk-mib"] = int(env.get("CONV_CACHE_MIB", "32768"))
        engine["conversation-cache-dir"] = env.get("CONV_CACHE_DIR", "/content/conv_cache")

    return {
        "version": 2,
        "models": [model],
        "engine": engine,
        "server": {
            "host": "127.0.0.1",
            "port": int(env.get("PORT", "18081")),
            "allowed-host": ["*"],
        },
    }


def _cmd_manifest_env(args: argparse.Namespace) -> None:
    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    fam = args.family.strip().lower()
    q = args.quant.strip().lower()
    models = m.get("models") or {}
    ms = models.get(fam) or models.get(m.get("default_model", "deepseek41")) or {}
    pinfo = (ms.get("packs") or {}).get(q) or {}
    pack_url = pinfo.get("url", "")
    ablit_url = os.environ.get("ABLIT_URL") or pinfo.get("abliteration_url") or ms.get("abliteration_url", "")
    ablit_sha = os.environ.get("ABLIT_SHA") or pinfo.get("abliteration_sha256") or ms.get("abliteration_sha256", "")
    for env_k, val in (
        ("ABLIT_URL", ablit_url),
        ("ABLIT_SHA", ablit_sha),
        ("MANIFEST_PACK_URL", pack_url),
    ):
        print(f"export {env_k}={shlex.quote(str(val))}")


def _cmd_build_env(args: argparse.Namespace) -> None:
    m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    vals = {
        "BASALT_REPO": m.get("basalt_repo", ""),
        "PIN_TAG": m.get("basalt_ref") or m.get("basalt_tag", ""),
        "PIN_COMMIT": m.get("basalt_commit", ""),
        "BASALT_MODELS": m.get("basalt_models") or "deepseek41,mistral5",
        "MANIFEST_PREBUILT_URL": m.get("prebuilt_url", ""),
        "MANIFEST_PREBUILT_SHA": m.get("prebuilt_sha256", ""),
    }
    for env_k, val in vals.items():
        print(f"{env_k}={shlex.quote(str(val))}")


def _cmd_uv_missing(args: argparse.Namespace) -> None:
    lock_path = Path(args.uv_lock)
    out_path = Path(args.out_file)
    lines: list[str] = []
    if lock_path.is_file():
        # Basalt v0.8.0+ serve/doctor.py enforces exact version parity against uv.lock for every project dep
        lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
        packages = lock.get("package", [])
        versions = {p["name"]: str(p.get("version", "")) for p in packages if "name" in p}
        project = next((p for p in packages if (p.get("source") or {}).get("virtual") == "."), None)
        if project is not None:
            for dep in project.get("dependencies", []):
                name = str(dep.get("name", "")).strip()
                ver = versions.get(name, "")
                if not name:
                    continue
                try:
                    have: str | None = importlib.metadata.version(name)
                except importlib.metadata.PackageNotFoundError:
                    have = None
                if have is None or (ver and have != ver):
                    lines.append(f"{name}=={ver}" if ver else name)
    out_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")


def _cmd_io_probe(args: argparse.Namespace) -> None:
    probe_path = args.path
    sz = 128 * MIB
    try:
        t0 = time.monotonic()
        fd = os.open(probe_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            buf = b"\x5a" * (4 * MIB)
            for _ in range(sz // len(buf)):
                os.write(fd, buf)
            os.fsync(fd)
        finally:
            os.close(fd)
        dt = max(time.monotonic() - t0, 1e-4)
        print(int((sz / float(MIB)) / dt))
    except OSError:
        print(0)
    finally:
        try:
            os.unlink(probe_path)
        except OSError:
            pass


def _unlink_quiet(p: str) -> None:
    if p and os.path.exists(p):
        try:
            os.unlink(p)
        except OSError:
            pass


def _cmd_ablit_check(args: argparse.Namespace) -> None:
    need = args.need == "1"
    skip_sha = 0
    still_need = 1 if need else 0

    if os.path.exists(args.inprog):
        try:
            dirty = Path(args.inprog).read_text(encoding="utf-8").strip()
        except OSError:
            dirty = ""
        _unlink_quiet(dirty)
        _unlink_quiet(args.inprog)
        _unlink_quiet(args.marker)

    if os.path.exists(args.marker):
        try:
            rec = json.loads(Path(args.marker).read_text(encoding="utf-8"))
        except Exception:
            rec = {}
        target = str(rec.get("target") or "")
        same = (
            need
            and bool(target)
            and os.path.isfile(target)
            and str(rec.get("scale", "")) == args.scale
            and str(rec.get("ablit_sha", "")) == args.sha
            and str(rec.get("model_url", "")) == args.url
        )
        if same:
            skip_sha = 1
            still_need = 0
        else:
            _unlink_quiet(target)
            _unlink_quiet(args.marker)

    print(f"SKIP_STAGE_SHA={skip_sha}")
    print(f"NEED_ABLIT={still_need}")


def _cmd_ablit_mark(args: argparse.Namespace) -> None:
    Path(args.marker).write_text(
        json.dumps({
            "target": args.target,
            "scale": args.scale,
            "ablit_sha": args.sha,
            "model_url": args.url,
            "tier": args.tier,
        }),
        encoding="utf-8",
    )


def _cmd_render_serve_config(args: argparse.Namespace) -> None:
    cfg = render_serve_config(os.environ)
    Path(args.out_json).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Basalt VM helper CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_me = sub.add_parser("manifest-env")
    p_me.add_argument("manifest")
    p_me.add_argument("--family", required=True)
    p_me.add_argument("--quant", required=True)
    p_me.set_defaults(func=_cmd_manifest_env)

    p_be = sub.add_parser("build-env")
    p_be.add_argument("manifest")
    p_be.set_defaults(func=_cmd_build_env)

    p_uv = sub.add_parser("uv-missing")
    p_uv.add_argument("uv_lock")
    p_uv.add_argument("out_file")
    p_uv.set_defaults(func=_cmd_uv_missing)

    p_io = sub.add_parser("io-probe")
    p_io.add_argument("path")
    p_io.set_defaults(func=_cmd_io_probe)

    p_ac = sub.add_parser("ablit-check")
    p_ac.add_argument("inprog")
    p_ac.add_argument("marker")
    p_ac.add_argument("need")
    p_ac.add_argument("scale")
    p_ac.add_argument("sha")
    p_ac.add_argument("url")
    p_ac.set_defaults(func=_cmd_ablit_check)

    p_am = sub.add_parser("ablit-mark")
    p_am.add_argument("marker")
    p_am.add_argument("target")
    p_am.add_argument("scale")
    p_am.add_argument("sha")
    p_am.add_argument("url")
    p_am.add_argument("tier")
    p_am.set_defaults(func=_cmd_ablit_mark)

    p_rs = sub.add_parser("render-serve-config")
    p_rs.add_argument("out_json")
    p_rs.set_defaults(func=_cmd_render_serve_config)

    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
