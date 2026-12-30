#!/usr/bin/env python3
"""Adaptive 2-tier staging for large .basalt packs (e.g. Mistral 5 Flash 227.62 GiB).

Tiers (selected automatically unless --tier overrides):
  1. nvme-direct : If a writable local disk has >= (pack_size + 12 GiB) free, download full .basalt directly.
  2. ld_preload  : Compile zero-dependency libbasalt_vfile.so (dlopen libcurl.so.4) backed by local head+tail
                   cache (~21.2 GiB) + parallel HTTPS Range streaming for `experts` (0 tmpfs used,
                   sparse-VA mmap overlay for GGUF header/tail).

Writes <work_dir>/stage_env.sh exporting:
  FLASH_STAGE_TIER, FLASH_PACK_PATH, FLASH_LD_PRELOAD, FLASH_VFILE_CONFIG,
  FLASH_HEADER_PATH, FLASH_GGUF_TARGET_PATH, FLASH_GGUF_BASE_OFFSET
"""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import os
import shlex
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path

_VM_DIR = os.path.dirname(os.path.abspath(__file__))
if _VM_DIR not in sys.path:
    sys.path.insert(0, _VM_DIR)

from _basalt_pack import (  # noqa: E402
    GIB,
    HEADER_BYTES,
    MIB,
    auth_header_to_dict,
    load_auth_header,
    parse_basalt_header,
    pwrite_all,
    verify_section_sha256,
)
from _basalt_pack import (  # noqa: E402
    fetch_range_bytes as _fetch_range_bytes,
)
from _basalt_pack import (  # noqa: E402
    resolve_redirect_url as _resolve_redirect_url,
)


def resolve_redirect_url(url: str, auth_header: str | None) -> tuple[str, bool]:
    """Resolve 30x redirect chain once, stripping Authorization cross-origin."""
    return _resolve_redirect_url(
        url,
        auth_headers=auth_header_to_dict(auth_header),
        user_agent="basalt-stage/1.0",
        timeout=20,
    )


def fetch_range_bytes(url: str, start: int, length: int, auth_header: str | None) -> bytes:
    return _fetch_range_bytes(
        url,
        start,
        length,
        auth_headers=auth_header_to_dict(auth_header),
        timeout=30,
        retries=5,
        user_agent="basalt-stage/1.0",
    )


def _find_pfetch_c() -> str | None:
    if os.name != "posix":
        return None
    env_bin = os.environ.get("PFETCH_C_BIN")
    if env_bin is not None:
        val = env_bin.strip()
        if val.lower() in ("", "0", "none", "off", "false", "disabled"):
            return None
        return val if (os.path.isfile(val) and os.access(val, os.X_OK)) else None
    for cand in ("/content/basalt/pfetch_c", os.path.join(_VM_DIR, "pfetch_c")):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _try_pfetch_c_range(
    url: str,
    remote_start: int,
    length: int,
    tmp_path: Path,
    auth_header: str | None,
    auth_file: str | None,
    conns: int,
    chunk_bytes: int,
    label: str,
) -> bool:
    pfetch_bin = _find_pfetch_c()
    if not pfetch_bin or any(c in url or c in str(tmp_path) for c in ("\t", "\n", "\r")):
        return False
    import tempfile

    hdr_path = auth_file if (auth_file and os.path.isfile(auth_file)) else ""
    tmp_hdr: str | None = None
    tsv_path: str | None = None
    try:
        if not hdr_path and auth_header:
            hfd, tmp_hdr = tempfile.mkstemp(prefix="stage_hdr_", suffix=".txt")
            os.chmod(tmp_hdr, 0o600)
            with os.fdopen(hfd, "w", encoding="utf-8") as hf:
                hf.write(auth_header.strip() + "\n")
            hdr_path = tmp_hdr
        tfd, tsv_path = tempfile.mkstemp(prefix="stage_plan_", suffix=".tsv")
        with os.fdopen(tfd, "w", encoding="utf-8") as tf:
            tf.write(f"{url}\t{hdr_path}\t{tmp_path}\t{length}\t{remote_start}\t0\t{length}\traw\n")
        chunk_mb = max(1, chunk_bytes // MIB)
        workers = max(1, min(conns, 64))
        cmd = [
            pfetch_bin,
            tsv_path,
            "--workers", str(workers),
            "--chunk-mb", str(chunk_mb),
            "--tag", f"stage-{label}",
        ]
        rc = subprocess.run(cmd).returncode
        if rc == 0:
            return True
        if rc == 125:
            return False
        raise RuntimeError(f"pfetch_c failed for {label} (rc={rc})")
    finally:
        for p in (tsv_path, tmp_hdr):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass


def parallel_download_range(
    url: str,
    remote_start: int,
    length: int,
    dest_path: Path,
    auth_header: str | None,
    conns: int = 16,
    chunk_bytes: int = 16 * MIB,
    label: str = "range",
    auth_file: str | None = None,
) -> None:
    """Download [remote_start, remote_start + length) into dest_path (0-based) with persistent Keep-Alive Range."""
    if dest_path.is_file() and dest_path.stat().st_size == length:
        print(f"[stage] {label}: reusing existing {dest_path} ({length / GIB:.2f} GiB)", flush=True)
        return
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
    if length >= 64 * MIB:
        ok_c = False
        try:
            ok_c = _try_pfetch_c_range(
                url, remote_start, length, tmp_path, auth_header, auth_file, conns, chunk_bytes, label
            )
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        if ok_c:
            os.replace(tmp_path, dest_path)
            return
    with open(tmp_path, "wb") as f:
        f.truncate(length)

    resolved, same_origin = resolve_redirect_url(url, auth_header)
    lock = threading.Lock()
    state: dict[str, object] = {
        "url": resolved,
        "same_origin": same_origin,
        "done": 0,
        "t0": time.monotonic(),
        "last_log": 0.0,
    }

    tasks = []
    pos = 0
    while pos < length:
        n = min(chunk_bytes, length - pos)
        tasks.append((pos, n))
        pos += n

    fd = os.open(str(tmp_path), os.O_WRONLY)
    ssl_ctx = ssl.create_default_context()
    tls_local = threading.local()
    active_conns: list[http.client.HTTPConnection] = []

    def _close_thread_conn() -> None:
        conn = getattr(tls_local, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass
            tls_local.conn = None
            tls_local.key = None

    def _get_thread_conn(scheme: str, netloc: str) -> http.client.HTTPConnection:
        key = (scheme, netloc)
        conn = getattr(tls_local, "conn", None)
        if conn is not None and getattr(tls_local, "key", None) == key:
            return conn
        _close_thread_conn()
        if scheme == "https":
            conn = http.client.HTTPSConnection(netloc, timeout=60, context=ssl_ctx)
        else:
            conn = http.client.HTTPConnection(netloc, timeout=60)
        tls_local.conn = conn
        tls_local.key = key
        with lock:
            active_conns.append(conn)
        return conn

    def refresh_url(bad_url: str) -> tuple[str, bool]:
        with lock:
            if state["url"] != bad_url:
                return str(state["url"]), bool(state["same_origin"])
            new_url, new_so = resolve_redirect_url(url, auth_header)
            state["url"] = new_url
            state["same_origin"] = new_so
            return new_url, new_so

    def fetch_one(local_off: int, n: int) -> None:
        r_start = remote_start + local_off
        r_end = r_start + n - 1
        for attempt in range(6):
            with lock:
                cur_url = str(state["url"])
                cur_so = bool(state["same_origin"])
            parts = urllib.parse.urlsplit(cur_url)
            hdrs = {
                "Range": f"bytes={r_start}-{r_end}",
                "User-Agent": "basalt-stage/1.0",
                "Connection": "keep-alive",
            }
            if cur_so and auth_header:
                k, _, v = auth_header.partition(":")
                hdrs[k.strip()] = v.strip()
            path = parts.path + (f"?{parts.query}" if parts.query else "")
            try:
                conn = _get_thread_conn(parts.scheme, parts.netloc)
                conn.request("GET", path, headers=hdrs)
                resp = conn.getresponse()
                valid_status = resp.status == 206 or (resp.status == 200 and r_start == 0)
                if valid_status:
                    written = 0
                    while written < n:
                        buf = resp.read(min(1024 * 1024, n - written))
                        if not buf:
                            break
                        pwrite_all(fd, buf, local_off + written)
                        written += len(buf)
                    if resp.will_close or written != n:
                        _close_thread_conn()
                    if written == n:
                        with lock:
                            done = int(state["done"]) + n  # type: ignore[arg-type]
                            state["done"] = done
                            now = time.monotonic()
                            if now - float(state["last_log"]) >= 5.0 or done == length:  # type: ignore[arg-type]
                                state["last_log"] = now
                                dt = max(now - float(state["t0"]), 1e-3)  # type: ignore[arg-type]
                                pct = 100.0 * done / max(length, 1)
                                rate = done / dt / MIB
                                print(
                                    f"[stage] {label}: {done / GIB:.2f}/{length / GIB:.2f} GiB "
                                    f"({pct:.1f}%) @ {rate:.0f} MiB/s",
                                    flush=True,
                                )
                        return
                elif resp.status in (401, 403, 410, 301, 302, 303, 307, 308):
                    resp.read()
                    _close_thread_conn()
                    refresh_url(cur_url)
                else:
                    resp.read()
                    _close_thread_conn()
            except (TimeoutError, OSError, http.client.HTTPException):
                _close_thread_conn()
            time.sleep(min(0.2 * (2**attempt), 4.0))
        raise RuntimeError(f"failed to download {label} range {r_start}-{r_end}")

    ok = False
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(conns, len(tasks)))) as ex:
            futs = [ex.submit(fetch_one, lo, ln) for lo, ln in tasks]
            for fut in futs:
                fut.result()
        ok = True
    finally:
        for conn in active_conns:
            try:
                conn.close()
            except OSError:
                pass
        os.close(fd)
        if not ok:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass

    os.replace(tmp_path, dest_path)


def probe_nvme_direct(need_bytes: int) -> Path | None:
    """Find a writable local filesystem with >= need_bytes + 12 GiB free."""
    need_with_margin = need_bytes + 12 * GIB
    candidates: list[tuple[int, str]] = []
    seen_devs: set[int] = set()
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8").splitlines()
    except OSError:
        mounts = []
    for line in mounts:
        parts = line.split()
        if len(parts) < 3:
            continue
        _dev, mnt, fstype = parts[0], parts[1], parts[2]
        if fstype not in ("ext4", "xfs", "btrfs", "overlay"):
            continue
        if mnt.startswith(("/proc", "/sys", "/dev", "/run", "/mnt/ram")):
            continue
        if not os.access(mnt, os.W_OK):
            continue
        try:
            st_dev = os.stat(mnt).st_dev
            if st_dev in seen_devs:
                continue
            seen_devs.add(st_dev)
            usage = shutil.disk_usage(mnt)
            if usage.free >= need_with_margin:
                candidates.append((usage.free, mnt))
        except OSError:
            continue
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return Path(candidates[0][1]) / "basalt_flash_direct"


def compile_vfile_so(src_c: Path, out_so: Path) -> None:
    if out_so.is_file() and out_so.stat().st_mtime >= src_c.stat().st_mtime:
        return
    out_so.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", str(src_c), "-o", str(out_so), "-ldl", "-lpthread"]
    print(f"[stage] compiling {out_so.name}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_selftest(vpath: Path, so_path: Path, cfg_path: Path, expected_total: int, exp_off: int) -> None:
    env = os.environ.copy()
    env["LD_PRELOAD"] = str(so_path)
    env["BASALT_VFILE_CONFIG"] = str(cfg_path)
    env["BASALT_VFILE_LOG"] = "1"
    code = f"""
import mmap, os, time
p = {str(vpath)!r}
st = os.stat(p)
assert st.st_size == {expected_total}, f"size mismatch: {{st.st_size}} != {expected_total}"
fd = os.open(p, os.O_RDONLY)
hdr = os.pread(fd, 65536, 0)
assert hdr[:8] == b"BASALTMF", f"bad magic {{hdr[:8]!r}}"
mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
assert mm[:8] == b"BASALTMF", "mmap head mismatch"
mm.close()
t0 = time.monotonic()
probe = os.pread(fd, 4 * 1024 * 1024, {exp_off})
dt = max(time.monotonic() - t0, 1e-6)
assert len(probe) == 4 * 1024 * 1024
os.close(fd)
print(f"[selftest] PASS size={{st.st_size}} mmap=ok 4MiB_stream={{4.0/dt:.1f}} MiB/s")
"""
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def _merge_page_spans(spans: list[tuple[int, int]], total_bytes: int, merge_gap: int = 2 * MIB) -> list[tuple[int, int]]:
    """Page-align [lo, hi) spans to 4096 B boundaries and merge overlapping or nearby spans."""
    if not spans:
        return []
    aligned = sorted((lo & ~4095, min(total_bytes, (hi + 4095) & ~4095)) for lo, hi in spans if hi > lo)
    merged: list[tuple[int, int]] = [aligned[0]]
    for lo, hi in aligned[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + merge_gap:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _stage_ablit_overlay(
    url: str,
    hdr_bytes: bytes,
    meta_bytes: bytes,
    npz_path: Path,
    scale: float,
    ram_dir: Path,
    auth_header: str | None,
    auth_file: str | None,
    conns: int,
) -> tuple[Path, Path, list[tuple[int, int, int]]]:
    """Download only the target tensors edited by abliteration into a compact RAM file (~1.5-2.5 GiB)."""
    import json
    import tempfile

    import abliterate_basalt as ab  # type: ignore[import-not-found]

    _, secs = ab.parse_basalt_header(hdr_bytes)
    meta = json.loads(meta_bytes)
    _dim, _q0, _q1, plan = ab.build_plan_from_meta(
        "virtual.basalt", secs, meta, str(npz_path), scale_mult=scale, data_file="virtual.basalt", data_base_offset=0
    )

    # Deduplicate by (abs_off, nb) while preserving deterministic ascending offset order.
    uniq: dict[tuple[int, int], str] = {}
    for _real, name, _gt, _ne0, _ne1, abs_off, nb, _sc in plan:
        uniq.setdefault((int(abs_off), int(nb)), str(name))
    ordered = sorted((abs_off, nb, name) for (abs_off, nb), name in uniq.items())

    entries: list[dict[str, object]] = []
    overlays: list[tuple[int, int, int]] = []
    cur_off = 0
    for abs_off, nb, name in ordered:
        cur_off = (cur_off + 63) & ~63
        entries.append({"name": name, "abs_off": abs_off, "bytes": nb, "file_off": cur_off})
        overlays.append((abs_off, nb, cur_off))
        cur_off += nb
    total_ov = cur_off

    ram_dir.mkdir(parents=True, exist_ok=True)
    ov_path = ram_dir / "ablit_tensors.bin"
    tmp_ov = ov_path.with_suffix(".bin.part")
    manifest_path = ram_dir / "ablit_manifest.json"

    print(
        f"[stage] compact abliteration overlay: {len(entries)} tensors, {total_ov / GIB:.2f} GiB -> {ov_path}",
        flush=True,
    )

    pfetch_bin = _find_pfetch_c()
    fetched_c = False
    if pfetch_bin and total_ov > 0 and not any(c in url or c in str(tmp_ov) for c in ("\t", "\n", "\r")):
        hdr_path = auth_file if (auth_file and os.path.isfile(auth_file)) else ""
        tmp_hdr: str | None = None
        tsv_path: str | None = None
        try:
            if not hdr_path and auth_header:
                hfd, tmp_hdr = tempfile.mkstemp(prefix="stage_ov_hdr_", suffix=".txt")
                os.chmod(tmp_hdr, 0o600)
                with os.fdopen(hfd, "w", encoding="utf-8") as hf:
                    hf.write(auth_header.strip() + "\n")
                hdr_path = tmp_hdr
            tfd, tsv_path = tempfile.mkstemp(prefix="stage_ov_plan_", suffix=".tsv")
            with os.fdopen(tfd, "w", encoding="utf-8") as tf:
                for abs_off, nb, foff in overlays:
                    tf.write(f"{url}\t{hdr_path}\t{tmp_ov}\t{total_ov}\t{abs_off}\t{foff}\t{nb}\traw\n")
            rc = subprocess.run([
                pfetch_bin, tsv_path,
                "--workers", str(max(1, min(conns, 96))),
                "--chunk-mb", "32",
                "--tag", "stage-ablit-overlay",
            ]).returncode
            if rc == 0:
                fetched_c = True
            elif rc != 125:
                tmp_ov.unlink(missing_ok=True)
                raise RuntimeError(f"pfetch_c failed for abliteration overlay (rc={rc})")
        finally:
            for p in (tsv_path, tmp_hdr):
                if p:
                    try:
                        os.unlink(p)
                    except OSError:
                        pass

    if not fetched_c:
        with open(tmp_ov, "wb") as f:
            f.truncate(total_ov)
        fd = os.open(str(tmp_ov), os.O_WRONLY)
        try:
            for abs_off, nb, foff in overlays:
                data = fetch_range_bytes(url, abs_off, nb, auth_header)
                pwrite_all(fd, data, foff)
        except BaseException:
            os.close(fd)
            tmp_ov.unlink(missing_ok=True)
            raise
        os.close(fd)

    os.replace(tmp_ov, ov_path)
    manifest_path.write_text(
        json.dumps({"data_file": str(ov_path), "entries": entries}, indent=1),
        encoding="utf-8",
    )
    return ov_path, manifest_path, overlays


def main() -> int:
    ap = argparse.ArgumentParser(description="Adaptive 2-tier staging for large .basalt packs.")
    ap.add_argument("--url", required=True, help="Remote HTTPS URL of the .basalt pack")
    ap.add_argument("--work-dir", required=True, help="Directory for cache, config, and stage_env.sh")
    ap.add_argument("--filename", default="Mistral-5-Flash-Preview-MXFP4.basalt")
    ap.add_argument("--tier", choices=["auto", "nvme-direct", "ld_preload"], default="auto")
    ap.add_argument("--subconns", type=int, default=4, help="Parallel sub-connections per large HTTP pread (1..8)")
    ap.add_argument("--conns", type=int, default=64, help="Parallel connections for local cache downloads")
    ap.add_argument("--auth-file", default="", help="Optional file containing Authorization header or HF token")
    ap.add_argument("--skip-sha256", action="store_true", help="Skip SHA256 verification of local sections")
    ap.add_argument("--ablit-npz", default="", help="Optional abliteration edit .npz for compact RAM tensor overlay")
    ap.add_argument("--ablit-scale", type=float, default=1.0, help="Abliteration scale multiplier (0 disables overlay)")
    ap.add_argument("--ram-dir", default="", help="Optional tmpfs directory for compact abliteration tensor overlay")
    ap.add_argument("--full-tail", action="store_true", help="Force legacy full tail.bin disk cache instead of HTTP gguf streaming")
    ap.add_argument("--vfile-src", default=str(Path(__file__).resolve().parent / "basalt_vfile.c"))
    args = ap.parse_args()

    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    auth_header = load_auth_header(args.auth_file or None)

    print(f"[stage] inspecting 64 KiB header: {args.url}", flush=True)
    hdr_bytes = fetch_range_bytes(args.url, 0, HEADER_BYTES, auth_header)
    total_bytes, sections = parse_basalt_header(hdr_bytes)
    print(f"[stage] pack size: {total_bytes / GIB:.2f} GiB ({total_bytes} B), sections={len(sections)}", flush=True)
    for s in sections:
        off = int(s["offset"])  # type: ignore[arg-type]
        sz = int(s["bytes"])  # type: ignore[arg-type]
        print(f"  - {str(s['name']):24s} off={off / GIB:7.3f} GiB  size={sz / GIB:7.3f} GiB", flush=True)

    exp_sec = next((s for s in sections if s["name"] == "experts"), None)
    if exp_sec is None:
        raise RuntimeError("pack has no 'experts' section")

    chosen_tier = args.tier
    direct_dir: Path | None = None
    if chosen_tier in ("auto", "nvme-direct"):
        direct_dir = probe_nvme_direct(total_bytes)
        if direct_dir is not None:
            chosen_tier = "nvme-direct"
        elif chosen_tier == "nvme-direct":
            raise RuntimeError(f"no local mount has >= {(total_bytes + 12 * GIB) / GIB:.1f} GiB free for nvme-direct")
        else:
            chosen_tier = "ld_preload"

    print(f"[stage] selected tier: {chosen_tier}", flush=True)

    env_path = work / "stage_env.sh"
    if chosen_tier == "nvme-direct":
        if direct_dir is None:
            raise RuntimeError("nvme-direct selected without target directory")
        direct_dir.mkdir(parents=True, exist_ok=True)
        pack_path = direct_dir / args.filename
        parallel_download_range(
            args.url, 0, total_bytes, pack_path, auth_header,
            conns=max(args.conns, 64), chunk_bytes=64 * MIB, label="full-pack",
            auth_file=args.auth_file or None,
        )
        if not args.skip_sha256:
            for s in sections:
                if s["name"] == "experts":
                    continue
                verify_section_sha256(pack_path, int(s["offset"]), int(s["bytes"]), str(s["sha256"]), str(s["name"]))  # type: ignore[arg-type]
        env_text = (
            f"export FLASH_STAGE_TIER={shlex.quote('nvme-direct')}\n"
            f"export FLASH_PACK_PATH={shlex.quote(str(pack_path))}\n"
            f"export FLASH_LD_PRELOAD=''\n"
            f"export FLASH_VFILE_CONFIG=''\n"
            f"export FLASH_HEADER_PATH={shlex.quote(str(pack_path))}\n"
            f"export FLASH_META_PATH=''\n"
            f"export FLASH_META_BASE_OFFSET=0\n"
            f"export FLASH_ABLIT_MANIFEST=''\n"
            f"export FLASH_OVERLAY_PATH=''\n"
            f"export FLASH_GGUF_TARGET_PATH={shlex.quote(str(pack_path))}\n"
            f"export FLASH_GGUF_BASE_OFFSET=0\n"
        )
        env_path.write_text(env_text, encoding="utf-8")
        print(f"[stage] ready (nvme-direct): {pack_path}", flush=True)
        return 0

    # Tier 2 (ld_preload): stream both `experts` and `gguf` over persistent Keep-Alive HTTPS (96 workers),
    # caching only tiny metadata/tokenizer/layout spans (~27 MiB) locally + optional compact RAM abliteration overlay (~2 GiB).
    cache_dir = work / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    exp_off = int(exp_sec["offset"])  # type: ignore[arg-type]
    exp_len = int(exp_sec["bytes"])  # type: ignore[arg-type]
    exp_end = exp_off + exp_len
    gguf_sec = next((s for s in sections if s["name"] == "gguf"), None)
    meta_sec = next((s for s in sections if s["name"] == "meta"), None)
    stream_gguf = (not args.full_tail) and (gguf_sec is not None) and (meta_sec is not None)

    head_path = cache_dir / "head.bin"
    tail_path = cache_dir / "tail.bin"
    meta_path = tail_path
    meta_base_off = exp_end
    ov_path: Path | None = None
    manifest_path: Path | None = None
    overlays: list[tuple[int, int, int]] = []
    region_lines: list[str] = []
    local_bytes = 0
    http_bytes = 0

    if stream_gguf:
        assert meta_sec is not None
        # Collect all small non-bulk spans (header + everything except experts & gguf)
        small_spans: list[tuple[int, int]] = [(0, exp_off)]
        for s in sections:
            if s["name"] in ("experts", "gguf"):
                continue
            s_off = int(s["offset"])  # type: ignore[arg-type]
            s_bytes = int(s["bytes"])  # type: ignore[arg-type]
            if s_off + s_bytes <= exp_off:
                continue
            small_spans.append((s_off, s_off + s_bytes))
        # Ensure tail padding after the last section is covered by the final MAP span
        last_small_end = max(hi for _, hi in small_spans)
        if last_small_end < total_bytes and (total_bytes - last_small_end) <= 4 * MIB:
            small_spans.append((last_small_end, total_bytes))
        map_spans = _merge_page_spans(small_spans, total_bytes)
        # Keep the first span anchored at [0, exp_off) so head_path never spills into experts
        if map_spans[0][1] > exp_off:
            map_spans[0] = (0, exp_off)

        map_files: list[tuple[int, int, Path]] = []
        for idx, (lo, hi) in enumerate(map_spans):
            mp = head_path if idx == 0 else (cache_dir / f"meta_{idx}.bin")
            lbl = "head(header+tokenizer)" if idx == 0 else f"meta_span_{idx}"
            parallel_download_range(
                args.url, lo, hi - lo, mp, auth_header,
                conns=4, label=lbl, auth_file=args.auth_file or None,
            )
            map_files.append((lo, hi, mp))
            local_bytes += hi - lo

        if not args.skip_sha256:
            for s in sections:
                if s["name"] in ("experts", "gguf"):
                    continue
                s_off = int(s["offset"])  # type: ignore[arg-type]
                s_bytes = int(s["bytes"])  # type: ignore[arg-type]
                s_sha = str(s["sha256"])
                s_name = str(s["name"])
                for lo, hi, mp in map_files:
                    if s_off >= lo and s_off + s_bytes <= hi:
                        verify_section_sha256(mp, s_off - lo, s_bytes, s_sha, s_name)
                        break

        # Build contiguous alternating MAP + HTTP region list covering [0, total_bytes)
        cursor = 0
        for lo, hi, mp in map_files:
            if lo > cursor:
                region_lines.append(f"HTTP {cursor} {lo - cursor} {args.url}")
                http_bytes += lo - cursor
            region_lines.append(f"MAP {lo} {hi - lo} {mp}")
            cursor = hi
        if cursor < total_bytes:
            region_lines.append(f"HTTP {cursor} {total_bytes - cursor} {args.url}")
            http_bytes += total_bytes - cursor

        m_off = int(meta_sec["offset"])  # type: ignore[arg-type]
        m_bytes = int(meta_sec["bytes"])  # type: ignore[arg-type]
        for lo, hi, mp in map_files:
            if m_off >= lo and m_off + m_bytes <= hi:
                meta_path = mp
                meta_base_off = lo
                break

        if args.ablit_npz and os.path.isfile(args.ablit_npz) and args.ablit_scale > 0.0:
            with open(meta_path, "rb") as mf:
                mf.seek(m_off - meta_base_off)
                raw_meta = mf.read(m_bytes)
            ram_dir = Path(args.ram_dir) if args.ram_dir else (
                Path("/mnt/ram/stage_flash") if os.path.isdir("/mnt/ram") and os.access("/mnt/ram", os.W_OK) else cache_dir
            )
            ov_path, manifest_path, overlays = _stage_ablit_overlay(
                args.url, hdr_bytes, raw_meta, Path(args.ablit_npz), args.ablit_scale,
                ram_dir, auth_header, args.auth_file or None, max(args.conns, 64),
            )
            local_bytes += ov_path.stat().st_size
    else:
        tail_len = total_bytes - exp_end
        parallel_download_range(
            args.url, 0, exp_off, head_path, auth_header,
            conns=4, label="head(header+tokenizer)", auth_file=args.auth_file or None,
        )
        parallel_download_range(
            args.url, exp_end, tail_len, tail_path, auth_header,
            conns=max(args.conns, 64), chunk_bytes=32 * MIB, label="tail(layout+gguf+meta)",
            auth_file=args.auth_file or None,
        )
        if not args.skip_sha256:
            for s in sections:
                if s["name"] == "experts":
                    continue
                s_off = int(s["offset"])  # type: ignore[arg-type]
                s_bytes = int(s["bytes"])  # type: ignore[arg-type]
                s_sha = str(s["sha256"])
                s_name = str(s["name"])
                if s_off + s_bytes <= exp_off:
                    verify_section_sha256(head_path, s_off, s_bytes, s_sha, s_name)
                elif s_off >= exp_end:
                    verify_section_sha256(tail_path, s_off - exp_end, s_bytes, s_sha, s_name)
        region_lines = [
            f"MAP 0 {exp_off} {head_path}",
            f"HTTP {exp_off} {exp_len} {args.url}",
            f"MAP {exp_end} {tail_len} {tail_path}",
        ]
        local_bytes = exp_off + tail_len
        http_bytes = exp_len

    so_path = work / "libbasalt_vfile.so"
    compile_vfile_so(Path(args.vfile_src), so_path)

    vdir = work / "virtual"
    vdir.mkdir(parents=True, exist_ok=True)
    vpath = vdir / args.filename
    vpath.touch(exist_ok=True)

    cfg_path = work / "vfile.conf"
    cfg_lines = [
        f"VPATH {vpath}",
        f"SIZE {total_bytes}",
        f"SUBCONNS {args.subconns}",
        "PREFETCH 64 32 128",
        *region_lines,
    ]
    if ov_path is not None:
        for abs_off, nb, foff in overlays:
            cfg_lines.append(f"OVERLAY {abs_off} {nb} {foff} {ov_path}")
    if args.auth_file and os.path.isfile(args.auth_file):
        cfg_lines.append(f"AUTH_FILE {Path(args.auth_file).resolve()}")
    cfg_path.write_text("\n".join(cfg_lines) + "\n", encoding="utf-8")

    run_selftest(vpath, so_path, cfg_path, total_bytes, exp_off)

    gguf_target = str(ov_path) if ov_path is not None else str(tail_path)
    gguf_base = 0 if ov_path is not None else exp_end
    env_text = (
        f"export FLASH_STAGE_TIER={shlex.quote('ld_preload')}\n"
        f"export FLASH_PACK_PATH={shlex.quote(str(vpath))}\n"
        f"export FLASH_LD_PRELOAD={shlex.quote(str(so_path))}\n"
        f"export FLASH_VFILE_CONFIG={shlex.quote(str(cfg_path))}\n"
        f"export FLASH_HEADER_PATH={shlex.quote(str(head_path))}\n"
        f"export FLASH_META_PATH={shlex.quote(str(meta_path))}\n"
        f"export FLASH_META_BASE_OFFSET={meta_base_off}\n"
        f"export FLASH_ABLIT_MANIFEST={shlex.quote(str(manifest_path) if manifest_path else '')}\n"
        f"export FLASH_OVERLAY_PATH={shlex.quote(str(ov_path) if ov_path else '')}\n"
        f"export FLASH_GGUF_TARGET_PATH={shlex.quote(gguf_target)}\n"
        f"export FLASH_GGUF_BASE_OFFSET={gguf_base}\n"
    )
    env_path.write_text(env_text, encoding="utf-8")
    print(
        f"[stage] ready (ld_preload): {vpath} "
        f"(local/RAM cache {local_bytes / GIB:.2f} GiB, HTTP stream {http_bytes / GIB:.2f} GiB, overlays={len(overlays)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
