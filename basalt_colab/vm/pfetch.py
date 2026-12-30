"""Parallel HTTP Range fetcher with optional streaming C transcode (zero third-party deps).

Usage:
  python3 pfetch.py JOBS.json [--workers 64] [--chunk-mb 128] [--log FILE] [--tag NAME]
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

_VM_DIR = os.path.dirname(os.path.abspath(__file__))
if _VM_DIR not in sys.path:
    sys.path.insert(0, _VM_DIR)

from _basalt_pack import load_auth_headers, pwrite_all, resolve_redirect_url  # noqa: E402

_PFETCH_C_NO_LIBCURL_RC = 125


def resolve(url: str, hdr: str | None) -> tuple[str, bool]:
    """Resolves 30x redirects once, tracking whether the final URL stays on the original origin."""
    return resolve_redirect_url(
        url,
        auth_headers=load_auth_headers(hdr),
        user_agent="basalt-pfetch/1.0",
        timeout=30,
    )


def find_pfetch_c() -> str | None:
    """Locate compiled pfetch_c helper binary on POSIX hosts (unless explicitly disabled)."""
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


def _can_use_pfetch_c(jobs: list[dict[str, Any]]) -> bool:
    if not jobs:
        return False
    for j in jobs:
        for field in (str(j.get("url", "")), str(j.get("hdr") or ""), str(j.get("dest", ""))):
            if "\t" in field or "\n" in field or "\r" in field:
                return False
        tc = j.get("transcode")
        if tc is not None:
            mode = str(tc.get("mode", ""))
            if mode not in ("q6k_to_q5k", "q6k_to_q4k"):
                return False
            if int(tc.get("src_row_bytes", 0)) != 210:
                return False
            want_dst_rb = 176 if mode == "q6k_to_q5k" else 144
            if int(tc.get("dst_row_bytes", 0)) != want_dst_rb:
                return False
            if os.path.basename(str(tc.get("bin", ""))) != "engram_transcode":
                return False
    return True


def _run_pfetch_c(
    pfetch_bin: str,
    jobs: list[dict[str, Any]],
    workers: int,
    chunk_mb: int,
    log_path: str | None,
    tag: str,
) -> int:
    fd, tsv_path = tempfile.mkstemp(prefix="pfetch_plan_", suffix=".tsv")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            for j in jobs:
                tc = j.get("transcode")
                mode = str(tc["mode"]) if tc else "raw"
                dsize = -1 if j.get("dest_size") is None else int(j["dest_size"])
                hdr = str(j.get("hdr") or "")
                tf.write(
                    f"{j['url']}\t{hdr}\t{j['dest']}\t{dsize}\t"
                    f"{int(j.get('src_off', 0))}\t{int(j.get('dest_off', 0))}\t"
                    f"{int(j['size'])}\t{mode}\n"
                )
        cmd = [
            pfetch_bin,
            tsv_path,
            "--workers", str(workers),
            "--chunk-mb", str(chunk_mb),
            "--tag", tag,
        ]
        if log_path:
            cmd.extend(["--log", log_path])
        proc = subprocess.Popen(cmd)
        prev_term = signal.getsignal(signal.SIGTERM)
        prev_int = signal.getsignal(signal.SIGINT)

        def _forward_sig(signum: int, _frame: Any) -> None:
            try:
                proc.terminate()
            except OSError:
                pass
            raise SystemExit(128 + signum)

        try:
            signal.signal(signal.SIGTERM, _forward_sig)
            signal.signal(signal.SIGINT, _forward_sig)
            return int(proc.wait())
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
    finally:
        try:
            os.unlink(tsv_path)
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--log")
    ap.add_argument("--tag", default="pfetch")
    a = ap.parse_args()

    with open(a.jobs, encoding="utf-8") as jf:
        jobs = json.load(jf)
    for j in jobs:
        if not j.get("hdr") and os.environ.get("HF_HDR") and "huggingface.co" in j["url"]:
            j["hdr"] = os.environ["HF_HDR"]

    pfetch_bin = find_pfetch_c()
    if pfetch_bin and _can_use_pfetch_c(jobs):
        rc = _run_pfetch_c(pfetch_bin, jobs, a.workers, a.chunk_mb, a.log, a.tag)
        if rc == 0:
            return
        if rc != _PFETCH_C_NO_LIBCURL_RC:
            sys.exit(rc)

    log = open(a.log, "a", encoding="utf-8") if a.log else sys.stdout
    lk = threading.Lock()
    resolve_locks: dict[str, threading.Lock] = {}

    def say(s: str) -> None:
        with lk:
            log.write(time.strftime("%H:%M:%S ") + a.tag + " " + s + "\n")
            log.flush()

    dest_fds: dict[str, int] = {}
    try:
        t0 = time.time()
        resolved_cache: dict[str, tuple[str, bool, int]] = {}  # orig_url -> (final_url, same_origin, gen)

        seen_dest: set[tuple[str, int | None]] = set()
        for j in jobs:
            key = (j["dest"], j.get("dest_size"))
            if key not in seen_dest:
                seen_dest.add(key)
                fd = os.open(j["dest"], os.O_WRONLY | os.O_CREAT, 0o644)
                if j.get("dest_size") is not None and os.fstat(fd).st_size != j["dest_size"]:
                    os.ftruncate(fd, j["dest_size"])
                if not j.get("transcode") and j["dest"] not in dest_fds:
                    dest_fds[j["dest"]] = fd
                else:
                    os.close(fd)
            elif not j.get("transcode") and j["dest"] not in dest_fds:
                dest_fds[j["dest"]] = os.open(j["dest"], os.O_WRONLY | os.O_CREAT, 0o644)

        q: queue.Queue[tuple[int, int, int]] = queue.Queue()
        chunk = a.chunk_mb << 20
        total = 0
        for i, j in enumerate(jobs):
            s0 = j.get("src_off", 0)
            tc = j.get("transcode")
            if tc:
                srb = int(tc["src_row_bytes"])
                if srb <= 0 or j["size"] % srb != 0:
                    sys.exit(f"pfetch.py: transcode job size {j['size']} is not divisible by src_row_bytes {srb}")
                j_chunk = max(srb, (chunk // srb) * srb)
            else:
                j_chunk = chunk
            for s in range(s0, s0 + j["size"], j_chunk):
                q.put((i, s, min(s + j_chunk, s0 + j["size"])))
            total += j["size"]

        done = [0]
        errors: list[tuple[int, int, int]] = []

        def url_of(i: int, *, refresh_gen: int | None = None) -> tuple[str, bool, int]:
            u = jobs[i]["url"]
            with lk:
                cur = resolved_cache.get(u)
                if cur is not None and (refresh_gen is None or cur[2] != refresh_gen):
                    return cur
                rlk = resolve_locks.setdefault(u, threading.Lock())
            with rlk:
                with lk:
                    cur = resolved_cache.get(u)
                    if cur is not None and (refresh_gen is None or cur[2] != refresh_gen):
                        return cur
                    next_gen = (cur[2] + 1) if cur is not None else 1
                for attempt in range(5):
                    try:
                        final_u, same_orig = resolve(u, jobs[i].get("hdr"))
                        entry = (final_u, same_orig, next_gen)
                        with lk:
                            resolved_cache[u] = entry
                        return entry
                    except Exception as e:
                        say(f"resolve retry {os.path.basename(u.split('?')[0])}: {e!r}")
                        time.sleep(2**attempt)
                return u, True, next_gen

        def worker() -> None:
            while True:
                try:
                    i, s, e = q.get_nowait()
                except queue.Empty:
                    return
                j = jobs[i]
                tc = j.get("transcode")
                expected_bytes = e - s
                if tc:
                    srb = int(tc["src_row_bytes"])
                    drb = int(tc["dst_row_bytes"])
                    row_off = (s - j.get("src_off", 0)) // srb
                    nrows = expected_bytes // srb
                    off = j.get("dest_off", 0) + row_off * drb
                else:
                    nrows = 0
                    off = j.get("dest_off", 0) + s - j.get("src_off", 0)

                for attempt in range(8):
                    u, same_orig, gen = url_of(i)
                    curl_cmd = [
                        "curl", "-sf",
                        "--connect-timeout", "20",
                        "--speed-limit", "1000000",
                        "--speed-time", "30",
                    ]
                    if same_orig and j.get("hdr"):
                        curl_cmd.extend(["-H", f"@{j['hdr']}"])
                    curl_cmd.extend(["-r", f"{s}-{e - 1}", u])

                    curl_rc = -1
                    sink_rc = -1
                    if tc:
                        sink_cmd = [
                            str(tc["bin"]),
                            "--mode", str(tc["mode"]),
                            "--rows", str(nrows),
                            "--out", j["dest"],
                            "--offset", str(off),
                        ]
                        p_curl = subprocess.Popen(curl_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                        assert p_curl.stdout is not None
                        p_sink = subprocess.Popen(sink_cmd, stdin=p_curl.stdout, stderr=subprocess.DEVNULL)
                        p_curl.stdout.close()
                        sink_rc = p_sink.wait()
                        curl_rc = p_curl.wait()
                    else:
                        dest_fd = dest_fds[j["dest"]]
                        p_curl = subprocess.Popen(curl_cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                        assert p_curl.stdout is not None
                        got = 0
                        try:
                            while True:
                                buf = p_curl.stdout.read(4 << 20)
                                if not buf:
                                    break
                                if got + len(buf) > expected_bytes:
                                    p_curl.kill()
                                    got = -1
                                    break
                                pwrite_all(dest_fd, buf, off + got)
                                got += len(buf)
                        except OSError:
                            p_curl.kill()
                            got = -1
                        finally:
                            p_curl.stdout.close()
                        curl_rc = p_curl.wait()
                        sink_rc = 0 if got == expected_bytes else 1

                    if curl_rc == 0 and sink_rc == 0:
                        with lk:
                            done[0] += expected_bytes
                        break
                    # Check curl_rc directly (never masked by transcoder EOF exit=1 under bash pipefail!)
                    if curl_rc == 22:
                        url_of(i, refresh_gen=gen)
                    time.sleep(min(2**attempt, 30))
                else:
                    with lk:
                        errors.append((i, s, e))

        nw = max(1, min(a.workers, q.qsize() or 1))
        ths = [threading.Thread(target=worker, daemon=True) for _ in range(nw)]
        for t in ths:
            t.start()
        last, last_done = time.time(), 0
        while any(t.is_alive() for t in ths):
            time.sleep(0.5)
            now = time.time()
            if now - last >= 5:
                say(
                    f"{done[0] / 1e9:.1f}/{total / 1e9:.1f} GB, "
                    f"last 5 s {(done[0] - last_done) / 1e6 / (now - last):.0f} MB/s, "
                    f"avg {done[0] / 1e6 / max(now - t0, 1e-3):.0f} MB/s"
                )
                last, last_done = now, done[0]
        dt = max(time.time() - t0, 1e-3)
        if errors:
            say(f"FAILED {len(errors)} chunks")
            sys.exit(1)
        say(f"DONE {done[0] / 1e9:.2f} GB in {dt:.1f} s = {done[0] / 1e6 / dt:.0f} MB/s (curl, w={nw}, chunk={a.chunk_mb}M)")
    finally:
        for fd in dest_fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        if a.log:
            log.close()


if __name__ == "__main__":
    main()
