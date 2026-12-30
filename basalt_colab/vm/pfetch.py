"""Parallel HTTP Range fetcher with optional streaming C transcode (zero third-party deps).

Usage:
  python3 pfetch.py JOBS.json [--workers 64] [--chunk-mb 128] [--log FILE] [--tag NAME]
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.parse


def _load_headers(hdr: str | None) -> dict[str, str]:
    headers: dict[str, str] = {}
    if hdr and os.path.exists(hdr):
        with open(hdr, encoding="utf-8") as f:
            for line in f:
                k, _, v = line.strip().partition(":")
                if k:
                    headers[k.strip()] = v.strip()
    return headers


def _origin_of(url: str) -> tuple[str, str]:
    parts = urllib.parse.urlsplit(url)
    return parts.scheme.lower(), parts.netloc.lower()


def resolve(url: str, hdr: str | None) -> tuple[str, bool]:
    """Resolves 30x redirects once, tracking whether the final URL stays on the original origin."""
    cur = url
    orig_origin = _origin_of(url)
    same_origin = True
    auth_hdrs = _load_headers(hdr)
    for _ in range(8):
        parts = urllib.parse.urlsplit(cur)
        conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parts.netloc, timeout=30)
        req_hdrs = {"Range": "bytes=0-0", "User-Agent": "basalt-pfetch/1.0"}
        if same_origin:
            req_hdrs.update(auth_hdrs)
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        try:
            conn.request("GET", path, headers=req_hdrs)
            resp = conn.getresponse()
            resp.read()
            loc = resp.getheader("Location")
            if resp.status in (301, 302, 303, 307, 308) and loc:
                cur = urllib.parse.urljoin(cur, loc)
                if _origin_of(cur) != orig_origin:
                    same_origin = False
                continue
            if resp.status not in (200, 206):
                raise RuntimeError(f"resolve HTTP {resp.status} for {url}")
            return cur, same_origin
        finally:
            conn.close()
    return cur, same_origin


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.pwrite(fd, view[written:], offset + written)
        if n <= 0:
            raise OSError("short os.pwrite() wrote 0 bytes")
        written += n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--workers", type=int, default=64)
    ap.add_argument("--chunk-mb", type=int, default=64)
    ap.add_argument("--log")
    ap.add_argument("--tag", default="pfetch")
    a = ap.parse_args()

    log = open(a.log, "a", encoding="utf-8") if a.log else sys.stdout
    lk = threading.Lock()
    resolve_locks: dict[str, threading.Lock] = {}

    def say(s: str) -> None:
        with lk:
            log.write(time.strftime("%H:%M:%S ") + a.tag + " " + s + "\n")
            log.flush()

    dest_fds: dict[str, int] = {}
    try:
        with open(a.jobs, encoding="utf-8") as jf:
            jobs = json.load(jf)
        for j in jobs:
            if not j.get("hdr") and os.environ.get("HF_HDR") and "huggingface.co" in j["url"]:
                j["hdr"] = os.environ["HF_HDR"]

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
                        say("resolve retry %s: %r" % (os.path.basename(u.split("?")[0]), e))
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
                                _pwrite_all(dest_fd, buf, off + got)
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
                    "%.1f/%.1f GB, last 5 s %.0f MB/s, avg %.0f MB/s"
                    % (done[0] / 1e9, total / 1e9, (done[0] - last_done) / 1e6 / (now - last), done[0] / 1e6 / max(now - t0, 1e-3))
                )
                last, last_done = now, done[0]
        dt = max(time.time() - t0, 1e-3)
        if errors:
            say("FAILED %d chunks" % len(errors))
            sys.exit(1)
        say("DONE %.2f GB in %.1f s = %.0f MB/s (curl, w=%d, chunk=%dM)" % (done[0] / 1e9, dt, done[0] / 1e6 / dt, nw, a.chunk_mb))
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
