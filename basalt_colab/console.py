"""Loader for the self-contained Web Control Console (/_console) static HTML asset."""
from __future__ import annotations

import gzip
import hashlib
from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=1)
def render_console_html() -> bytes:
    return resources.files("basalt_colab.web").joinpath("console.html").read_bytes()


@lru_cache(maxsize=1)
def console_asset() -> tuple[bytes, bytes, str]:
    """Return (raw_html, gzip_html, weak_etag) cached once per process."""
    raw = render_console_html()
    gz = gzip.compress(raw, compresslevel=6, mtime=0)
    etag = f'W/"{hashlib.sha256(raw).hexdigest()[:16]}"'
    return raw, gz, etag
