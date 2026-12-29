"""Loader for the self-contained Web Control Console (/_console) static HTML asset."""
from __future__ import annotations

import os
from functools import lru_cache
from importlib import resources
from pathlib import Path


@lru_cache(maxsize=1)
def _packaged_console_html() -> bytes:
    return resources.files("basalt_colab.web").joinpath("console.html").read_bytes()


def render_console_html() -> bytes:
    override = os.environ.get("BASALT_COLAB_CONSOLE_HTML", "").strip()
    if override:
        p = Path(override).expanduser()
        if p.is_file():
            return p.read_bytes()
    return _packaged_console_html()
