"""Exit proxy node URI parsing, Xray-core/sing-box helpers, and control-plane routing.

Zero third-party Python dependencies. Keeps Colab allocation and control-plane proxy
routing isolated while leaving ``colab ssh --proxy-mode`` inference tunnels direct:
- HTTP/HTTPS proxy nodes work natively with zero external binaries.
- VLESS share links (``vless://...``) run through a managed loopback-only ``xray`` or
  ``sing-box`` HTTP inbound (``127.0.0.1:<ephemeral_port>``).
"""
from __future__ import annotations

from basalt_colab.proxy_nodes.core import (
    CoreInfo,
    build_singbox_config,
    build_xray_config,
    find_proxy_core,
    install_latest_xray,
)
from basalt_colab.proxy_nodes.uri import (
    LOOPBACK_HOSTS,
    SINGBOX_UNSUPPORTED_TRANSPORTS,
    SUPPORTED_VLESS_SECURITY,
    SUPPORTED_VLESS_TRANSPORTS,
    ParsedNode,
    ProxyNodeError,
    is_loopback_url,
    merge_no_proxy,
    parse_node_uri,
)

__all__ = [
    "CoreInfo",
    "LOOPBACK_HOSTS",
    "ParsedNode",
    "ProxyNodeError",
    "SINGBOX_UNSUPPORTED_TRANSPORTS",
    "SUPPORTED_VLESS_SECURITY",
    "SUPPORTED_VLESS_TRANSPORTS",
    "build_singbox_config",
    "build_xray_config",
    "find_proxy_core",
    "install_latest_xray",
    "is_loopback_url",
    "merge_no_proxy",
    "parse_node_uri",
]
