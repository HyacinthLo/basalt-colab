"""Proxy node URI parsing, validation, and sanitization helpers.

Pure stdlib implementation supporting ``vless://``, ``http://``, and ``https://``
exit proxy URIs.
"""
from __future__ import annotations

import hashlib
import re
import urllib.parse
from dataclasses import dataclass

SUPPORTED_VLESS_TRANSPORTS = frozenset(
    {"tcp", "raw", "ws", "grpc", "httpupgrade", "xhttp", "splithttp", "http", "h2"}
)
SUPPORTED_VLESS_SECURITY = frozenset({"", "none", "tls", "reality"})
SINGBOX_UNSUPPORTED_TRANSPORTS = frozenset({"xhttp", "splithttp"})
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_NODE_ID_SAFE_RE = re.compile(r"[^a-z0-9._-]+")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_REDACT_URL_CREDS_RE = re.compile(r"([a-z][a-z0-9+.-]*://)([^/\s@]+)@", re.I)
_REDACT_QUERY_SECRET_RE = re.compile(r"([?&](?:pbk|sid|spx|password|token|secret)=)([^&\s#]+)", re.I)
_REDACT_BEARER_RE = re.compile(r"(Bearer\s+)[^\s\"']+", re.I)


def redact_proxy_secrets(text: str) -> str:
    """Strips embedded URL credentials, Bearer tokens, and sensitive VLESS query params."""
    if not text:
        return ""

    def _sub_creds(match: re.Match[str]) -> str:
        scheme, userinfo = match.group(1), match.group(2)
        return f"{scheme}***:***@" if ":" in userinfo else f"{scheme}***@"

    out = _REDACT_URL_CREDS_RE.sub(_sub_creds, text)
    out = _REDACT_QUERY_SECRET_RE.sub(r"\1***", out)
    return _REDACT_BEARER_RE.sub(r"\1<redacted>", out)


class ProxyNodeError(ValueError):
    """Raised when a proxy node URI, storage record, or core launch is invalid."""


@dataclass(frozen=True, slots=True)
class ParsedNode:
    kind: str  # "vless" | "http" | "https"
    uri: str
    host: str
    port: int
    default_name: str
    protocol_summary: str
    masked_uri: str
    # VLESS-specific fields
    uuid: str = ""
    encryption: str = "none"
    flow: str = ""
    transport: str = "tcp"
    security: str = "none"
    sni: str = ""
    fp: str = ""
    pbk: str = ""
    sid: str = ""
    spx: str = ""
    path: str = ""
    ws_host: str = ""
    service_name: str = ""
    mode: str = ""
    alpn: tuple[str, ...] = ()
    allow_insecure: bool = False


def is_loopback_url(url: str) -> bool:
    """Returns True when ``url`` targets a local loopback host."""
    try:
        host = (urllib.parse.urlsplit(url).hostname or "").strip().lower()
    except ValueError:
        return False
    return host in LOOPBACK_HOSTS


def merge_no_proxy(existing: str = "") -> str:
    """Ensures loopback hosts are always present in a comma-separated NO_PROXY string."""
    items = [p.strip() for p in existing.split(",") if p.strip()]
    seen = {p.lower() for p in items}
    for req in ("127.0.0.1", "localhost", "::1"):
        if req not in seen:
            items.append(req)
            seen.add(req)
    return ",".join(items)


def _mask_secret(val: str) -> str:
    s = val.strip()
    if len(s) <= 8:
        return "****" if s else ""
    return f"{s[:4]}****{s[-4:]}"


def _format_host_port(host: str, port: int) -> str:
    if ":" in host and not host.startswith("["):
        return f"[{host}]:{port}"
    return f"{host}:{port}"


def _clean_text(raw: str, *, field: str, max_len: int = 256) -> str:
    val = raw.strip()
    if _CTRL_CHAR_RE.search(val):
        raise ProxyNodeError(f"{field} contains invalid control characters")
    if len(val) > max_len:
        raise ProxyNodeError(f"{field} is too long (max {max_len} chars)")
    return val


def _parse_bool_param(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "on")


def _slug_id(name: str, uri: str, existing_ids: set[str]) -> str:
    base = _NODE_ID_SAFE_RE.sub("-", name.lower()).strip(".-_")[:28]
    if not base:
        base = "node"
    digest = hashlib.sha256(uri.encode("utf-8")).hexdigest()[:6]
    cand = f"{base}-{digest}"
    n = 2
    while cand in existing_ids:
        cand = f"{base}-{digest}-{n}"
        n += 1
    return cand


def parse_node_uri(raw_uri: str) -> ParsedNode:
    """Parses and validates a ``vless://``, ``http://``, or ``https://`` proxy node URI."""
    uri = raw_uri.strip()
    if not uri:
        raise ProxyNodeError("Proxy node URI cannot be empty")
    if _CTRL_CHAR_RE.search(uri) or any(ch.isspace() for ch in uri):
        # Allow spaces only in the #fragment remark, not before #
        head, sep, frag = uri.partition("#")
        if _CTRL_CHAR_RE.search(uri) or any(ch.isspace() for ch in head):
            raise ProxyNodeError(
                "Proxy node URI contains whitespace or control characters; paste a single complete URI"
            )
        uri = f"{head}#{urllib.parse.quote(urllib.parse.unquote(frag.strip()), safe='')}" if sep else head

    parsed = urllib.parse.urlsplit(uri)
    scheme = (parsed.scheme or "").lower()
    if scheme in ("http", "https"):
        return _parse_http_uri(parsed, scheme)
    if scheme == "vless":
        return _parse_vless_uri(uri, parsed)
    raise ProxyNodeError(
        f"Unsupported protocol {scheme!r} (supported: vless://, http://, https://)"
    )


def _parse_http_uri(parsed: urllib.parse.SplitResult, scheme: str) -> ParsedNode:
    host = (parsed.hostname or "").strip()
    if not host:
        raise ProxyNodeError("HTTP proxy URI is missing a hostname or IP address")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ProxyNodeError("Invalid HTTP proxy port") from exc
    if port is None:
        port = 443 if scheme == "https" else 80
    if not (1 <= port <= 65535):
        raise ProxyNodeError(f"HTTP proxy port out of range (1..65535): {port}")
    remark = urllib.parse.unquote(parsed.fragment).strip() if parsed.fragment else ""
    hp = _format_host_port(host, port)
    default_name = remark or f"{scheme.upper()} {hp}"
    # Strip #fragment from canonical HTTP proxy URI used by urllib/requests
    clean_netloc = hp
    if parsed.username is not None:
        u = urllib.parse.quote(urllib.parse.unquote(parsed.username), safe="")
        if parsed.password is not None:
            pw = urllib.parse.quote(urllib.parse.unquote(parsed.password), safe="")
            clean_netloc = f"{u}:{pw}@{hp}"
        else:
            clean_netloc = f"{u}@{hp}"
        masked_uri = f"{scheme}://***@{hp}"
    else:
        masked_uri = f"{scheme}://{hp}"
    canonical_uri = f"{scheme}://{clean_netloc}"
    return ParsedNode(
        kind=scheme,
        uri=canonical_uri,
        host=host,
        port=port,
        default_name=default_name[:64],
        protocol_summary="HTTPS proxy" if scheme == "https" else "HTTP proxy",
        masked_uri=masked_uri,
    )


def _parse_vless_uri(uri: str, parsed: urllib.parse.SplitResult) -> ParsedNode:
    uuid = urllib.parse.unquote(parsed.username or "").strip()
    if not uuid:
        raise ProxyNodeError("VLESS URI is missing a UUID (expected vless://<UUID>@<host>:<port>?...)")
    if _CTRL_CHAR_RE.search(uuid) or len(uuid) > 128:
        raise ProxyNodeError("Invalid VLESS UUID format")
    host = (parsed.hostname or "").strip()
    if not host:
        raise ProxyNodeError("VLESS URI is missing a server hostname or IP address")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ProxyNodeError("Invalid VLESS port") from exc
    if port is None or not (1 <= port <= 65535):
        raise ProxyNodeError("VLESS URI is missing a valid port (1..65535)")

    qs = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)

    def q(key: str, default: str = "") -> str:
        vals = qs.get(key)
        if not vals:
            return default
        return vals[0].strip()

    transport_raw = q("type", "tcp").lower() or "tcp"
    if transport_raw not in SUPPORTED_VLESS_TRANSPORTS:
        raise ProxyNodeError(
            f"Unsupported VLESS transport type={transport_raw!r} "
            "(supported: tcp, raw, ws, grpc, httpupgrade, xhttp, http, h2)"
        )
    transport = "tcp" if transport_raw == "raw" else transport_raw

    security = q("security", "none").lower()
    if security not in SUPPORTED_VLESS_SECURITY:
        raise ProxyNodeError(
            f"Unsupported VLESS security={security!r} (supported: reality, tls, none)"
        )
    if not security:
        security = "none"

    encryption = q("encryption", "none") or "none"
    flow = q("flow", "")
    sni = q("sni", "") or q("peer", "")
    fp = q("fp", "")
    pbk = q("pbk", "")
    sid = q("sid", "")
    spx = q("spx", "")
    path = q("path", "")
    ws_host = q("host", "")
    service_name = q("serviceName", "") or q("service_name", "")
    mode = q("mode", "")
    alpn_raw = q("alpn", "")
    alpn = tuple(a.strip() for a in alpn_raw.split(",") if a.strip())
    allow_insecure = _parse_bool_param(q("allowInsecure", "") or q("insecure", ""))

    if security == "reality":
        if not pbk:
            raise ProxyNodeError("VLESS REALITY node is missing required public key parameter 'pbk'")
        if not sni:
            raise ProxyNodeError("VLESS REALITY node is missing required server name parameter 'sni'")
        if not fp:
            fp = "chrome"

    remark = urllib.parse.unquote(parsed.fragment).strip() if parsed.fragment else ""
    hp = _format_host_port(host, port)
    default_name = remark or f"VLESS {hp}"

    sec_label = {"reality": "REALITY", "tls": "TLS", "none": "NONE"}.get(security, security.upper())
    tr_label = transport.upper()
    summary = f"VLESS · {sec_label} · {tr_label}"
    masked_uri = f"vless://{_mask_secret(uuid)}@{hp} ({sec_label.lower()} · {transport})"

    return ParsedNode(
        kind="vless",
        uri=uri,
        host=host,
        port=port,
        default_name=default_name[:64],
        protocol_summary=summary,
        masked_uri=masked_uri,
        uuid=uuid,
        encryption=encryption,
        flow=flow,
        transport=transport,
        security=security,
        sni=sni,
        fp=fp,
        pbk=pbk,
        sid=sid,
        spx=spx,
        path=path,
        ws_host=ws_host,
        service_name=service_name,
        mode=mode,
        alpn=alpn,
        allow_insecure=allow_insecure,
    )
