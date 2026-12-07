"""URL normalisation for Layer 2 (pure, no network).

Steps: trim, add a scheme if missing, lower-case scheme and host, convert the host to its
ASCII (IDNA/punycode) form, drop default ports, decode percent-escapes of unreserved
characters, and strip tracking parameters (``utm_*``, ``fbclid``, ``gclid``).

Shortener expansion needs the network, so it lives in :mod:`layers.url_intel.domain`
(``follow_redirects``), not here.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

TRACKING_PARAMS = frozenset({"fbclid", "gclid"})
TRACKING_PREFIXES = ("utm_",)
DEFAULT_PORTS = {"http": 80, "https": 443}

# RFC 3986 unreserved characters. Only these are safe to decode without changing meaning.
_UNRESERVED = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
_PCT = re.compile(r"%([0-9A-Fa-f]{2})")
_HAS_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _decode_unreserved(text: str) -> str:
    """``%7E`` -> ``~`` and ``%41`` -> ``A``, but keep ``%2F`` (``/``) and friends encoded."""

    def repl(m: re.Match[str]) -> str:
        ch = chr(int(m.group(1), 16))
        return ch if ch in _UNRESERVED else "%" + m.group(1).upper()

    return _PCT.sub(repl, text)


def _is_tracking(key: str) -> bool:
    k = key.lower()
    return k in TRACKING_PARAMS or k.startswith(TRACKING_PREFIXES)


def host_to_ascii(host: str) -> str:
    """Lower-case and IDNA-encode a host. Falls back to the lower-cased input if encoding fails."""
    host = host.strip().rstrip(".").lower()
    if not host or host.isascii():
        return host
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def host_to_unicode(host: str) -> str:
    """Decode ``xn--`` labels back to Unicode (used for mixed-script detection)."""
    labels = []
    for label in host.split("."):
        if label.startswith("xn--"):
            try:
                labels.append(label.encode("ascii").decode("idna"))
                continue
            except UnicodeError:
                pass
        labels.append(label)
    return ".".join(labels)


def normalise_url(url: str) -> str:
    """Return a canonical form of ``url``. Never raises for odd input; best effort."""
    raw = url.strip()
    if not _HAS_SCHEME.match(raw):
        raw = "http://" + raw.lstrip("/")
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()

    host = host_to_ascii(parts.hostname or "")
    try:
        port = parts.port
    except ValueError:
        port = None
    userinfo = parts.netloc.rsplit("@", 1)[0] + "@" if "@" in parts.netloc else ""
    host_part = f"[{host}]" if ":" in host else host
    port_part = f":{port}" if port is not None and DEFAULT_PORTS.get(scheme) != port else ""
    netloc = f"{userinfo}{host_part}{port_part}"

    path = _decode_unreserved(parts.path) or "/"
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    query = urlencode([(k, v) for k, v in pairs if not _is_tracking(k)], doseq=True)
    return urlunsplit((scheme, netloc, path, query, parts.fragment))


__all__ = ["normalise_url", "host_to_ascii", "host_to_unicode", "TRACKING_PARAMS"]
