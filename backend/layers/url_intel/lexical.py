"""Lexical URL features: ``extract_url_features(url) -> dict``. Pure function, no network.

Every value is an int, float or bool. Features are computed on the normalised URL
(see :mod:`normalise`), except ``num_percent_encoded`` which needs the raw string because
normalisation decodes some escapes.
"""

from __future__ import annotations

import ipaddress
import math
import unicodedata
from collections import Counter
from functools import lru_cache
from urllib.parse import urlsplit

import tldextract

from layers.url_intel.normalise import host_to_unicode, normalise_url

KEYWORDS: tuple[str, ...] = (
    "login",
    "verify",
    "update",
    "secure",
    "account",
    "bank",
    "wallet",
    "kyc",
    "otp",
    "bonus",
)

# Public link-shortening services (host match on the registered domain or full host).
SHORTENERS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "bitly.com",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rebrand.ly",
        "cutt.ly",
        "shorturl.at",
        "tiny.cc",
        "bit.do",
        "rb.gy",
        "s.id",
        "t.ly",
        "lnkd.in",
        "v.gd",
        "shorte.st",
        "adf.ly",
        "tiny.one",
        "qrco.de",
        "urlz.fr",
        "short.io",
        "bl.ink",
    }
)

SPECIAL_CHARS: dict[str, str] = {
    "at": "@",
    "percent": "%",
    "question": "?",
    "equals": "=",
    "ampersand": "&",
    "tilde": "~",
    "underscore": "_",
}

# Offline: use the Public Suffix List snapshot bundled with tldextract, never fetch it.
_EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)


@lru_cache(maxsize=4096)
def split_host(host: str) -> tuple[str, str, str]:
    """Return (subdomain, registered_domain, suffix) for an ASCII host."""
    ext = _EXTRACT(host)
    return ext.subdomain, ext.registered_domain or "", ext.suffix


def registered_domain(url_or_host: str) -> str:
    """Registered domain (eTLD+1) used for grouping and RDAP; '' for IPs/unknown suffixes."""
    host = url_or_host
    if "/" in url_or_host or ":" in url_or_host:
        host = urlsplit(normalise_url(url_or_host)).hostname or ""
    return split_host(host.lower())[1]


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        pass
    # Integer / hex / octal IPv4 forms such as http://3232235777 or http://0x7f.1
    labels = host.split(".")
    if 1 <= len(labels) <= 4 and all(lbl for lbl in labels):
        try:
            [int(lbl, 0) for lbl in labels]
            return True
        except ValueError:
            return False
    return False


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


def _scripts(text: str) -> set[str]:
    """Unicode scripts of the letters in ``text`` (first word of the character name)."""
    found = set()
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if name:
                found.add(name.split(" ")[0])
    return found


def extract_url_features(url: str) -> dict[str, int | float | bool]:
    """All Layer 2 lexical features for ``url`` (see CLAUDE.md, Layer 2 > Lexical)."""
    norm = normalise_url(url)
    parts = urlsplit(norm)
    host = (parts.hostname or "").lower()
    path = parts.path or ""
    query = parts.query or ""
    after_scheme = norm.split("://", 1)[1] if "://" in norm else norm
    lower = norm.lower()

    is_ip = _is_ip(host)
    subdomain, reg_domain, suffix = ("", "", "") if is_ip else split_host(host)
    unicode_host = host_to_unicode(host)
    host_scripts = _scripts(unicode_host)

    digits = sum(ch.isdigit() for ch in norm)
    feats: dict[str, int | float | bool] = {
        # lengths
        "url_length": len(norm),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_path_segments": len([s for s in path.split("/") if s]),
        "num_query_params": len([p for p in query.split("&") if p]),
        # dots / subdomains
        "num_dots": norm.count("."),
        "host_num_dots": host.count("."),
        "num_subdomains": 0 if not subdomain else len(subdomain.split(".")),
        "subdomain_length": len(subdomain),
        "subdomain_entropy": round(shannon_entropy(subdomain.replace(".", "")), 4),
        "host_entropy": round(shannon_entropy(host.replace(".", "")), 4),
        # special characters (on the whole normalised URL)
        **{f"num_{name}": norm.count(ch) for name, ch in SPECIAL_CHARS.items()},
        "num_double_slash_in_path": after_scheme.count("//"),
        "num_hyphens": norm.count("-"),
        "host_num_hyphens": host.count("-"),
        "num_percent_encoded": url.count("%"),
        "has_at_symbol": "@" in parts.netloc,
        "has_port": parts.port is not None,
        "is_https": parts.scheme == "https",
        # digits
        "num_digits": digits,
        "digit_ratio": round(digits / len(norm), 4) if norm else 0.0,
        "host_num_digits": sum(ch.isdigit() for ch in host),
        # host type
        "is_ip_host": is_ip,
        "is_shortener": host in SHORTENERS or reg_domain in SHORTENERS,
        "has_punycode": any(lbl.startswith("xn--") for lbl in host.split(".")),
        "has_non_ascii_host": not unicode_host.isascii(),
        "mixed_script_host": len(host_scripts) > 1,
        "tld_length": len(suffix.split(".")[-1]) if suffix else 0,
        "tld_is_cctld": bool(suffix) and len(suffix.split(".")[-1]) == 2,
        "tld_in_subdomain_or_path": _tld_lookalike(subdomain, path),
        # keywords
        **{f"kw_{kw}": kw in lower for kw in KEYWORDS},
        "num_keywords": sum(lower.count(kw) for kw in KEYWORDS),
    }
    return feats


def _tld_lookalike(subdomain: str, path: str) -> bool:
    """True if '.com', '.net' etc. appear outside the real suffix (e.g. paypal.com.evil.xyz)."""
    hay = f"{subdomain}.{path}".lower()
    return any(t in hay for t in (".com.", ".com/", ".net.", ".org.", ".in.", "-com."))


def url_flags(feats: dict[str, int | float | bool]) -> list[str]:
    """Human-readable flags derived from lexical features (informational, not the score)."""
    flags = []
    if feats["is_ip_host"]:
        flags.append("ip_host")
    if feats["is_shortener"]:
        flags.append("shortener")
    if feats["has_punycode"]:
        flags.append("punycode")
    if feats["mixed_script_host"]:
        flags.append("mixed_script_host")
    if feats["has_at_symbol"]:
        flags.append("at_symbol_in_host")
    flags += [f"suspicious_keyword:{kw}" for kw in KEYWORDS if feats[f"kw_{kw}"]]
    return flags


LEXICAL_FEATURES: tuple[str, ...] = tuple(extract_url_features("http://a.example.com/"))

__all__ = [
    "extract_url_features",
    "url_flags",
    "registered_domain",
    "split_host",
    "shannon_entropy",
    "KEYWORDS",
    "SHORTENERS",
    "LEXICAL_FEATURES",
]
