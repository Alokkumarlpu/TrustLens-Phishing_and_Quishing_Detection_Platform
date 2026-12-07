"""Layer 2: URL Intelligence (owner P1).

``analyze_url(url)`` -> LayerResult with lexical features (pure, always present) plus domain
features (RDAP/WHOIS, DNS, redirect chain). Missing domain data -> status ``partial`` and a
``missing:<group>`` flag; the value itself stays ``None``.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from layers.contract import LayerResult, timed
from layers.url_intel.domain import domain_features
from layers.url_intel.lexical import extract_url_features, split_host, url_flags
from layers.url_intel.normalise import normalise_url


@timed("url_intel")
def analyze_url(url: str) -> LayerResult:
    norm = normalise_url(url)
    host = (urlsplit(norm).hostname or "").lower()
    lexical = extract_url_features(url)
    _, domain, suffix = ("", "", "") if lexical["is_ip_host"] else split_host(host)

    dom_feats, dom_flags, missing = domain_features(norm, host, domain)
    flags = url_flags(lexical) + dom_flags + [f"missing:{m}" for m in missing]
    return LayerResult(
        layer="url_intel",
        status="partial" if missing else "ok",
        features={
            **lexical,
            **dom_feats,
            "registered_domain": domain or None,
            "tld": suffix.split(".")[-1] if suffix else None,
        },
        flags=flags,
    )


__all__ = ["analyze_url", "extract_url_features", "normalise_url"]
