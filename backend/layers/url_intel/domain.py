"""Domain features for Layer 2: RDAP (fallback WHOIS), DNS, redirect chain.

Rules:
- Every lookup has a strict timeout and its result is cached (TTL cache, per process).
- Hidden or failed data is returned as ``None`` (missing) and reported in ``missing``.
  We never guess a value. The caller marks the layer ``partial`` when anything is missing.
- The redirect follower checks every hop with ``app.validation.validate_url`` (SSRF: DNS is
  resolved and private/loopback/link-local/metadata addresses are rejected) *before* the
  request. It sends HEAD requests only (GET without reading the body if HEAD is refused),
  no cookies, max 10 hops, 5 s timeout per hop.

Network access can be disabled with ``URL_INTEL_NETWORK=0`` and redirect following alone with
``URL_INTEL_FOLLOW_REDIRECTS=0``.
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

RDAP_URL = "https://rdap.org/domain/{domain}"  # IANA-bootstrap redirector to the registry RDAP
TIMEOUT_S = 5.0
DNS_TIMEOUT_S = 3.0
MAX_REDIRECTS = 10
CACHE_TTL_S = 3600
USER_AGENT = "TrustLens-URLIntel/0.1 (research; +defensive phishing detection)"
PRIVACY_MARKERS = ("redacted", "privacy", "private", "proxy", "withheld", "not disclosed")


def _env_on(name: str, default: bool = True) -> bool:
    val = os.environ.get(name)
    return default if val is None else val.strip().lower() not in {"0", "false", "no", "off"}


# ---- cache ----------------------------------------------------------------------------------


class TTLCache:
    def __init__(self, ttl_s: float = CACHE_TTL_S, maxsize: int = 4096) -> None:
        self.ttl_s, self.maxsize = ttl_s, maxsize
        self._data: dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get_or_set(self, key: Any, fn: Callable[[], Any]) -> Any:
        now = time.monotonic()
        with self._lock:
            hit = self._data.get(key)
            if hit is not None and now - hit[0] < self.ttl_s:
                return hit[1]
        value = fn()
        with self._lock:
            if len(self._data) >= self.maxsize:
                self._data.pop(next(iter(self._data)))
            self._data[key] = (now, value)
        return value

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


_CACHE = TTLCache()


def clear_cache() -> None:
    _CACHE.clear()


# ---- RDAP / WHOIS ---------------------------------------------------------------------------


@dataclass
class RegistrationInfo:
    source: str | None = None  # "rdap" | "whois" | None
    created: datetime | None = None
    expires: datetime | None = None
    registrar: str | None = None
    privacy: bool | None = None
    country: str | None = None


def _parse_dt(value: Any) -> datetime | None:
    if isinstance(value, list):
        value = min((v for v in value if v), default=None)
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt if dt.tzinfo else dt.replace(tzinfo=UTC)
    return None


def _vcard_field(entity: dict[str, Any], name: str) -> Any:
    vcard = entity.get("vcardArray")
    if not (isinstance(vcard, list) and len(vcard) == 2 and isinstance(vcard[1], list)):
        return None
    for item in vcard[1]:
        if isinstance(item, list) and len(item) >= 4 and item[0] == name:
            return item[3]
    return None


def parse_rdap(data: dict[str, Any]) -> RegistrationInfo:
    """Parse an RDAP domain response (RFC 9083). Fields not present stay ``None``."""
    info = RegistrationInfo(source="rdap")
    for ev in data.get("events", []) or []:
        action = str(ev.get("eventAction", "")).lower()
        if action == "registration":
            info.created = _parse_dt(ev.get("eventDate"))
        elif action == "expiration":
            info.expires = _parse_dt(ev.get("eventDate"))

    text_blobs: list[str] = [str(r) for r in data.get("remarks", []) or []]
    for ent in data.get("entities", []) or []:
        roles = [str(r).lower() for r in ent.get("roles", []) or []]
        if "registrar" in roles:
            fn = _vcard_field(ent, "fn")
            if isinstance(fn, str) and fn:
                info.registrar = fn
        if "registrant" in roles:
            text_blobs.append(str(ent))
            adr = _vcard_field(ent, "adr")
            # adr value: [pobox, ext, street, locality, region, code, country]
            if isinstance(adr, list) and len(adr) >= 7 and isinstance(adr[6], str) and adr[6]:
                info.country = adr[6]
    if text_blobs:
        blob = " ".join(text_blobs).lower()
        info.privacy = any(m in blob for m in PRIVACY_MARKERS)
    return info


def _fetch_rdap_json(domain: str) -> dict[str, Any] | None:
    """GET the RDAP record. Returns None when the registry has no record or the call fails."""
    try:
        with httpx.Client(timeout=TIMEOUT_S, follow_redirects=True, max_redirects=3) as client:
            r = client.get(
                RDAP_URL.format(domain=domain),
                headers={"Accept": "application/rdap+json", "User-Agent": USER_AGENT},
            )
    except httpx.HTTPError:
        return None
    if r.status_code != 200:
        return None
    try:
        data = r.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _whois_query(domain: str) -> dict[str, Any] | None:
    try:
        import whois  # python-whois

        w = whois.whois(domain, quiet=True)
    except Exception:  # noqa: BLE001 - python-whois raises many exception types
        return None
    return dict(w) if w else None


def parse_whois(data: dict[str, Any]) -> RegistrationInfo:
    info = RegistrationInfo(source="whois")
    info.created = _parse_dt(data.get("creation_date"))
    info.expires = _parse_dt(data.get("expiration_date"))
    registrar = data.get("registrar")
    info.registrar = registrar if isinstance(registrar, str) and registrar else None
    country = data.get("country")
    info.country = country if isinstance(country, str) and country else None
    org = " ".join(str(data.get(k) or "") for k in ("name", "org", "registrant_name")).lower()
    info.privacy = any(m in org for m in PRIVACY_MARKERS) if org.strip() else None
    return info


def registration_lookup(domain: str) -> RegistrationInfo:
    """RDAP first, python-whois as fallback. Empty RegistrationInfo when both fail."""

    def compute() -> RegistrationInfo:
        rdap = _fetch_rdap_json(domain)
        if rdap is not None:
            info = parse_rdap(rdap)
            if info.created is not None:
                return info
        who = _whois_query(domain)
        if who is not None:
            info = parse_whois(who)
            if info.created is not None:
                return info
        return RegistrationInfo()

    return _CACHE.get_or_set(("reg", domain), compute)


# ---- DNS ------------------------------------------------------------------------------------


class DNSFailure(Exception):
    """Timeout / SERVFAIL / no nameservers: the answer is unknown (missing), not 'none'."""


def _dns_query(name: str, rdtype: str) -> tuple[list[str], int | None]:
    """Return (records, ttl). NXDOMAIN / no-answer -> ([], None). Raise DNSFailure otherwise."""
    import dns.exception
    import dns.resolver

    resolver = dns.resolver.Resolver()
    resolver.lifetime = DNS_TIMEOUT_S
    try:
        ans = resolver.resolve(name, rdtype)
    except (dns.resolver.NXDOMAIN, dns.resolver.NoAnswer):
        return [], None
    except (dns.exception.Timeout, dns.resolver.NoNameservers, dns.exception.DNSException) as e:
        raise DNSFailure(str(e)) from e
    records = [r.to_text().strip('"') if rdtype == "TXT" else r.to_text() for r in ans]
    return records, ans.rrset.ttl if ans.rrset is not None else None


def dns_features(host: str, domain: str) -> dict[str, Any]:
    """A/MX/NS/TXT counts, min TTL of A, SPF and DMARC presence. Missing -> None."""

    def q(name: str, rdtype: str) -> tuple[list[str], int | None] | None:
        try:
            return _CACHE.get_or_set(("dns", name, rdtype), lambda: _dns_query(name, rdtype))
        except DNSFailure:
            return None

    a = q(host, "A")
    mx = q(domain, "MX") if domain else None
    ns = q(domain, "NS") if domain else None
    txt = q(domain, "TXT") if domain else None
    dmarc = q(f"_dmarc.{domain}", "TXT") if domain else None
    return {
        "dns_a_count": None if a is None else len(a[0]),
        "dns_a_ttl": None if a is None else a[1],
        "dns_mx_count": None if mx is None else len(mx[0]),
        "dns_ns_count": None if ns is None else len(ns[0]),
        "dns_txt_count": None if txt is None else len(txt[0]),
        "dns_has_spf": None if txt is None else any(t.lower().startswith("v=spf1") for t in txt[0]),
        "dns_has_dmarc": (
            None if dmarc is None else any(t.lower().startswith("v=dmarc1") for t in dmarc[0])
        ),
    }


# ---- redirect chain -------------------------------------------------------------------------


@dataclass
class RedirectChain:
    hops: list[str] = field(default_factory=list)  # hosts only, never full URLs
    status_codes: list[int] = field(default_factory=list)
    final_url: str | None = None
    truncated: bool = False  # hit MAX_REDIRECTS
    blocked: bool = False  # a hop pointed at a private / unsafe address
    error: str | None = None  # request failed -> data missing


def _http_head(url: str) -> tuple[int, str | None]:
    """One request, no redirects followed. Returns (status, Location header)."""
    with httpx.Client(timeout=TIMEOUT_S, follow_redirects=False, verify=True) as client:
        r = client.head(url, headers={"User-Agent": USER_AGENT})
        if r.status_code in (405, 501):
            with client.stream("GET", url, headers={"User-Agent": USER_AGENT}) as s:
                return s.status_code, s.headers.get("location")
        return r.status_code, r.headers.get("location")


def follow_redirects(url: str, max_hops: int = MAX_REDIRECTS) -> RedirectChain:
    from app.validation import UnsafeURLError, validate_url

    def compute() -> RedirectChain:
        chain = RedirectChain()
        current = url
        for _ in range(max_hops + 1):
            try:
                current = validate_url(current)  # SSRF check after DNS resolution, every hop
            except UnsafeURLError:
                chain.blocked = True
                return chain
            chain.hops.append(urlsplit(current).hostname or "")
            try:
                code, location = _http_head(current)
            except httpx.HTTPError as e:
                chain.error = type(e).__name__
                return chain
            chain.status_codes.append(code)
            if code in (301, 302, 303, 307, 308) and location:
                current = urljoin(current, location)
                continue
            chain.final_url = current
            return chain
        chain.truncated = True
        return chain

    return _CACHE.get_or_set(("redir", url), compute)


# ---- public ---------------------------------------------------------------------------------


def domain_features(
    url: str, host: str, domain: str, *, now: datetime | None = None
) -> tuple[dict[str, Any], list[str], list[str]]:
    """Return (features, flags, missing_groups). Values that could not be obtained are None."""
    from layers.url_intel.lexical import registered_domain

    now = now or datetime.now(UTC)
    feats: dict[str, Any] = {}
    flags: list[str] = []
    missing: list[str] = []
    network = _env_on("URL_INTEL_NETWORK")

    # Registration (RDAP -> WHOIS) and DNS. Not applicable to IP hosts (no registered
    # domain), so those stay None without counting as "missing".
    applicable = bool(domain)
    reg = registration_lookup(domain) if (network and applicable) else RegistrationInfo()
    feats["domain_age_days"] = (now - reg.created).days if reg.created else None
    feats["domain_days_to_expiry"] = (reg.expires - now).days if reg.expires else None
    feats["domain_privacy"] = reg.privacy
    feats["registrar"] = reg.registrar
    feats["registrant_country"] = reg.country
    feats["registration_source"] = reg.source
    if applicable and reg.created is None:
        missing.append("registration")
    elif feats["domain_age_days"] is not None and feats["domain_age_days"] < 30:
        flags.append("new_domain")

    dns = dns_features(host, domain) if (network and applicable) else dict.fromkeys(_DNS_KEYS)
    feats.update(dns)
    # dns_a_ttl is legitimately None when there is no A record, so it is not checked here.
    if applicable and any(v is None for k, v in dns.items() if k != "dns_a_ttl"):
        missing.append("dns")
    if dns.get("dns_a_count") == 0:
        flags.append("no_dns_a_record")

    # Redirect chain
    if network and _env_on("URL_INTEL_FOLLOW_REDIRECTS"):
        chain = follow_redirects(url)
        ok = chain.error is None and not chain.blocked and (chain.final_url or chain.truncated)
        final_host = urlsplit(chain.final_url).hostname if chain.final_url else None
        final_domain = registered_domain(final_host) if final_host else None
        feats.update(
            {
                "redirect_count": max(len(chain.hops) - 1, 0) if ok else None,
                "redirect_truncated": chain.truncated if ok else None,
                "redirect_cross_domain": (
                    len({registered_domain(h) or h for h in chain.hops}) > 1 if ok else None
                ),
                "redirect_final_host": final_host,
                "redirect_final_domain_differs": (
                    (final_domain or final_host) != (domain or host) if final_host else None
                ),
            }
        )
        if chain.blocked:
            flags.append("redirect_to_private_address")
        if chain.truncated:
            flags.append("too_many_redirects")
        if not ok:
            missing.append("redirects")
        elif feats["redirect_final_domain_differs"]:
            flags.append("redirects_off_domain")
    else:
        feats.update(dict.fromkeys(_REDIRECT_KEYS))
        missing.append("redirects")
    return feats, flags, missing


_DNS_KEYS = (
    "dns_a_count",
    "dns_a_ttl",
    "dns_mx_count",
    "dns_ns_count",
    "dns_txt_count",
    "dns_has_spf",
    "dns_has_dmarc",
)
_REDIRECT_KEYS = (
    "redirect_count",
    "redirect_truncated",
    "redirect_cross_domain",
    "redirect_final_host",
    "redirect_final_domain_differs",
)

__all__ = [
    "domain_features",
    "registration_lookup",
    "dns_features",
    "follow_redirects",
    "parse_rdap",
    "parse_whois",
    "clear_cache",
    "RegistrationInfo",
    "RedirectChain",
]
