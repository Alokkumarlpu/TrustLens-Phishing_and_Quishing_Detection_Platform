"""Layer 2 tests. Fixed example URLs; every network call is mocked (see conftest.py).

Brand names are fictional ("Meridian Bank"); none of these hosts is ever contacted.
"""

from datetime import UTC, datetime
from typing import Any

import pytest

from layers.url_intel import analyze_url, domain
from layers.url_intel.lexical import (
    LEXICAL_FEATURES,
    extract_url_features,
    registered_domain,
    shannon_entropy,
)
from layers.url_intel.normalise import normalise_url

NOW = datetime(2026, 12, 1, tzinfo=UTC)

# ---- normalise ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("HTTPS://Login.MeridianBank.COM/Path", "https://login.meridianbank.com/Path"),
        ("meridianbank.com", "http://meridianbank.com/"),
        ("https://meridianbank.com:443/a", "https://meridianbank.com/a"),
        ("http://meridianbank.com:8080/a", "http://meridianbank.com:8080/a"),
        (
            "https://meridianbank.com/a?utm_source=x&id=7&UTM_Campaign=y&fbclid=z&gclid=q",
            "https://meridianbank.com/a?id=7",
        ),
        ("https://meridianbank.com/%7Euser/%41", "https://meridianbank.com/~user/A"),
        # Reserved characters stay encoded: decoding %2F would change the path structure.
        ("https://meridianbank.com/a%2Fb", "https://meridianbank.com/a%2Fb"),
        ("https://mеridianbank.com/", "https://xn--mridianbank-okj.com/"),  # Cyrillic 'е'
        ("  https://meridianbank.com/  ", "https://meridianbank.com/"),
    ],
)
def test_normalise(raw: str, expected: str) -> None:
    assert normalise_url(raw) == expected


def test_normalise_keeps_userinfo() -> None:
    assert (
        normalise_url("http://meridianbank.com@evil.test/") == "http://meridianbank.com@evil.test/"
    )


# ---- lexical --------------------------------------------------------------------------------


def test_feature_names_stable_and_numeric() -> None:
    f = extract_url_features("https://meridianbank.com/")
    assert tuple(f) == LEXICAL_FEATURES
    assert all(isinstance(v, int | float | bool) for v in f.values())


def test_lexical_simple_url() -> None:
    f = extract_url_features("https://meridianhome.com/")
    assert f["url_length"] == len("https://meridianhome.com/")
    assert f["host_length"] == len("meridianhome.com")
    assert f["path_length"] == 1
    assert f["num_subdomains"] == 0
    assert f["is_https"] is True
    assert f["is_ip_host"] is False
    assert f["num_keywords"] == 0
    assert f["tld_length"] == 3 and f["tld_is_cctld"] is False


def test_lexical_phishy_url() -> None:
    url = "http://secure-login.meridianbank.com.verify-account.xyz/kyc/otp?user=1&next=2"
    f = extract_url_features(url)
    # registered domain is verify-account.xyz -> subdomain "secure-login.meridianbank.com"
    assert f["num_subdomains"] == 3
    assert f["tld_in_subdomain_or_path"] is True
    for kw in ("secure", "login", "verify", "account", "kyc", "otp", "bank"):
        assert f[f"kw_{kw}"] is True, kw
    assert f["kw_wallet"] is False
    assert f["num_equals"] == 2 and f["num_ampersand"] == 1 and f["num_question"] == 1
    assert f["host_num_hyphens"] == 2
    assert f["num_query_params"] == 2


@pytest.mark.parametrize(
    "url",
    [
        "http://192.0.2.10/login",
        "http://[2001:db8::1]/",
        "http://3221225994/",
        "http://0xC0.0.2.1/",
    ],
)
def test_ip_hosts(url: str) -> None:
    assert extract_url_features(url)["is_ip_host"] is True


def test_shortener_and_at_symbol() -> None:
    assert extract_url_features("https://bit.ly/3abcDEF")["is_shortener"] is True
    f = extract_url_features("http://meridianbank.com@198.51.100.7/")
    assert f["has_at_symbol"] is True
    assert f["is_ip_host"] is True  # the real host is the part after '@'


def test_punycode_and_mixed_script() -> None:
    f = extract_url_features("https://mеridianbank.com/")  # Cyrillic 'е'
    assert f["has_punycode"] is True
    assert f["has_non_ascii_host"] is True
    assert f["mixed_script_host"] is True
    plain = extract_url_features("https://meridianbank.com/")
    assert plain["has_punycode"] is plain["mixed_script_host"] is False


def test_percent_counts_raw_and_digits() -> None:
    f = extract_url_features("https://meridianbank.com/%7Ea%2Fb/2026")
    assert f["num_percent_encoded"] == 2  # counted on the raw URL
    assert f["num_digits"] == 4 + 1  # '2026' + the '2' kept in %2F
    assert 0 < f["digit_ratio"] < 1


def test_tracking_params_do_not_change_features() -> None:
    a = extract_url_features("https://meridianbank.com/a?id=1")
    b = extract_url_features("https://meridianbank.com/a?id=1&utm_source=mail&fbclid=abc")
    assert {k: v for k, v in a.items() if k != "num_percent_encoded"} == {
        k: v for k, v in b.items() if k != "num_percent_encoded"
    }


def test_registered_domain_offline() -> None:
    assert registered_domain("https://a.b.meridianbank.co.in/x") == "meridianbank.co.in"
    assert registered_domain("http://192.0.2.1/") == ""


def test_entropy() -> None:
    assert shannon_entropy("") == 0.0
    assert shannon_entropy("aaaa") == 0.0
    assert shannon_entropy("ab") == pytest.approx(1.0)


# ---- RDAP / WHOIS parsing -------------------------------------------------------------------

RDAP_FIXTURE: dict[str, Any] = {
    "objectClassName": "domain",
    "ldhName": "MERIDIANBANK.COM",
    "events": [
        {"eventAction": "registration", "eventDate": "2026-11-28T10:00:00Z"},
        {"eventAction": "expiration", "eventDate": "2027-11-28T10:00:00Z"},
    ],
    "entities": [
        {
            "roles": ["registrar"],
            "vcardArray": [
                "vcard",
                [["version", {}, "text", "4.0"], ["fn", {}, "text", "Example Registrar Ltd"]],
            ],
        },
        {
            "roles": ["registrant"],
            "vcardArray": [
                "vcard",
                [
                    ["fn", {}, "text", "REDACTED FOR PRIVACY"],
                    ["adr", {}, "text", ["", "", "", "", "", "", "IS"]],
                ],
            ],
        },
    ],
}


def test_parse_rdap() -> None:
    info = domain.parse_rdap(RDAP_FIXTURE)
    assert info.created == datetime(2026, 11, 28, 10, tzinfo=UTC)
    assert info.expires == datetime(2027, 11, 28, 10, tzinfo=UTC)
    assert info.registrar == "Example Registrar Ltd"
    assert info.privacy is True
    assert info.country == "IS"


def test_parse_rdap_without_dates_stays_missing() -> None:
    info = domain.parse_rdap({"events": [], "entities": []})
    assert info.created is None and info.registrar is None and info.privacy is None


def test_whois_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(domain, "_fetch_rdap_json", lambda d: None)
    monkeypatch.setattr(
        domain,
        "_whois_query",
        lambda d: {
            "creation_date": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
            "expiration_date": datetime(2030, 1, 1),
            "registrar": "Example Registrar Ltd",
            "org": "Meridian Bank",
        },
    )
    info = domain.registration_lookup("meridianbank.com")
    assert info.source == "whois"
    assert info.created == datetime(2020, 1, 1, tzinfo=UTC)
    assert info.privacy is False


# ---- DNS ------------------------------------------------------------------------------------


def _fake_dns(answers: dict[tuple[str, str], list[str] | None]) -> Any:
    def q(name: str, rdtype: str) -> tuple[list[str], int | None]:
        val = answers.get((name, rdtype), [])
        if val is None:
            raise domain.DNSFailure("timeout")
        return val, 300 if val else None

    return q


def test_dns_features(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        domain,
        "_dns_query",
        _fake_dns(
            {
                ("www.meridianbank.com", "A"): ["192.0.2.1", "192.0.2.2"],
                ("meridianbank.com", "MX"): ["10 mx.meridianbank.com."],
                ("meridianbank.com", "NS"): ["ns1.example.net.", "ns2.example.net."],
                ("meridianbank.com", "TXT"): ["v=spf1 -all", "other"],
                ("_dmarc.meridianbank.com", "TXT"): ["v=DMARC1; p=reject"],
            }
        ),
    )
    f = domain.dns_features("www.meridianbank.com", "meridianbank.com")
    assert f == {
        "dns_a_count": 2,
        "dns_a_ttl": 300,
        "dns_mx_count": 1,
        "dns_ns_count": 2,
        "dns_txt_count": 2,
        "dns_has_spf": True,
        "dns_has_dmarc": True,
    }


def test_dns_timeout_is_missing_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(domain, "_dns_query", _fake_dns({("meridianbank.com", "MX"): None}))
    f = domain.dns_features("meridianbank.com", "meridianbank.com")
    assert f["dns_mx_count"] is None  # unknown, not "no MX"
    assert f["dns_a_count"] == 0  # NXDOMAIN / no answer is a real answer


# ---- redirect chain -------------------------------------------------------------------------


def _fake_http(chain: dict[str, tuple[int, str | None]]) -> Any:
    def head(url: str) -> tuple[int, str | None]:
        return chain[url]

    return head


def test_redirect_chain_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.conftest import FAKE_DNS

    monkeypatch.setitem(FAKE_DNS, "bit.ly", ["93.184.215.14"])
    monkeypatch.setattr(
        domain,
        "_http_head",
        _fake_http(
            {
                "https://bit.ly/abc": (301, "https://example.com/landing"),
                "https://example.com/landing": (200, None),
            }
        ),
    )
    chain = domain.follow_redirects("https://bit.ly/abc")
    assert chain.hops == ["bit.ly", "example.com"]
    assert chain.final_url == "https://example.com/landing"
    assert not chain.blocked and not chain.truncated


def test_redirect_to_private_address_blocked(monkeypatch: pytest.MonkeyPatch) -> None:
    """SSRF: a public URL that redirects to 127.0.0.1 must never be requested."""
    calls: list[str] = []

    def head(url: str) -> tuple[int, str | None]:
        calls.append(url)
        return 302, "http://127.0.0.1/admin"

    monkeypatch.setattr(domain, "_http_head", head)
    chain = domain.follow_redirects("https://example.com/r")
    assert chain.blocked is True
    assert calls == ["https://example.com/r"]


def test_redirect_loop_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(domain, "_http_head", lambda url: (302, "https://example.com/loop"))
    chain = domain.follow_redirects("https://example.com/loop", max_hops=10)
    assert chain.truncated is True
    assert len(chain.hops) == 11  # the original request + 10 redirects


def test_redirect_network_error_is_missing() -> None:
    chain = domain.follow_redirects("https://example.com/")  # conftest: HTTP fails
    assert chain.error == "ConnectError" and chain.final_url is None


# ---- analyze_url (contract) -----------------------------------------------------------------


def test_analyze_url_offline_is_partial_not_failed() -> None:
    r = analyze_url("https://example.com/login")
    assert r.layer == "url_intel"
    assert r.status == "partial"
    assert r.features["url_length"] > 0
    assert r.features["domain_age_days"] is None  # never guessed
    assert {"missing:registration", "missing:dns", "missing:redirects"} <= set(r.flags)
    assert "suspicious_keyword:login" in r.flags
    assert r.features["tld"] == "com"
    assert r.duration_ms >= 0


def test_analyze_url_full_data_is_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(domain, "_fetch_rdap_json", lambda d: RDAP_FIXTURE)
    monkeypatch.setattr(
        domain,
        "_dns_query",
        _fake_dns(
            {
                ("example.com", "A"): ["93.184.215.14"],
                ("example.com", "MX"): ["0 ."],
                ("example.com", "NS"): ["a.iana-servers.net."],
                ("example.com", "TXT"): ["v=spf1 -all"],
                ("_dmarc.example.com", "TXT"): ["v=DMARC1; p=reject"],
            }
        ),
    )
    monkeypatch.setattr(domain, "_http_head", lambda url: (200, None))
    monkeypatch.setattr(domain, "datetime", _FrozenDatetime)
    r = analyze_url("https://example.com/")
    assert r.status == "ok", r.flags
    assert r.features["domain_age_days"] == 2  # registered 2026-11-28, "now" 2026-12-01
    assert "new_domain" in r.flags
    assert r.features["redirect_count"] == 0
    assert r.features["redirect_final_domain_differs"] is False
    assert r.to_dict()["layer"] == "url_intel"


def test_network_switch_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("URL_INTEL_NETWORK", "0")
    monkeypatch.setattr(domain, "_http_head", lambda url: pytest.fail("network used"))
    r = analyze_url("https://example.com/")
    assert r.status == "partial"


def test_analyze_url_exception_becomes_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    import layers.url_intel as ui

    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(ui, "domain_features", boom)
    r = analyze_url("https://example.com/")
    assert r.status == "failed" and r.flags == ["error:RuntimeError"]


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> "_FrozenDatetime":
        return cls.fromtimestamp(NOW.timestamp(), tz)
