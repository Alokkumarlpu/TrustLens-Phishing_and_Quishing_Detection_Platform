"""Turn SHAP contributions into short plain-language reasons.

SHAP is computed on the base tree model (CLAUDE.md design risk 4); the calibrator only rescales
the probability, so it does not change which features drove the result.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

# feature -> function(value) -> sentence describing the observed value.
_N = Callable[[float], str]


def _count(singular: str, plural: str | None = None) -> _N:
    plural = plural or singular + "s"
    return lambda v: f"{int(v)} {singular if int(v) == 1 else plural}"


def _bool(yes: str, no: str) -> _N:
    return lambda v: yes if v else no


TEMPLATES: dict[str, _N] = {
    "url_length": lambda v: f"The web address is {int(v)} characters long",
    "host_length": lambda v: f"The domain name is {int(v)} characters long",
    "path_length": lambda v: f"The part after the domain is {int(v)} characters long",
    "query_length": lambda v: f"The query string is {int(v)} characters long",
    "num_path_segments": lambda v: f"The address has {_count('folder level')(v)}",
    "num_query_params": lambda v: f"The address has {_count('query parameter')(v)}",
    "num_dots": lambda v: f"The address contains {_count('dot')(v)}",
    "host_num_dots": lambda v: f"The domain name contains {_count('dot')(v)}",
    "num_subdomains": lambda v: f"The domain has {_count('subdomain')(v)}",
    "subdomain_length": lambda v: f"The subdomain part is {int(v)} characters long",
    "subdomain_entropy": lambda v: f"The subdomain has a randomness (entropy) score of {v:.2f}",
    "host_entropy": lambda v: f"The domain name has a randomness (entropy) score of {v:.2f}",
    "num_at": lambda v: f"The address contains {_count('@ sign')(v)}",
    "num_percent": lambda v: f"The address contains {_count('% sign')(v)}",
    "num_question": lambda v: f"The address contains {_count('? sign')(v)}",
    "num_equals": lambda v: f"The address contains {_count('= sign')(v)}",
    "num_ampersand": lambda v: f"The address contains {_count('& sign')(v)}",
    "num_tilde": lambda v: f"The address contains {_count('~ sign')(v)}",
    "num_underscore": lambda v: f"The address contains {_count('underscore')(v)}",
    "num_double_slash_in_path": lambda v: f"The address contains {_count('extra //')(v)}",
    "num_hyphens": lambda v: f"The address contains {_count('hyphen')(v)}",
    "host_num_hyphens": lambda v: f"The domain name contains {_count('hyphen')(v)}",
    "num_percent_encoded": lambda v: f"The address has {_count('encoded character')(v)}",
    "has_at_symbol": _bool(
        "The address hides its real destination behind an @ sign",
        "The address has no @ sign hiding the real destination",
    ),
    "has_port": _bool("The address uses an unusual port number", "The address uses a normal port"),
    "is_https": _bool("The address uses HTTPS", "The address does not use HTTPS"),
    "num_digits": lambda v: f"The address contains {_count('digit')(v)}",
    "digit_ratio": lambda v: f"{round(v * 100)}% of the address is digits",
    "host_num_digits": lambda v: f"The domain name contains {_count('digit')(v)}",
    "is_ip_host": _bool(
        "The link uses a raw IP address instead of a domain name",
        "The link uses a domain name, not a raw IP address",
    ),
    "is_shortener": _bool(
        "The link uses a URL shortener, which hides the destination",
        "The link is not a shortened link",
    ),
    "has_punycode": _bool(
        "The domain uses punycode (xn--), which can disguise look-alike letters",
        "The domain does not use punycode",
    ),
    "has_non_ascii_host": _bool(
        "The domain contains non-Latin characters", "The domain uses only plain Latin characters"
    ),
    "mixed_script_host": _bool(
        "The domain mixes alphabets (for example Latin and Cyrillic look-alikes)",
        "The domain does not mix alphabets",
    ),
    "tld_length": lambda v: f"The domain ending is {int(v)} characters long",
    "tld_is_cctld": _bool("The domain uses a country ending", "The domain uses a generic ending"),
    "tld_in_subdomain_or_path": _bool(
        "A domain ending like '.com' appears inside the address, a common disguise trick",
        "No fake domain ending appears inside the address",
    ),
    "num_keywords": lambda v: f"The address contains {_count('sensitive word')(v)} "
    "(login, verify, account, ...)",
    "tld_phish_rate": lambda v: f"In our training data, {round(v * 100)}% of addresses with "
    "this domain ending were phishing",
}
for _kw in (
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
):
    TEMPLATES[f"kw_{_kw}"] = _bool(
        f"The address contains the word '{_kw}'", f"The address does not contain '{_kw}'"
    )


def describe(feature: str, value: float) -> str:
    fn = TEMPLATES.get(feature)
    return fn(value) if fn else f"{feature} = {value:g}"


def top_reasons(
    names: Sequence[str],
    values: Sequence[float],
    contributions: Sequence[float],
    *,
    risky: bool,
    k: int = 3,
) -> list[str]:
    """Top ``k`` features pushing towards the verdict, as sentences.

    ``risky`` True -> features that raised the score; False -> features that lowered it.
    """
    ranked = sorted(
        (c, n, v) for c, n, v in zip(contributions, names, values, strict=True) if (c > 0) == risky
    )
    if risky:
        ranked.reverse()
    suffix = " (raises the risk)." if risky else " (lowers the risk)."
    return [describe(n, v) + suffix for c, n, v in ranked[:k] if c != 0]


__all__ = ["describe", "top_reasons", "TEMPLATES"]
