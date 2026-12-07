"""Model feature matrix shared by training and inference (so they can never drift apart).

Model v0 uses Layer 2 *lexical* features only, plus ``tld_phish_rate``: the smoothed share of
phishing URLs per TLD, computed from the **training fold only** and saved with the model.
Domain features (RDAP/DNS/redirects) are collected at scan time but are not model inputs in
v0: looked up today for historical feed URLs, they would describe the takedown, not the attack
(dead phishing domains have no DNS), which is label leakage. See docs/results_v0.md.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from layers.url_intel.lexical import LEXICAL_FEATURES, extract_url_features, split_host
from layers.url_intel.normalise import normalise_url

TLD_FEATURE = "tld_phish_rate"
FEATURE_NAMES: tuple[str, ...] = (*LEXICAL_FEATURES, TLD_FEATURE)
TLD_SMOOTHING = 20.0  # pseudo-count pulling rare TLDs towards the prior


def tld_of(url: str) -> str:
    from urllib.parse import urlsplit

    host = (urlsplit(normalise_url(url)).hostname or "").lower()
    suffix = split_host(host)[2]
    return suffix.split(".")[-1] if suffix else ""


def fit_tld_table(tlds: Iterable[str], labels: Iterable[int]) -> tuple[dict[str, float], float]:
    """Smoothed per-TLD phishing rate from training rows. Returns (table, prior)."""
    df = pd.DataFrame({"tld": list(tlds), "y": list(labels)})
    prior = float(df["y"].mean())
    g = df.groupby("tld")["y"].agg(["sum", "count"])
    rate = (g["sum"] + TLD_SMOOTHING * prior) / (g["count"] + TLD_SMOOTHING)
    return {str(k): round(float(v), 6) for k, v in rate.items()}, prior


def lexical_frame(urls: Iterable[str]) -> pd.DataFrame:
    rows = [extract_url_features(u) for u in urls]
    return pd.DataFrame(rows, columns=list(LEXICAL_FEATURES)).astype(float)


def add_tld_feature(
    lex: pd.DataFrame, tlds: Iterable[str], table: Mapping[str, float], prior: float
) -> pd.DataFrame:
    out = lex.copy()
    out[TLD_FEATURE] = [table.get(t, prior) for t in tlds]
    return out[list(FEATURE_NAMES)]


def vector_from_layer(
    features: Mapping[str, Any], tld: str, bundle: Mapping[str, Any]
) -> np.ndarray:
    """Build one model row from a url_intel LayerResult's features. Missing -> NaN."""
    row = []
    for name in bundle["features"]:
        if name == TLD_FEATURE:
            row.append(bundle["tld_table"].get(tld, bundle["tld_prior"]))
            continue
        v = features.get(name)
        row.append(np.nan if v is None else float(v))
    return np.asarray([row], dtype=float)


__all__ = [
    "FEATURE_NAMES",
    "TLD_FEATURE",
    "fit_tld_table",
    "lexical_frame",
    "add_tld_feature",
    "vector_from_layer",
    "tld_of",
]
