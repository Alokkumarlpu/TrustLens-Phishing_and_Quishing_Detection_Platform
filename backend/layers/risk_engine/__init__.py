"""Layer 4: ML Risk Engine (owner P3).

``score(results)``: score = round(100 * calibrated probability), verdict from the configurable
bands, top 3 reasons from SHAP on the base tree model.

The model bundle (``MODEL_PATH``, default ``backend/models/model_v0.joblib``) is produced by
``python -m layers.risk_engine.train`` and loaded once (``load_model``, called at API startup).
If no model file exists, ``score`` falls back to the clearly-labelled Phase 0 stub so the rest
of the pipeline keeps working; that result carries the ``model_unavailable`` flag.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

from layers.contract import LayerResult, timed

log = logging.getLogger(__name__)

STUB_SCORE = 12
STUB_MODEL_VERSION = "stub-0.0.0"
DEFAULT_SAFE_MAX = 29
DEFAULT_SUSPICIOUS_MAX = 69
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "model_v0.joblib"

_lock = threading.Lock()
_bundle: dict[str, Any] | None = None
_loaded = False


def model_path() -> Path:
    return Path(os.environ.get("MODEL_PATH") or DEFAULT_MODEL_PATH)


def load_model(path: Path | None = None, *, reload: bool = False) -> dict[str, Any] | None:
    """Load the joblib bundle once per process. Returns None when no model file exists."""
    global _bundle, _loaded
    with _lock:
        if _loaded and not reload:
            return _bundle
        p = path or model_path()
        if p.is_file():
            import joblib

            _bundle = joblib.load(p)  # our own artefact, written by train.py
            log.info("loaded model %s from %s", _bundle.get("version"), p)
        else:
            _bundle = None
            log.warning("no model at %s: risk_engine uses the Phase 0 stub", p)
        _loaded = True
        return _bundle


def set_model(bundle: dict[str, Any] | None) -> None:
    """Inject a bundle (tests)."""
    global _bundle, _loaded
    with _lock:
        _bundle, _loaded = bundle, True


def model_version() -> str:
    b = load_model()
    return str(b["version"]) if b else STUB_MODEL_VERSION


def verdict_for(
    score: int, safe_max: int = DEFAULT_SAFE_MAX, suspicious_max: int = DEFAULT_SUSPICIOUS_MAX
) -> str:
    """Map a 0-100 score to the stored verdict: safe / suspicious / malicious."""
    if not 0 <= score <= 100:
        raise ValueError("score must be within 0-100")
    if score <= safe_max:
        return "safe"
    if score <= suspicious_max:
        return "suspicious"
    return "malicious"


def shap_contributions(bundle: dict[str, Any], x: Any) -> list[float]:
    """SHAP values (log-odds space) of the base tree model for one row."""
    import numpy as np
    import shap

    explainer = bundle.get("_explainer")
    if explainer is None:
        explainer = shap.TreeExplainer(bundle["base_model"])
        bundle["_explainer"] = explainer
    sv = explainer.shap_values(x)
    if isinstance(sv, list):  # older shap / LightGBM: one array per class
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (rows, features, classes)
        sv = sv[:, :, 1]
    return [float(v) for v in sv[0]]


@timed("risk_engine")
def score(
    results: list[LayerResult],
    *,
    safe_max: int = DEFAULT_SAFE_MAX,
    suspicious_max: int = DEFAULT_SUSPICIOUS_MAX,
) -> LayerResult:
    bundle = load_model()
    degraded = [r.layer for r in results if r.status != "ok"]
    if bundle is None:
        return _stub_score(results, degraded, safe_max, suspicious_max)

    from layers.risk_engine.features import vector_from_layer
    from layers.risk_engine.reasons import top_reasons

    url_layer = next((r for r in results if r.layer == "url_intel" and r.status != "failed"), None)
    if url_layer is None:
        # Model v0 needs Layer 2 features; without them there is nothing to score.
        return LayerResult(
            layer="risk_engine",
            status="failed",
            features={"model_version": bundle["version"], "layers_run": [r.layer for r in results]},
            flags=["no_url_features"],
        )

    x = vector_from_layer(url_layer.features, str(url_layer.features.get("tld") or ""), bundle)
    prob = float(bundle["model"].predict_proba(x)[0, 1])
    value = max(0, min(100, round(100 * prob)))
    verdict = verdict_for(value, safe_max, suspicious_max)
    contribs = shap_contributions(bundle, x)
    reasons = top_reasons(bundle["features"], list(x[0]), contribs, risky=value > safe_max)

    flags = [f"degraded:{name}" for name in degraded]
    if degraded:
        reasons.append("Some checks did not complete, so analysis coverage is lower.")
    return LayerResult(
        layer="risk_engine",
        status="partial" if degraded else "ok",
        features={
            "score": value,
            "probability": round(prob, 4),
            "verdict": verdict,
            "reasons": reasons,
            "model_version": bundle["version"],
            "model_inputs": "url_intel lexical features",
            "layers_run": [r.layer for r in results],
        },
        flags=flags,
    )


def _stub_score(
    results: list[LayerResult], degraded: list[str], safe_max: int, suspicious_max: int
) -> LayerResult:
    reasons = ["STUB RESULT: no trained model is loaded, so this is NOT a real risk estimate."]
    flags = ["stub", "model_unavailable"]
    if degraded:
        reasons.append("Some checks did not complete, so coverage is lower.")
        flags += [f"degraded:{name}" for name in degraded]
    return LayerResult(
        layer="risk_engine",
        status="partial" if degraded else "ok",
        features={
            "stub": True,
            "score": STUB_SCORE,
            "probability": STUB_SCORE / 100,
            "verdict": verdict_for(STUB_SCORE, safe_max, suspicious_max),
            "reasons": reasons,
            "model_version": STUB_MODEL_VERSION,
            "layers_run": [r.layer for r in results],
        },
        flags=flags,
    )


__all__ = [
    "score",
    "verdict_for",
    "load_model",
    "set_model",
    "model_version",
    "STUB_MODEL_VERSION",
    "STUB_SCORE",
]
