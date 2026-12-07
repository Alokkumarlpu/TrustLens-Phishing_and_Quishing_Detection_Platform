import json

import pytest

from layers.contract import STATUSES, LayerResult, timed
from layers.qr_intel import analyze_qr
from layers.risk_engine import score, verdict_for
from layers.url_intel import analyze_url
from layers.webpage_intel import analyze_page

CONTRACT_KEYS = {"layer", "status", "features", "flags", "duration_ms"}


def assert_contract(result: LayerResult, layer: str) -> None:
    assert isinstance(result, LayerResult)
    d = result.to_dict()
    assert set(d) == CONTRACT_KEYS
    assert d["layer"] == layer
    assert d["status"] in STATUSES
    assert isinstance(d["features"], dict)
    assert isinstance(d["flags"], list) and all(isinstance(f, str) for f in d["flags"])
    assert isinstance(d["duration_ms"], int) and d["duration_ms"] >= 0
    json.dumps(d)  # must be JSON-serialisable


def test_qr_stub() -> None:
    r = analyze_qr(b"not really an image")
    assert_contract(r, "qr_intel")
    assert "stub" in r.flags and r.features["stub"] is True


def test_url_layer_contract() -> None:
    r = analyze_url("https://example.com")  # real Layer 2; lookups are mocked offline
    assert_contract(r, "url_intel")
    assert "stub" not in r.flags and r.status == "partial"


def test_page_stub() -> None:
    r = analyze_page("https://example.com")
    assert_contract(r, "webpage_intel")
    assert "stub" in r.flags and r.features["stub"] is True


def test_risk_engine_stub() -> None:
    r = score([analyze_url("https://example.com"), analyze_page("https://example.com")])
    assert_contract(r, "risk_engine")
    assert "stub" in r.flags
    assert 0 <= r.features["score"] <= 100
    assert r.features["verdict"] in {"safe", "suspicious", "malicious"}
    assert r.features["reasons"]


def test_risk_engine_marks_degraded_input_partial() -> None:
    failed = LayerResult(layer="webpage_intel", status="failed")
    r = score([analyze_url("https://example.com"), failed])
    assert r.status == "partial"
    assert "degraded:webpage_intel" in r.flags


def test_timed_turns_exceptions_into_failed() -> None:
    @timed("url_intel")
    def boom(url: str) -> LayerResult:
        raise RuntimeError("kaboom")

    r = boom("https://example.com")
    assert_contract(r, "url_intel")
    assert r.status == "failed"
    assert r.flags == ["error:RuntimeError"]


def test_timed_rejects_wrong_return_type() -> None:
    @timed("url_intel")
    def bad(url: str) -> LayerResult:
        return {"not": "a LayerResult"}  # type: ignore[return-value]

    assert bad("x").status == "failed"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"layer": "nope", "status": "ok"},
        {"layer": "url_intel", "status": "great"},
        {"layer": "url_intel", "status": "ok", "flags": [1]},
        {"layer": "url_intel", "status": "ok", "duration_ms": -1},
    ],
)
def test_layer_result_validates(kwargs: dict[str, object]) -> None:
    with pytest.raises((ValueError, TypeError)):
        LayerResult(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0, "safe"), (29, "safe"), (30, "suspicious"), (69, "suspicious"), (70, "malicious")],
)
def test_verdict_thresholds(value: int, expected: str) -> None:
    assert verdict_for(value) == expected
