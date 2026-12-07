"""Layer 4 tests: training pipeline mechanics, scoring, verdict bands, SHAP reasons, API.

The CSV built here is a SYNTHETIC test fixture (fictional domains) that only checks the code
runs end to end. Its metrics mean nothing and are written to a temp dir, never to docs/.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from layers import risk_engine
from layers.contract import LayerResult
from layers.risk_engine import train
from layers.risk_engine.reasons import describe, top_reasons
from layers.url_intel import analyze_url


def _synthetic_csv(path: Path, n: int = 240) -> Path:
    rows = []
    for i in range(n):
        day = f"2026-{1 + i % 10:02d}-{1 + i % 27:02d}T00:00:00Z"
        rows.append(
            {
                "url": f"https://www.meridianshop{i}.com/products/item{i % 7}",
                "label": "benign",
                "source": "synthetic_benign",
                "collected_at": day,
            }
        )
        rows.append(
            {
                "url": f"http://meridian-bank-login-verify{i}.xyz/account/update?id={i}&k=otp",
                "label": "phishing",
                "source": "synthetic_phish",
                "collected_at": day,
            }
        )
    rows.append(dict(rows[0]))  # exact duplicate
    rows.append({**rows[2], "label": "phishing"})  # same URL, conflicting label
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    tmp = tmp_path_factory.mktemp("train")
    mp = pytest.MonkeyPatch()
    mp.setattr(train, "RESULTS_MD", tmp / "results_v0.md")
    mp.setattr(train, "DATA_LOG_MD", tmp / "data_log.md")
    mp.setattr(train, "MODEL_OUT", tmp / "model_v0.joblib")
    (tmp / "data_log.md").write_text("# Data log\n\n| _none yet_ | | | | | |\n", encoding="utf-8")
    code = train.main(["--csv", str(_synthetic_csv(tmp / "urls.csv"))])
    mp.undo()
    assert code == 0
    yield {"dir": tmp, "bundle": joblib.load(tmp / "model_v0.joblib")}


def test_missing_csv_stops_without_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(train, "RESULTS_MD", tmp_path / "r.md")
    monkeypatch.setattr(train, "MODEL_OUT", tmp_path / "m.joblib")
    assert train.main(["--csv", str(tmp_path / "nope.csv")]) == 2
    assert "STOP" in capsys.readouterr().err
    assert not (tmp_path / "r.md").exists() and not (tmp_path / "m.joblib").exists()


def test_bad_labels_stop(tmp_path: Path) -> None:
    p = tmp_path / "bad.csv"
    pd.DataFrame(
        [{"url": "https://a.com/", "label": "maybe", "source": "s", "collected_at": ""}]
    ).to_csv(p, index=False)
    assert train.main(["--csv", str(p)]) == 2


def test_cleaning_dedupes_and_drops_conflicts(tmp_path: Path) -> None:
    df, log = train.load_dataset(_synthetic_csv(tmp_path / "u.csv", n=10))
    assert log["rows_raw"] == 22
    assert log["dropped_label_conflicts"] == 2  # both copies of the conflicted URL
    assert log["dropped_duplicates"] == 1
    assert len(df) == 19
    assert df["url_norm"].is_unique


def test_splits_are_disjoint(tmp_path: Path) -> None:
    df, _ = train.load_dataset(_synthetic_csv(tmp_path / "u.csv", n=60))
    splits = {s.name: s for s in train.make_splits(df)}
    dd = splits["domain-disjoint"]
    assert not set(df.loc[dd.train, "domain"]) & set(df.loc[dd.test, "domain"])
    td = splits["time-disjoint"]
    assert df.loc[td.train, "collected_at"].max() <= df.loc[td.test, "collected_at"].min()


def test_training_outputs(trained: dict[str, Any]) -> None:
    b = trained["bundle"]
    assert b["algo"] in train.TREE_MODELS
    assert b["version"].startswith("v0-")
    assert b["features"] == list(risk_engine.features.FEATURE_NAMES)
    report = (trained["dir"] / "results_v0.md").read_text(encoding="utf-8")
    for split in ("random stratified", "domain-disjoint", "time-disjoint"):
        for model in ("LogisticRegression", "DecisionTree", "XGBoost", "LightGBM"):
            assert f"| {split} | {model} |" in report
    assert "`source` determines the label exactly" in report
    log = (trained["dir"] / "data_log.md").read_text(encoding="utf-8")
    assert "synthetic_phish" in log and "_none yet_" not in log


# ---- scoring --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "verdict"),
    [
        (0, "safe"),
        (29, "safe"),
        (30, "suspicious"),
        (69, "suspicious"),
        (70, "malicious"),
        (100, "malicious"),
    ],
)
def test_verdict_bands(value: int, verdict: str) -> None:
    assert risk_engine.verdict_for(value) == verdict


def test_score_with_model(trained: dict[str, Any]) -> None:
    risk_engine.set_model(trained["bundle"])
    for url in (
        "https://www.meridianshop5.com/products/item1",
        "http://meridian-bank-login-verify5.xyz/account/update?id=1",
    ):
        r = risk_engine.score([analyze_url(url)])
        f = r.features
        assert r.status == "partial"  # url_intel is partial offline
        assert "stub" not in r.flags
        assert 0 <= f["score"] <= 100
        assert (
            f["score"] == round(100 * f["probability"])
            or abs(f["score"] - 100 * f["probability"]) <= 0.5
        )
        assert f["verdict"] == risk_engine.verdict_for(f["score"])
        model_reasons = [x for x in f["reasons"] if "risk)." in x]
        assert 1 <= len(model_reasons) <= 3
        assert f["model_version"] == trained["bundle"]["version"]


def test_score_without_url_layer_fails_cleanly(trained: dict[str, Any]) -> None:
    risk_engine.set_model(trained["bundle"])
    r = risk_engine.score([LayerResult(layer="qr_intel", status="failed")])
    assert r.status == "failed" and "no_url_features" in r.flags


def test_stub_when_no_model() -> None:
    r = risk_engine.score([analyze_url("https://example.com/")])
    assert "model_unavailable" in r.flags and "STUB" in r.features["reasons"][0]


def test_reason_sentences() -> None:
    assert describe("is_ip_host", 1.0) == "The link uses a raw IP address instead of a domain name"
    assert describe("url_length", 78.0) == "The web address is 78 characters long"
    reasons = top_reasons(
        ["url_length", "is_ip_host", "kw_login", "num_dots"],
        [120.0, 1.0, 1.0, 3.0],
        [0.4, 1.2, 0.8, -0.3],
        risky=True,
    )
    assert reasons == [
        "The link uses a raw IP address instead of a domain name (raises the risk).",
        "The address contains the word 'login' (raises the risk).",
        "The web address is 120 characters long (raises the risk).",
    ]
    safe = top_reasons(["num_dots", "url_length"], [3.0, 20.0], [-0.3, 0.1], risky=False)
    assert safe == ["The address contains 3 dots (lowers the risk)."]


def test_api_returns_real_score(trained: dict[str, Any], client: TestClient) -> None:
    risk_engine.set_model(trained["bundle"])
    assert client.get("/api/health").json()["model_version"] == trained["bundle"]["version"]
    scan_id = client.post("/api/scan/url", json={"url": "https://example.com/"}).json()["scan_id"]
    body = client.get(f"/api/scan/{scan_id}").json()
    assert body["status"] == "done"
    assert body["model_version"] == trained["bundle"]["version"]
    assert body["reasons"] and not any("STUB" in r for r in body["reasons"])
