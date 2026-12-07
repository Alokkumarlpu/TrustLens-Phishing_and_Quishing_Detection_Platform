import base64
import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient

# A real 1x1 PNG.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _assert_stub_result(body: dict[str, Any], expected_layers: list[str]) -> None:
    assert body["status"] == "done"
    assert 0 <= body["score"] <= 100
    assert body["verdict"] in {"safe", "suspicious", "malicious"}
    assert body["reasons"] and "STUB" in body["reasons"][0]
    assert body["disclaimer"]
    assert [lr["layer"] for lr in body["layers"]] == expected_layers
    for lr in body["layers"]:
        assert set(lr) == {"layer", "status", "features", "flags", "duration_ms"}
        assert lr["status"] in {"ok", "partial", "failed"}
        if lr["layer"] == "url_intel":
            # Real Layer 2; network lookups are mocked to fail -> partial, never a crash.
            assert "stub" not in lr["flags"]
            assert lr["status"] == "partial"
            assert lr["features"]["domain_age_days"] is None
        else:
            assert "stub" in lr["flags"]


def test_health(client: TestClient) -> None:
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_version": "stub-0.0.0"}  # no model injected


def test_url_scan_round_trip(client: TestClient) -> None:
    r = client.post("/api/scan/url", json={"url": "https://example.com"})
    assert r.status_code == 202, r.text
    scan_id = r.json()["scan_id"]
    uuid.UUID(scan_id)

    r = client.get(f"/api/scan/{scan_id}")
    assert r.status_code == 200
    body = r.json()
    assert body["input_type"] == "url"
    assert body["input_value"] == "https://example.com"
    assert body["coverage"] == ["url_intel", "webpage_intel"]
    _assert_stub_result(body, ["url_intel", "webpage_intel", "risk_engine"])


def test_url_scan_accepts_curl_default_content_type(client: TestClient) -> None:
    """`curl -d '{...}'` sends application/x-www-form-urlencoded; it must still work."""
    r = client.post(
        "/api/scan/url",
        content=b'{"url":"https://example.com"}',
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert r.status_code == 202, r.text


def test_webpage_scan_round_trip(client: TestClient) -> None:
    r = client.post("/api/scan/webpage", json={"url": "https://example.com/login"})
    assert r.status_code == 202, r.text
    body = client.get(f"/api/scan/{r.json()['scan_id']}").json()
    assert body["input_type"] == "webpage"
    _assert_stub_result(body, ["url_intel", "webpage_intel", "risk_engine"])


def test_qr_scan_round_trip(client: TestClient) -> None:
    r = client.post("/api/scan/qr", files={"file": ("qr.png", TINY_PNG, "image/png")})
    assert r.status_code == 202, r.text
    body = client.get(f"/api/scan/{r.json()['scan_id']}").json()
    assert body["input_type"] == "qr"
    assert body["input_value"] is None  # image is not stored, only hashed
    _assert_stub_result(body, ["qr_intel", "url_intel", "webpage_intel", "risk_engine"])


@pytest.mark.parametrize("path", ["/api/scan/url", "/api/scan/webpage"])
@pytest.mark.parametrize(
    "url",
    ["http://127.0.0.1", "http://169.254.169.254", "http://169.254.169.254/latest/meta-data/"],
)
def test_ssrf_targets_rejected(client: TestClient, path: str, url: str) -> None:
    r = client.post(path, json={"url": url})
    assert r.status_code == 400
    assert "detail" in r.json()


def test_bad_json_rejected(client: TestClient) -> None:
    assert client.post("/api/scan/url", content=b"not json").status_code == 422
    assert client.post("/api/scan/url", json={"nope": 1}).status_code == 422


def test_oversized_upload_rejected(client: TestClient) -> None:
    big = TINY_PNG + b"\x00" * (10 * 1024 * 1024)
    r = client.post("/api/scan/qr", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_non_image_upload_rejected(client: TestClient) -> None:
    r = client.post("/api/scan/qr", files={"file": ("x.pdf", b"%PDF-1.7", "application/pdf")})
    assert r.status_code == 415


def test_unknown_scan_404(client: TestClient) -> None:
    assert client.get(f"/api/scan/{uuid.uuid4()}").status_code == 404


def test_history(client: TestClient) -> None:
    client.post("/api/scan/url", json={"url": "https://example.com/a"})
    client.post("/api/scan/webpage", json={"url": "https://example.com/b"})
    r = client.get("/api/history", params={"page": 1, "page_size": 10})
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 2 and len(body["items"]) == 2

    r = client.get("/api/history", params={"input_type": "webpage"})
    assert r.status_code == 200 and r.json()["total"] == 1
    r = client.get("/api/history", params={"q": "/a"})
    assert r.status_code == 200 and r.json()["total"] == 1
    r = client.get("/api/history", params={"page_size": 1, "page": 2})
    assert r.status_code == 200 and len(r.json()["items"]) == 1


def test_feedback(client: TestClient) -> None:
    scan_id = client.post("/api/scan/url", json={"url": "https://example.com"}).json()["scan_id"]
    r = client.post(
        "/api/feedback",
        json={"scan_id": scan_id, "feedback_type": "actually_malicious", "comment": "test"},
    )
    assert r.status_code == 201, r.text
    assert r.json()["scan_id"] == scan_id
    uuid.UUID(r.json()["feedback_id"])


def test_feedback_unknown_scan_404(client: TestClient) -> None:
    r = client.post("/api/feedback", json={"scan_id": str(uuid.uuid4()), "comment": "x"})
    assert r.status_code == 404
