"""Test setup: throwaway SQLite DB, inline task mode, and fake DNS (no network in tests)."""

import os
import socket
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

_TMP = Path(tempfile.mkdtemp(prefix="trustlens-tests-"))
os.environ["DATABASE_URL"] = f"sqlite:///{(_TMP / 'test.db').as_posix()}"
os.environ["TASK_MODE"] = "inline"

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import validation  # noqa: E402
from app.db import Base, get_engine  # noqa: E402
from app.main import app  # noqa: E402
from layers import risk_engine  # noqa: E402
from layers.url_intel import domain  # noqa: E402

# Documentation-range / well-known addresses only; nothing here is ever contacted.
FAKE_DNS: dict[str, list[str]] = {
    "example.com": ["93.184.215.14"],
    "internal.test": ["10.0.0.5"],
    "metadata.test": ["169.254.169.254"],
    "mixed.test": ["93.184.215.14", "127.0.0.1"],
}


def fake_resolve(host: str) -> list[str]:
    try:
        return FAKE_DNS[host]
    except KeyError:
        raise socket.gaierror(f"fake DNS: unknown host {host}") from None


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(validation, "resolve_host", fake_resolve)


def _offline(*_args: object, **_kwargs: object) -> None:
    raise AssertionError("network call in tests")


@pytest.fixture(autouse=True)
def _no_url_intel_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Layer 2 lookups all 'fail' by default (-> missing data, status partial).

    Tests that need data patch these again with canned responses.
    """

    def dns_fail(name: str, rdtype: str) -> None:
        raise domain.DNSFailure("offline test")

    def http_fail(url: str) -> None:
        raise httpx.ConnectError("offline test")

    monkeypatch.setattr(domain, "_fetch_rdap_json", lambda d: None)
    monkeypatch.setattr(domain, "_whois_query", lambda d: None)
    monkeypatch.setattr(domain, "_dns_query", dns_fail)
    monkeypatch.setattr(domain, "_http_head", http_fail)
    # Belt and braces: any real HTTP request in a test is a bug (TestClient has its own
    # transport, so it is unaffected).
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _offline)
    domain.clear_cache()


@pytest.fixture(autouse=True)
def _no_model() -> Iterator[None]:
    """Default: no trained model (stub scoring). Tests inject a model explicitly."""
    risk_engine.set_model(None)
    yield
    risk_engine.set_model(None)


@pytest.fixture()
def client() -> Iterator[TestClient]:
    with TestClient(app) as c:
        yield c
    Base.metadata.drop_all(get_engine())
