"""Schema constraints from CLAUDE.md: cascades, uniqueness, CHECKs."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db import get_sessionmaker
from app.models import Feedback, LayerResultRow, Report, Scan, User


@pytest.fixture()
def db(client: TestClient) -> Iterator[Session]:  # client fixture creates/drops tables
    with get_sessionmaker()() as session:
        yield session


def _user(db: Session) -> User:
    u = User(full_name="Test User", email="test@example.invalid", password_hash="x" * 60)
    db.add(u)
    db.commit()
    return u


def _scan(db: Session, user: User | None = None) -> Scan:
    s = Scan(input_type="url", input_value="https://example.com", input_hash="0" * 64)
    if user is not None:
        s.user_id = user.user_id
    db.add(s)
    db.commit()
    return s


def test_defaults(db: Session) -> None:
    u = _user(db)
    db.refresh(u)
    assert u.email_verified is False and u.retention_days == 90 and u.created_at is not None
    s = _scan(db)
    assert s.status == "queued"


def test_deleting_user_cascades(db: Session) -> None:
    u = _user(db)
    s = _scan(db, u)
    db.add_all(
        [
            LayerResultRow(scan_id=s.scan_id, layer=2, status="ok", features={}, flags=[]),
            Feedback(scan_id=s.scan_id, user_id=u.user_id, comment="c"),
            Report(scan_id=s.scan_id, user_id=u.user_id, title="r"),
        ]
    )
    db.commit()
    db.delete(u)
    db.commit()
    db.expunge_all()
    for model in (Scan, LayerResultRow, Feedback, Report):
        assert db.scalar(select(func.count()).select_from(model)) == 0


def test_one_result_per_layer(db: Session) -> None:
    s = _scan(db)
    db.add(LayerResultRow(scan_id=s.scan_id, layer=2, status="ok", features={}))
    db.add(LayerResultRow(scan_id=s.scan_id, layer=2, status="ok", features={}))
    with pytest.raises(IntegrityError):
        db.commit()


@pytest.mark.parametrize(
    "fields",
    [{"input_type": "email"}, {"status": "weird"}, {"score": 101}, {"verdict": "phishing"}],
)
def test_scan_check_constraints(db: Session, fields: dict[str, object]) -> None:
    s = Scan(input_type="url", input_hash="0" * 64)
    for k, v in fields.items():
        setattr(s, k, v)
    db.add(s)
    with pytest.raises(IntegrityError):
        db.commit()
