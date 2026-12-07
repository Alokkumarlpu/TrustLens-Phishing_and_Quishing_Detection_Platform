"""ORM models. Mirrors the 'Database schema' section of CLAUDE.md exactly."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    CHAR,
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    false,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base

JSONType = JSON().with_variant(JSONB(), "postgresql")


def utcnow() -> datetime:
    return datetime.now(UTC)


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(Uuid, primary_key=True, default=uuid.uuid4)


def _created_at() -> Mapped[datetime | None]:
    return mapped_column(DateTime(timezone=True), default=utcnow, server_default=func.now())


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[uuid.UUID] = _uuid_pk()
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(254), unique=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)  # Argon2/bcrypt
    email_verified: Mapped[bool | None] = mapped_column(default=False, server_default=false())
    retention_days: Mapped[int | None] = mapped_column(
        SmallInteger, default=90, server_default=text("90")
    )
    created_at: Mapped[datetime | None] = _created_at()


class Scan(Base):
    __tablename__ = "scans"
    __table_args__ = (
        CheckConstraint("input_type IN ('qr','url','webpage')", name="ck_scans_input_type"),
        CheckConstraint("status IN ('queued','running','done','failed')", name="ck_scans_status"),
        CheckConstraint("score BETWEEN 0 AND 100", name="ck_scans_score"),
        CheckConstraint("verdict IN ('safe','suspicious','malicious')", name="ck_scans_verdict"),
        Index("ix_scans_user_id_created_at", "user_id", "created_at"),
        Index("ix_scans_verdict", "verdict"),
    )

    scan_id: Mapped[uuid.UUID] = _uuid_pk()
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE")
    )
    input_type: Mapped[str | None] = mapped_column(String(10))
    input_value: Mapped[str | None] = mapped_column(Text)
    input_hash: Mapped[str] = mapped_column(CHAR(64), nullable=False)  # SHA-256 hex
    status: Mapped[str | None] = mapped_column(String(10), default="queued")
    score: Mapped[int | None] = mapped_column(SmallInteger)
    verdict: Mapped[str | None] = mapped_column(String(12))
    model_version: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[datetime | None] = _created_at()

    layer_results: Mapped[list[LayerResultRow]] = relationship(
        back_populates="scan",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="LayerResultRow.layer",
    )


class LayerResultRow(Base):
    __tablename__ = "layer_results"
    __table_args__ = (
        CheckConstraint("layer BETWEEN 1 AND 4", name="ck_layer_results_layer"),
        CheckConstraint("status IN ('ok','partial','failed')", name="ck_layer_results_status"),
        UniqueConstraint("scan_id", "layer", name="uq_layer_results_scan_layer"),
        Index("ix_layer_results_scan_id_layer", "scan_id", "layer"),
    )

    result_id: Mapped[uuid.UUID] = _uuid_pk()
    scan_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("scans.scan_id", ondelete="CASCADE")
    )
    layer: Mapped[int | None] = mapped_column(SmallInteger)
    status: Mapped[str | None] = mapped_column(String(8))
    features: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    flags: Mapped[list[str] | None] = mapped_column(JSONType)
    duration_ms: Mapped[int | None] = mapped_column(Integer)

    scan: Mapped[Scan | None] = relationship(back_populates="layer_results")


class Artifact(Base):
    __tablename__ = "artifacts"
    __table_args__ = (
        CheckConstraint(
            "type IN ('screenshot','html','redirects','network','rdap')",
            name="ck_artifacts_type",
        ),
    )

    artifact_id: Mapped[uuid.UUID] = _uuid_pk()
    scan_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("scans.scan_id", ondelete="CASCADE")
    )
    type: Mapped[str | None] = mapped_column(String(20))
    path: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime | None] = _created_at()


class Report(Base):
    __tablename__ = "reports"

    report_id: Mapped[uuid.UUID] = _uuid_pk()
    scan_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("scans.scan_id", ondelete="CASCADE"), unique=True
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE")
    )
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    created_at: Mapped[datetime | None] = _created_at()


class Feedback(Base):
    __tablename__ = "feedback"

    feedback_id: Mapped[uuid.UUID] = _uuid_pk()
    scan_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("scans.scan_id", ondelete="CASCADE")
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.user_id", ondelete="CASCADE")
    )
    feedback_type: Mapped[str | None] = mapped_column(String(30))
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime | None] = _created_at()
