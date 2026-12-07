"""HTTP routes: the 7 endpoints listed in CLAUDE.md."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.models import Feedback, Scan
from app.pipeline import run_scan
from app.schemas import (
    FeedbackIn,
    FeedbackOut,
    HealthOut,
    HistoryItem,
    HistoryOut,
    LayerOut,
    ScanCreated,
    ScanOut,
    UrlScanRequest,
)
from app.validation import (
    UnsafeURLError,
    UploadRejectedError,
    sha256_hex,
    validate_upload,
    validate_url,
)
from layers.contract import LAYER_NAMES
from layers.risk_engine import model_version

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")
DB = Annotated[Session, Depends(get_db)]

_URL_BODY_OPENAPI: dict[str, Any] = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {"schema": UrlScanRequest.model_json_schema()}},
    }
}


async def url_body(request: Request) -> UrlScanRequest:
    """Parse ``{"url": ...}`` as JSON whatever the Content-Type.

    ``curl -d '{"url": ...}'`` sends form-urlencoded by default; we accept it anyway.
    """
    raw = await request.body()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "body must be JSON") from exc
    try:
        return UrlScanRequest.model_validate(data)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc


def _dispatch(scan_id: uuid.UUID, image_bytes: bytes | None = None) -> None:
    settings = get_settings()
    if settings.task_mode == "inline":
        run_scan(str(scan_id), image_bytes)
        return
    from redis import Redis
    from rq import Queue

    queue = Queue(settings.rq_queue, connection=Redis.from_url(settings.redis_url))
    queue.enqueue(run_scan, str(scan_id), image_bytes, job_timeout=settings.job_timeout_s)


def _create_and_dispatch(
    db: Session,
    input_type: str,
    input_value: str | None,
    input_hash: str,
    image_bytes: bytes | None = None,
) -> ScanCreated:
    scan = Scan(input_type=input_type, input_value=input_value, input_hash=input_hash)
    db.add(scan)
    db.commit()
    try:
        _dispatch(scan.scan_id, image_bytes)
    except Exception as exc:
        log.exception("could not queue scan %s", scan.scan_id)
        scan.status = "failed"
        db.commit()
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "scan queue unavailable") from exc
    db.refresh(scan)
    return ScanCreated(
        scan_id=scan.scan_id,
        status=scan.status or "queued",
        poll_url=f"/api/scan/{scan.scan_id}",
    )


def _url_scan(db: Session, body: UrlScanRequest, input_type: str) -> ScanCreated:
    try:
        url = validate_url(body.url, max_length=get_settings().max_url_length)
    except UnsafeURLError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
    return _create_and_dispatch(db, input_type, url, sha256_hex(url))


@router.post(
    "/scan/url",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ScanCreated,
    openapi_extra=_URL_BODY_OPENAPI,
)
def scan_url(db: DB, body: Annotated[UrlScanRequest, Depends(url_body)]) -> ScanCreated:
    return _url_scan(db, body, "url")


@router.post(
    "/scan/webpage",
    status_code=status.HTTP_202_ACCEPTED,
    response_model=ScanCreated,
    openapi_extra=_URL_BODY_OPENAPI,
)
def scan_webpage(db: DB, body: Annotated[UrlScanRequest, Depends(url_body)]) -> ScanCreated:
    return _url_scan(db, body, "webpage")


@router.post("/scan/qr", status_code=status.HTTP_202_ACCEPTED, response_model=ScanCreated)
async def scan_qr(db: DB, file: Annotated[UploadFile, File()]) -> ScanCreated:
    max_bytes = get_settings().max_upload_bytes
    data = await file.read(max_bytes + 1)  # read one extra byte to detect oversize
    try:
        validate_upload(data, file.content_type, max_bytes=max_bytes)
    except UploadRejectedError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
    # The image itself is not stored; only its hash.
    return await run_in_threadpool(_create_and_dispatch, db, "qr", None, sha256_hex(data), data)


@router.get("/scan/{scan_id}", response_model=ScanOut)
def get_scan(scan_id: uuid.UUID, db: DB) -> ScanOut:
    scan = db.get(Scan, scan_id)
    if scan is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "scan not found")
    layers = [
        LayerOut(
            layer=LAYER_NAMES[(row.layer or 1) - 1],
            status=row.status or "failed",
            features=row.features,
            flags=row.flags or [],
            duration_ms=row.duration_ms,
        )
        for row in scan.layer_results
    ]
    final = next((lr for lr in layers if lr.layer == "risk_engine"), None)
    reasons = final.features.get("reasons", []) if final else []
    return ScanOut(
        scan_id=scan.scan_id,
        input_type=scan.input_type,
        input_value=scan.input_value,
        status=scan.status,
        score=scan.score,
        verdict=scan.verdict,
        reasons=[str(r) for r in reasons],
        coverage=[lr.layer for lr in layers if lr.layer != "risk_engine" and lr.status != "failed"],
        model_version=scan.model_version,
        created_at=scan.created_at,
        layers=layers,
    )


@router.get("/history", response_model=HistoryOut)
def history(
    db: DB,
    page: Annotated[int, Query(ge=1)] = 1,
    page_size: Annotated[int, Query(ge=1, le=100)] = 20,
    verdict: Annotated[str | None, Query(pattern="^(safe|suspicious|malicious)$")] = None,
    input_type: Annotated[str | None, Query(pattern="^(qr|url|webpage)$")] = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
) -> HistoryOut:
    # TODO(auth): filter by the signed-in user once authentication exists.
    stmt = select(Scan)
    if verdict:
        stmt = stmt.where(Scan.verdict == verdict)
    if input_type:
        stmt = stmt.where(Scan.input_type == input_type)
    if date_from:
        stmt = stmt.where(Scan.created_at >= date_from)
    if date_to:
        stmt = stmt.where(Scan.created_at <= date_to)
    if q:
        stmt = stmt.where(Scan.input_value.contains(q, autoescape=True))
    total = db.scalar(select(func.count()).select_from(stmt.subquery())) or 0
    rows = db.scalars(
        stmt.order_by(Scan.created_at.desc()).offset((page - 1) * page_size).limit(page_size)
    ).all()
    items = [
        HistoryItem(
            scan_id=s.scan_id,
            input_type=s.input_type,
            input_value=s.input_value,
            status=s.status,
            score=s.score,
            verdict=s.verdict,
            created_at=s.created_at,
        )
        for s in rows
    ]
    return HistoryOut(items=items, page=page, page_size=page_size, total=total)


@router.post("/feedback", status_code=status.HTTP_201_CREATED, response_model=FeedbackOut)
def feedback(body: FeedbackIn, db: DB) -> FeedbackOut:
    if db.get(Scan, body.scan_id) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "scan not found")
    fb = Feedback(scan_id=body.scan_id, feedback_type=body.feedback_type, comment=body.comment)
    db.add(fb)
    db.commit()
    return FeedbackOut(feedback_id=fb.feedback_id, scan_id=fb.scan_id, created_at=fb.created_at)


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    return HealthOut(status="ok", model_version=model_version())
