"""Scan pipeline: runs the layers for a scan and persists results.

Runs inside the RQ worker (TASK_MODE=rq) or in-process (TASK_MODE=inline, used by tests).
"""

from __future__ import annotations

import logging
import uuid

from app.config import get_settings
from app.db import get_sessionmaker
from app.models import LayerResultRow, Scan
from app.validation import UnsafeURLError, validate_url
from layers.contract import LayerResult
from layers.qr_intel import analyze_qr
from layers.risk_engine import score
from layers.url_intel import analyze_url
from layers.webpage_intel import analyze_page

log = logging.getLogger(__name__)


def execute_layers(
    input_type: str, url: str | None, image_bytes: bytes | None
) -> list[LayerResult]:
    """QR: L1 -> L2 -> L3 -> L4.  URL / webpage: L2 -> L3 -> L4."""
    settings = get_settings()
    results: list[LayerResult] = []

    if input_type == "qr":
        qr = analyze_qr(image_bytes or b"")
        results.append(qr)
        decoded = qr.features.get("decoded_url")
        url = None
        if qr.status != "failed" and isinstance(decoded, str):
            # A decoded QR payload is untrusted input too: apply the same SSRF checks.
            try:
                url = validate_url(decoded, max_length=settings.max_url_length)
            except UnsafeURLError:
                qr.flags.append("decoded_url_rejected")
                qr.status = "partial"

    if url is not None:
        results.append(analyze_url(url))
        results.append(analyze_page(url))

    results.append(
        score(
            results,
            safe_max=settings.verdict_safe_max,
            suspicious_max=settings.verdict_suspicious_max,
        )
    )
    return results


def run_scan(scan_id: str, image_bytes: bytes | None = None) -> None:
    """Background job entry point. Never raises: failures are recorded on the scan."""
    with get_sessionmaker()() as db:
        scan = db.get(Scan, uuid.UUID(scan_id))
        if scan is None:
            log.warning("scan %s not found", scan_id)
            return
        scan.status = "running"
        db.commit()

        try:
            url = scan.input_value if scan.input_type in ("url", "webpage") else None
            results = execute_layers(scan.input_type or "", url, image_bytes)
            for r in results:
                db.add(
                    LayerResultRow(
                        scan_id=scan.scan_id,
                        layer=r.layer_number,
                        status=r.status,
                        features=r.features,
                        flags=r.flags,
                        duration_ms=r.duration_ms,
                    )
                )
            final = results[-1]
            raw_score = final.features.get("score")
            if final.status != "failed" and isinstance(raw_score, int):
                scan.score = raw_score
                scan.verdict = str(final.features.get("verdict"))
                scan.model_version = str(final.features.get("model_version"))[:20]
                scan.status = "done"
            else:
                scan.status = "failed"
            db.commit()
        except Exception:
            log.exception("scan %s failed", scan_id)
            db.rollback()
            failed = db.get(Scan, uuid.UUID(scan_id))
            if failed is not None:
                failed.status = "failed"
                db.commit()
