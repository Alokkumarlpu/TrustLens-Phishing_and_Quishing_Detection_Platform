"""Layer 1: QR Intelligence (owner P4). PHASE 0 STUB - returns fake data."""

from layers.contract import LayerResult, timed

STUB_DECODED_URL = "https://example.com/stub-qr-payload"


@timed("qr_intel")
def analyze_qr(image_bytes: bytes) -> LayerResult:
    """Stub: does NOT decode the image. Always 'decodes' to a fixed example.com URL."""
    return LayerResult(
        layer="qr_intel",
        status="ok",
        features={
            "stub": True,
            "fake_qr_version": 0,
            "fake_image_bytes": len(image_bytes),
            "payload_type": "url",
            "decoded_url": STUB_DECODED_URL,
        },
        flags=["stub"],
    )


__all__ = ["analyze_qr", "STUB_DECODED_URL"]
