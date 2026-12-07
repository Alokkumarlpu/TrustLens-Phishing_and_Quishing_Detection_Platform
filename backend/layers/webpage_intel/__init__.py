"""Layer 3: Webpage Intelligence (owners P1 + P4). PHASE 0 STUB - returns fake data.

The real implementation must only ever load pages inside the Playwright sandbox.
"""

from layers.contract import LayerResult, timed


@timed("webpage_intel")
def analyze_page(url: str) -> LayerResult:
    """Stub: does NOT open the page. No browser, no network."""
    return LayerResult(
        layer="webpage_intel",
        status="ok",
        features={"stub": True, "fake_num_forms": -1, "fake_brand_similarity": -1.0},
        flags=["stub"],
    )


__all__ = ["analyze_page"]
