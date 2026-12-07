"""The layer JSON contract shared by every analysis layer.

Every layer entry point returns a :class:`LayerResult`. The API, the worker and the
risk engine depend only on this shape, so never change it without team agreement.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, ParamSpec, get_args

Status = Literal["ok", "partial", "failed"]
LayerName = Literal["qr_intel", "url_intel", "webpage_intel", "risk_engine"]

STATUSES: frozenset[str] = frozenset(get_args(Status))
LAYER_NAMES: tuple[str, ...] = get_args(LayerName)
# Layer number stored in layer_results.layer (CHECK 1-4).
LAYER_NUMBERS: dict[str, int] = {name: i for i, name in enumerate(LAYER_NAMES, start=1)}


@dataclass
class LayerResult:
    layer: str
    status: str
    features: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    duration_ms: int = 0

    def __post_init__(self) -> None:
        if self.layer not in LAYER_NUMBERS:
            raise ValueError(f"unknown layer {self.layer!r}; expected one of {LAYER_NAMES}")
        if self.status not in STATUSES:
            raise ValueError(f"invalid status {self.status!r}; expected one of {sorted(STATUSES)}")
        if not isinstance(self.features, dict):
            raise TypeError("features must be a dict")
        if not isinstance(self.flags, list) or not all(isinstance(f, str) for f in self.flags):
            raise TypeError("flags must be a list of strings")
        if not isinstance(self.duration_ms, int) or self.duration_ms < 0:
            raise ValueError("duration_ms must be a non-negative int")

    @property
    def layer_number(self) -> int:
        return LAYER_NUMBERS[self.layer]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


P = ParamSpec("P")


def timed(layer: str) -> Callable[[Callable[P, LayerResult]], Callable[P, LayerResult]]:
    """Decorate a layer entry point: measure duration and turn exceptions into ``failed``.

    A layer must never crash a scan. Any exception becomes
    ``LayerResult(status="failed", flags=["error:<ExceptionType>"])``.
    """
    if layer not in LAYER_NUMBERS:
        raise ValueError(f"unknown layer {layer!r}")

    def decorator(fn: Callable[P, LayerResult]) -> Callable[P, LayerResult]:
        @functools.wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> LayerResult:
            start = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
                if not isinstance(result, LayerResult):
                    raise TypeError(f"{fn.__name__} returned {type(result).__name__}")
            except Exception as exc:  # noqa: BLE001 - graceful degradation is the point
                return LayerResult(
                    layer=layer,
                    status="failed",
                    features={},
                    flags=[f"error:{type(exc).__name__}"],
                    duration_ms=_elapsed_ms(start),
                )
            result.duration_ms = _elapsed_ms(start)
            return result

        return wrapper

    return decorator


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)
