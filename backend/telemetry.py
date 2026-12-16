"""Monotonic timing, token usage aggregation, and USD cost accounting."""

import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional

from backend.config import PRICING_EFFECTIVE_DATE, get_settings

_SECRET_PATTERNS = [
    re.compile(r"(gsk_[A-Za-z0-9]{12,})"),
    re.compile(r"(AIza[0-9A-Za-z\-_]{20,})"),
    re.compile(r"(sk-[A-Za-z0-9\-_]{16,})"),
    re.compile(r"(Bearer\s+[A-Za-z0-9\-_\.=]{16,})", re.IGNORECASE),
]


def redact_secrets(text: str) -> str:
    """Redact API keys and bearer tokens before logging or persisting."""
    if not text:
        return text
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


@dataclass
class TokenUsage:
    """Token counts and cost accounting; None distinguishes unavailable from zero."""

    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    estimated: bool = False
    cost_usd: Optional[float] = None
    pricing_date: str = PRICING_EFFECTIVE_DATE

    def add_call(
        self,
        model: str,
        input_tokens: Optional[int],
        output_tokens: Optional[int],
        estimated: bool = False,
    ) -> None:
        settings = get_settings()
        pricing = settings.model_pricing_usd_per_1m()

        if input_tokens is not None:
            self.input_tokens = (self.input_tokens or 0) + input_tokens
        if output_tokens is not None:
            self.output_tokens = (self.output_tokens or 0) + output_tokens
        if estimated:
            self.estimated = True

        if model in pricing and input_tokens is not None and output_tokens is not None:
            in_rate, out_rate = pricing[model]
            call_cost = (input_tokens * in_rate / 1_000_000.0) + (
                output_tokens * out_rate / 1_000_000.0
            )
            self.cost_usd = round((self.cost_usd or 0.0) + call_cost, 8)


@dataclass
class StageTimings:
    """Wall-clock stage latencies in milliseconds using monotonic clock."""

    dense_ms: float = 0.0
    sparse_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    total_ms: float = 0.0
    extra: Dict[str, float] = field(default_factory=dict)

    @property
    def retrieval_ms(self) -> float:
        return round(self.dense_ms + self.sparse_ms + self.fusion_ms, 2)

    def to_dict(self) -> Dict[str, float]:
        return {
            "dense_ms": round(self.dense_ms, 2),
            "sparse_ms": round(self.sparse_ms, 2),
            "fusion_ms": round(self.fusion_ms, 2),
            "retrieval_ms": self.retrieval_ms,
            "rerank_ms": round(self.rerank_ms, 2),
            "generation_ms": round(self.generation_ms, 2),
            "verification_ms": round(self.verification_ms, 2),
            "total_ms": round(self.total_ms, 2),
        }


@contextmanager
def measure_stage() -> Iterator[Dict[str, float]]:
    """Context manager that records elapsed wall-clock milliseconds."""
    box = {"ms": 0.0}
    start = time.perf_counter()
    try:
        yield box
    finally:
        box["ms"] = round((time.perf_counter() - start) * 1000.0, 2)
