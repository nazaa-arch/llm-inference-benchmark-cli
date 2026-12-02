"""Latency, TTFT, TPOT, throughput, and percentile calculations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List

from .pricing import estimate_cost_usd


@dataclass
class RequestSample:
    request_id: int
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float
    total_latency_ms: float
    success: bool = True
    error: str = ""

    @property
    def tpot_ms(self) -> float:
        if self.completion_tokens <= 1:
            return 0.0
        decode_ms = max(0.0, self.total_latency_ms - self.ttft_ms)
        return decode_ms / (self.completion_tokens - 1)

    @property
    def tokens_per_sec(self) -> float:
        if self.total_latency_ms <= 0:
            return 0.0
        return self.completion_tokens / (self.total_latency_ms / 1000.0)


@dataclass
class BenchmarkSummary:
    model: str
    endpoint: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    concurrency: int
    wall_time_sec: float
    ttft_p50_ms: float
    ttft_p95_ms: float
    ttft_p99_ms: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    avg_tpot_ms: float
    aggregate_tok_per_sec: float
    total_prompt_tokens: int
    total_completion_tokens: int
    estimated_total_cost_usd: float
    estimated_cost_per_1k_requests_usd: float
    samples: List[RequestSample] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    if low == high:
        return ordered[low]
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def summarize_samples(
    model: str,
    endpoint: str,
    samples: List[RequestSample],
    concurrency: int,
    wall_time_sec: float,
) -> BenchmarkSummary:
    ok = [s for s in samples if s.success]
    ttfts = [s.ttft_ms for s in ok]
    latencies = [s.total_latency_ms for s in ok]
    tpots = [s.tpot_ms for s in ok if s.completion_tokens > 1]

    total_prompt = sum(s.prompt_tokens for s in ok)
    total_completion = sum(s.completion_tokens for s in ok)
    total_cost = estimate_cost_usd(model, total_prompt, total_completion)
    cost_per_1k = (total_cost / len(ok) * 1000.0) if ok else 0.0
    agg_tps = (total_completion / wall_time_sec) if wall_time_sec > 0 else 0.0

    return BenchmarkSummary(
        model=model,
        endpoint=endpoint,
        total_requests=len(samples),
        successful_requests=len(ok),
        failed_requests=len(samples) - len(ok),
        concurrency=concurrency,
        wall_time_sec=round(wall_time_sec, 4),
        ttft_p50_ms=round(percentile(ttfts, 50), 2),
        ttft_p95_ms=round(percentile(ttfts, 95), 2),
        ttft_p99_ms=round(percentile(ttfts, 99), 2),
        latency_p50_ms=round(percentile(latencies, 50), 2),
        latency_p95_ms=round(percentile(latencies, 95), 2),
        latency_p99_ms=round(percentile(latencies, 99), 2),
        avg_tpot_ms=round(sum(tpots) / len(tpots), 2) if tpots else 0.0,
        aggregate_tok_per_sec=round(agg_tps, 2),
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_completion,
        estimated_total_cost_usd=round(total_cost, 6),
        estimated_cost_per_1k_requests_usd=round(cost_per_1k, 4),
        samples=samples,
    )
