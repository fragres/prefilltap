"""Sweep input length and concurrency to find the cliff."""
from __future__ import annotations

import asyncio
import statistics
from dataclasses import dataclass

from .decompose import decompose, LatencyBreakdown
from .probe import Probe


@dataclass
class SweepPoint:
    input_tokens: int
    concurrency: int
    n_samples: int
    p50_total_ms: float
    p95_total_ms: float
    p50_ttft_ms: float
    p95_ttft_ms: float
    avg_decode_tps: float
    error_rate: float


async def sweep(
    probe: Probe,
    model: str,
    input_lengths: list[int],
    concurrencies: list[int],
    n_samples: int = 8,
    max_tokens: int = 128,
) -> list[SweepPoint]:
    out: list[SweepPoint] = []
    for L in input_lengths:
        prompt = "x " * L
        for C in concurrencies:
            results = await _run_batch(probe, model, prompt, max_tokens, C, n_samples)
            ok = [r for r in results if r.error is None and r.first_token_at]
            errs = len(results) - len(ok)
            totals = [r.total_ms for r in ok] or [0.0]
            ttfts = [r.ttft_ms for r in ok if r.ttft_ms is not None] or [0.0]
            tps = [r.tokens_per_sec for r in ok if r.tokens_per_sec is not None and r.tokens_per_sec > 0] or [0.0]
            out.append(SweepPoint(
                input_tokens=L, concurrency=C, n_samples=n_samples,
                p50_total_ms=_pct(totals, 50), p95_total_ms=_pct(totals, 95),
                p50_ttft_ms=_pct(ttfts, 50),   p95_ttft_ms=_pct(ttfts, 95),
                avg_decode_tps=statistics.mean(tps),
                error_rate=errs / max(1, n_samples),
            ))
    return out


async def _run_batch(probe, model, prompt, max_tokens, concurrency, n):
    sem = asyncio.Semaphore(concurrency)
    async def one():
        async with sem:
            return await probe.run(model, prompt, max_tokens=max_tokens)
    return await asyncio.gather(*(one() for _ in range(n)))


def _pct(xs, p):
    if not xs:
        return 0.0
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
