"""Decompose total latency into prefill / decode / network / queue."""
from __future__ import annotations

from dataclasses import dataclass

from .probe import ProbeResult


@dataclass
class LatencyBreakdown:
    network_rtt_ms: float
    queue_ms: float
    prefill_ms: float
    decode_ms: float
    total_ms: float

    def share(self) -> dict[str, float]:
        if self.total_ms <= 0:
            return {k: 0.0 for k in ("network", "queue", "prefill", "decode")}
        return {
            "network":  self.network_rtt_ms / self.total_ms,
            "queue":    self.queue_ms       / self.total_ms,
            "prefill":  self.prefill_ms     / self.total_ms,
            "decode":   self.decode_ms      / self.total_ms,
        }


def decompose(
    result: ProbeResult,
    network_rtt_ms: float = 0.0,
    queue_proxy_ms: float | None = None,
) -> LatencyBreakdown:
    """Pull a 4-way breakdown out of a streamed ProbeResult.

    Definitions (all wall-clock, server-side estimates):
      - network: RTT measured ahead of time (e.g. via a tiny health probe).
      - queue:   time from request_start until first server byte, MINUS network RTT.
                 If `queue_proxy_ms` is supplied (e.g. from a server header),
                 we trust that instead.
      - prefill: time from first server byte to the first token.
      - decode:  time from first token to last token.
    """
    total = result.total_ms

    if result.first_byte_at is None or result.first_token_at is None:
        return LatencyBreakdown(
            network_rtt_ms=network_rtt_ms, queue_ms=0,
            prefill_ms=0, decode_ms=0, total_ms=total,
        )

    server_first_byte_ms = (result.first_byte_at - result.request_start) * 1000.0
    if queue_proxy_ms is not None:
        queue_ms = max(0.0, queue_proxy_ms)
    else:
        queue_ms = max(0.0, server_first_byte_ms - network_rtt_ms)

    prefill_ms = (result.first_token_at - result.first_byte_at) * 1000.0
    decode_ms = result.decode_ms or 0.0

    return LatencyBreakdown(
        network_rtt_ms=network_rtt_ms,
        queue_ms=queue_ms,
        prefill_ms=max(0.0, prefill_ms),
        decode_ms=max(0.0, decode_ms),
        total_ms=total,
    )
