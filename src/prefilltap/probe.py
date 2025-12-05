"""Time a single LLM request and capture per-token timing."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import AsyncIterator

import httpx


@dataclass
class ProbeResult:
    request_start: float
    first_byte_at: float | None = None     # time of first server byte (TTFB)
    first_token_at: float | None = None    # time of first content token
    last_token_at: float | None = None
    request_end: float = 0.0
    n_input_tokens: int = 0
    n_output_tokens: int = 0
    inter_token_times_ms: list[float] = field(default_factory=list)
    raw_status: int = 0
    error: str | None = None

    @property
    def ttft_ms(self) -> float | None:
        if self.first_token_at is None:
            return None
        return (self.first_token_at - self.request_start) * 1000.0

    @property
    def ttfb_ms(self) -> float | None:
        if self.first_byte_at is None:
            return None
        return (self.first_byte_at - self.request_start) * 1000.0

    @property
    def total_ms(self) -> float:
        return (self.request_end - self.request_start) * 1000.0

    @property
    def decode_ms(self) -> float | None:
        if self.first_token_at is None or self.last_token_at is None:
            return None
        return (self.last_token_at - self.first_token_at) * 1000.0

    @property
    def tokens_per_sec(self) -> float | None:
        if self.n_output_tokens <= 1 or self.decode_ms is None or self.decode_ms <= 0:
            return None
        return (self.n_output_tokens - 1) / (self.decode_ms / 1000.0)


class Probe:
    """One-shot latency probe against an OpenAI-compatible /chat/completions endpoint."""

    def __init__(self, base_url: str, api_key: str | None = None,
                 timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    async def run(self, model: str, prompt: str, max_tokens: int = 128) -> ProbeResult:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
        }
        result = ProbeResult(request_start=time.perf_counter())
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                async with client.stream(
                    "POST", f"{self.base_url}/chat/completions",
                    headers=headers, json=body,
                ) as r:
                    result.raw_status = r.status_code
                    from .server_hints import parse_queue_ms
                    qms = parse_queue_ms(dict(r.headers))
                    if qms is not None:
                        result.inter_token_times_ms.insert(0, -qms)  # sentinel
                    async for chunk in r.aiter_lines():
                        if not chunk:
                            continue
                        now = time.perf_counter()
                        if result.first_byte_at is None:
                            result.first_byte_at = now
                        if chunk.startswith("data: "):
                            payload = chunk[6:]
                            if payload == "[DONE]":
                                continue
                            if result.first_token_at is None:
                                result.first_token_at = now
                            else:
                                result.inter_token_times_ms.append(
                                    (now - (result.last_token_at or now)) * 1000.0
                                )
                            result.last_token_at = now
                            result.n_output_tokens += 1
        except Exception as e:
            result.error = f"{type(e).__name__}: {e}"
        result.request_end = time.perf_counter()
        return result
