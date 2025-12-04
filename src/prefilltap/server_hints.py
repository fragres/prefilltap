"""Try to read serving-stack-specific timing headers."""
from __future__ import annotations


KNOWN_HEADERS = {
    # vLLM doesn't expose this by default but some forks do
    "x-vllm-queue-time-ms",
    "x-vllm-prefill-time-ms",
    # SGLang
    "x-sglang-queue-ms",
    # TGI
    "x-tgi-queue-time",
    # generic
    "x-server-queue-ms",
}


def parse_queue_ms(headers: dict) -> float | None:
    for k, v in headers.items():
        if k.lower() in KNOWN_HEADERS and "queue" in k.lower():
            try:
                return float(v)
            except (TypeError, ValueError):
                continue
    return None
