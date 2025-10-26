from prefilltap.probe import ProbeResult
from prefilltap.decompose import decompose


def test_decompose_with_known_timings():
    r = ProbeResult(request_start=0.0)
    r.first_byte_at = 0.10        # 100 ms after start
    r.first_token_at = 0.18       # 80 ms prefill
    r.last_token_at = 0.50        # 320 ms decode
    r.request_end = 0.50

    b = decompose(r, network_rtt_ms=20.0)
    # queue = 100 - 20 = 80
    assert abs(b.queue_ms - 80.0) < 0.5
    assert abs(b.prefill_ms - 80.0) < 0.5
    assert abs(b.decode_ms - 320.0) < 0.5
    assert abs(b.total_ms - 500.0) < 0.5


def test_decompose_handles_missing_first_token():
    r = ProbeResult(request_start=0.0, request_end=0.5, raw_status=500,
                    error="HTTP 500")
    b = decompose(r)
    assert b.prefill_ms == 0
    assert b.decode_ms == 0


def test_share_sums_to_at_most_one():
    r = ProbeResult(request_start=0.0,
                    first_byte_at=0.05, first_token_at=0.10,
                    last_token_at=0.40, request_end=0.40)
    b = decompose(r, network_rtt_ms=10)
    assert sum(b.share().values()) <= 1.01
