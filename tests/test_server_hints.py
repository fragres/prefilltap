from prefilltap.server_hints import parse_queue_ms


def test_parse_vllm_header():
    assert parse_queue_ms({"x-vllm-queue-time-ms": "12.4"}) == 12.4


def test_parse_sglang_header_case_insensitive():
    assert parse_queue_ms({"X-Sglang-Queue-Ms": "5"}) == 5.0


def test_no_known_header_returns_none():
    assert parse_queue_ms({"content-type": "application/json"}) is None


def test_garbage_value_skipped():
    assert parse_queue_ms({"x-tgi-queue-time": "not-a-number"}) is None
