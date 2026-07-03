from vllm.v1.worker.gpu.warmup import (
    _wonderful_warmup_sprint_decode,
    _wonderful_warmup_sprint_decode_batch_sizes,
)


def test_wonderful_warmup_sprint_decode_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_WONDERFUL_WARMUP_SPRINT_DECODE", raising=False)

    assert not _wonderful_warmup_sprint_decode()


def test_wonderful_warmup_sprint_decode_reads_env(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_WARMUP_SPRINT_DECODE", "1")

    assert _wonderful_warmup_sprint_decode()


def test_wonderful_warmup_sprint_decode_batch_sizes_defaults_empty(monkeypatch):
    monkeypatch.delenv(
        "VLLM_WONDERFUL_WARMUP_SPRINT_DECODE_BATCH_SIZES", raising=False
    )

    assert _wonderful_warmup_sprint_decode_batch_sizes() == []


def test_wonderful_warmup_sprint_decode_batch_sizes_parses_csv(monkeypatch):
    monkeypatch.setenv(
        "VLLM_WONDERFUL_WARMUP_SPRINT_DECODE_BATCH_SIZES", "1, 4, 8"
    )

    assert _wonderful_warmup_sprint_decode_batch_sizes() == [1, 4, 8]
