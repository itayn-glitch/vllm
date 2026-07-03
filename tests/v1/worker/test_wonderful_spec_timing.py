from vllm.v1.worker.gpu.spec_timing import (
    wonderful_cuda_profile_q5_steps,
    wonderful_nvtx_target_forward_enabled,
    wonderful_nvtx_target_forward_sync_enabled,
    wonderful_spec_timing_enabled,
    wonderful_spec_timing_log_every,
)


def test_wonderful_spec_timing_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_WONDERFUL_SPEC_TIMING", raising=False)

    assert not wonderful_spec_timing_enabled()


def test_wonderful_spec_timing_reads_env(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_SPEC_TIMING", "1")

    assert wonderful_spec_timing_enabled()


def test_wonderful_spec_timing_log_every_default(monkeypatch):
    monkeypatch.delenv("VLLM_WONDERFUL_SPEC_TIMING_LOG_EVERY", raising=False)

    assert wonderful_spec_timing_log_every() == 1


def test_wonderful_spec_timing_log_every_reads_env(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_SPEC_TIMING_LOG_EVERY", "8")

    assert wonderful_spec_timing_log_every() == 8


def test_wonderful_cuda_profile_q5_steps_defaults_zero(monkeypatch):
    monkeypatch.delenv("VLLM_WONDERFUL_CUDA_PROFILE_Q5_STEPS", raising=False)

    assert wonderful_cuda_profile_q5_steps() == 0


def test_wonderful_cuda_profile_q5_steps_reads_env(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_CUDA_PROFILE_Q5_STEPS", "2")

    assert wonderful_cuda_profile_q5_steps() == 2


def test_wonderful_nvtx_target_forward_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_WONDERFUL_NVTX_TARGET_FORWARD", raising=False)

    assert not wonderful_nvtx_target_forward_enabled()


def test_wonderful_nvtx_target_forward_reads_env(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_NVTX_TARGET_FORWARD", "1")

    assert wonderful_nvtx_target_forward_enabled()


def test_wonderful_nvtx_target_forward_sync_defaults_off(monkeypatch):
    monkeypatch.delenv("VLLM_WONDERFUL_NVTX_TARGET_FORWARD_SYNC", raising=False)

    assert not wonderful_nvtx_target_forward_sync_enabled()


def test_wonderful_nvtx_target_forward_sync_reads_env(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_NVTX_TARGET_FORWARD_SYNC", "1")

    assert wonderful_nvtx_target_forward_sync_enabled()
