# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os


def wonderful_spec_timing_enabled() -> bool:
    return bool(int(os.getenv("VLLM_WONDERFUL_SPEC_TIMING", "0")))


def wonderful_spec_timing_log_every() -> int:
    return int(os.getenv("VLLM_WONDERFUL_SPEC_TIMING_LOG_EVERY", "1"))


def wonderful_cuda_profile_q5_steps() -> int:
    return int(os.getenv("VLLM_WONDERFUL_CUDA_PROFILE_Q5_STEPS", "0"))


def wonderful_nvtx_target_forward_enabled() -> bool:
    return bool(int(os.getenv("VLLM_WONDERFUL_NVTX_TARGET_FORWARD", "0")))


def wonderful_nvtx_target_forward_sync_enabled() -> bool:
    return bool(int(os.getenv("VLLM_WONDERFUL_NVTX_TARGET_FORWARD_SYNC", "0")))
