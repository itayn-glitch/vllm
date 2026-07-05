# SPDX-License-Identifier: Apache-2.0
"""Fused mega CUDA graph for the greedy MTP-4 spec-decode step.

SCAFFOLD ONLY — flag-gated behind ``VLLM_WONDERFUL_MEGA_GRAPH`` (default OFF).
This captures the full greedy step (target forward + compute_logits +
rejection sampler + 4 draft proposer forwards) into a single CUDA graph so we
pay one replay instead of dozens of kernel launches + Python glue per step.

The device-tensor conversions and KV-slot preallocation (the hard parts) are
marked TODO and must be filled in / validated on GPU. See
``.cache/MEGA-GRAPH-DESIGN.md`` for the full design, host-sync inventory, and
the nsys go/no-go plan.

Precedent for the capture idiom: ``vllm/v1/spec_decode/gemma4.py``
(``_setup_centroids_cuda_graphs`` / ``_greedy_sample`` -> ``replay()``).
"""

from __future__ import annotations

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

# Batch-size buckets to capture, mirroring the centroids graph approach in
# gemma4.py. Dispatch picks the smallest bucket >= current batch, pads the rest.
_CAPTURE_BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)

# Worst-case tokens appended per request per step: 5 verified + 4 draft.
_MAX_TOKENS_PER_REQ = 9


class MegaGraphRunner:
    """Captures and replays the fused greedy MTP-4 step, one graph per
    batch-size bucket.

    Not wired into the hot path yet. Integration point is
    ``model_runner.sample_tokens`` (see ``should_use`` for the exact gate and
    ``.cache/MEGA-GRAPH-DESIGN.md`` for the call-site line numbers).
    """

    def __init__(self, device: torch.device, dtype: torch.dtype) -> None:
        self.device = device
        self.dtype = dtype
        self._graphs: dict[int, torch.cuda.CUDAGraph] = {}
        # Static in/out buffers per bucket, allocated at capture time.
        self._static_io: dict[int, dict[str, torch.Tensor]] = {}
        self._captured_sizes: list[int] = []

    @staticmethod
    def should_use(
        *,
        enabled: bool,
        is_all_greedy_no_penalty: bool,
        fp8_kv: bool,
        num_draft_tokens: int,
        batch_size: int,
    ) -> bool:
        """Exact gate. ALL must hold, else fall back to the unfused path.

        ``is_all_greedy_no_penalty`` MUST be the existing sampler fast-path
        predicate (commit 8510403) passed in verbatim — do not re-derive it.
        """
        return (
            enabled
            and is_all_greedy_no_penalty
            and fp8_kv
            and num_draft_tokens > 0
            and batch_size <= _CAPTURE_BATCH_SIZES[-1]
        )

    def _bucket_for(self, batch_size: int) -> int | None:
        for size in self._captured_sizes:
            if size >= batch_size:
                return size
        return None

    def capture(self, bucket: int, step_fn) -> None:
        """Capture the fused step for one batch-size bucket.

        Args:
            bucket: padded batch size to capture for.
            step_fn: zero-arg callable that runs target forward ->
                compute_logits -> rejection compare (device-tensor
                ``accepted_len``, no ``.item()``) -> hidden-state gather ->
                4 draft forwards, reading/writing only the static buffers in
                ``self._static_io[bucket]``.

        TODO(gpu): allocate static input buffers (input_ids, positions,
            block_table slice, per-group attn metadata) and static output
            buffers (draft_tokens, accepted_len) for ``bucket``.
        TODO(gpu): preallocate KV slot mapping for the worst case
            (``bucket * _MAX_TOKENS_PER_REQ`` slots) and drive true seq_len
            from ``accepted_len`` as a DEVICE tensor. This is the go/no-go
            crux (hard part #1 in the design doc).
        TODO(gpu): subsume the centroids get_top_tokens capture inline here so
            we don't nest graphs (nested capture is disallowed).
        """
        # Warmup before capture (matches gemma4.py: 3 eager iters, then sync).
        for _ in range(3):
            step_fn()
        torch.accelerator.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step_fn()
        self._graphs[bucket] = graph
        self._captured_sizes = sorted(self._graphs)
        logger.info("MegaGraph: captured fused step for bucket %d", bucket)

    def replay(self, batch_size: int) -> bool:
        """Copy live inputs into the bucket's static buffers, replay, and read
        outputs back from the static output buffers.

        Returns True if a captured graph handled the step, False if the caller
        must use the unfused fallback (no bucket large enough).

        TODO(gpu): copy_ live inputs into self._static_io[bucket]['...'] before
            replay; clone outputs after. Mirror gemma4.py:_greedy_sample.
        """
        bucket = self._bucket_for(batch_size)
        if bucket is None:
            return False
        self._graphs[bucket].replay()
        return True
