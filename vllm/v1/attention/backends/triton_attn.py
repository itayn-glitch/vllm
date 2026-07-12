# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""High-Performance Triton-only Attention layer."""

from dataclasses import dataclass
from typing import ClassVar

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8StaticTensorSym,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import is_quantized_kv_cache
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import (
    compute_mm_prefix_range_tensor,
    get_kv_cache_layout,
    get_num_attention_heads_from_layers,
)
from vllm.v1.attention.ops.triton_prefill_attention import context_attention_fwd
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.attention.ops.triton_gemma4_sliding_prefill_attention import (
    gemma4_sliding_prefill_attention,
)
from vllm.v1.attention.ops.triton_gemma4_grouped_decode_attention import (
    gemma4_grouped_sliding_decode_attention,
)
from vllm.v1.attention.ops.triton_gemma4_grouped_global_attention import (
    gemma4_grouped_global_decode_attention,
)
from vllm.v1.attention.ops.triton_unified_attention import (
    can_use_small_q_3d_verifier,
    unified_attention,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
    kv_cache_uses_per_token_head_scales,
)

logger = init_logger(__name__)


# constants
MIN_LAUNCH_GRID_SIZE_2D = 128  # Minimum launch grid size of 2D kernel
NUM_PAR_SOFTMAX_SEGMENTS = 16  # Number of parallel tiled softmax segments


@dataclass
class TritonAttentionMetadata:
    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_actual_tokens: int  # Number of tokens excluding padding.
    max_query_len: int
    query_start_loc: torch.Tensor
    max_seq_len: int
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor

    seq_threshold_3D: int
    num_par_softmax_segments: int
    softmax_segm_output: torch.Tensor
    softmax_segm_max: torch.Tensor
    softmax_segm_expsum: torch.Tensor

    causal: bool | torch.Tensor

    # For cascade attention.
    use_cascade: bool
    common_prefix_len: int
    cu_prefix_query_lens: torch.Tensor | None
    prefix_kv_lens: torch.Tensor | None
    suffix_kv_lens: torch.Tensor | None

    # Optional aot scheduling
    scheduler_metadata: torch.Tensor | None = None
    prefix_scheduler_metadata: torch.Tensor | None = None
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None = None
    mm_prefix_range_tensor: torch.Tensor | None = None

    # FA4 SWA-prefill gather indices, precomputed in the builder from host-side
    # seq lens (no device syncs on the forward hot path), CROPPED to the SWA
    # union each query chunk can see: per seq [max(0, seq_len - q_len - W), seq_len).
    # Only populated on prefill-shaped batches when VLLM_WONDERFUL_FA4_SWA_PREFILL
    # is on and this builder's KV group is sliding-window. Absence of these
    # fields makes the batch ineligible for FA4 (no slow fallback).
    fa4_gather_seq_ids: torch.Tensor | None = None  # [total_cropped] int64
    fa4_within_pos: torch.Tensor | None = None      # [total_cropped] int64 (absolute)
    fa4_cu_seqlens_k: torch.Tensor | None = None    # [num_seqs+1] int32 (cropped)
    fa4_seqused_k: torch.Tensor | None = None       # [num_seqs] int32 (cropped)
    fa4_max_seqlen_k: int = 0                       # max cropped K len


class TritonAttentionMetadataBuilder(AttentionMetadataBuilder[TritonAttentionMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        self.block_size = kv_cache_spec.block_size

        model_config = vllm_config.model_config
        # Compatible with models with non-uniform per-layer head counts.
        self.num_heads_q = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or model_config.get_num_attention_heads(vllm_config.parallel_config)
        self.num_heads_kv = model_config.get_num_kv_heads(vllm_config.parallel_config)
        self.headdim = model_config.get_head_size()

        # Check if CUDA Graphs are enabled for decode
        self.decode_cudagraph_enabled = (
            self.vllm_config.compilation_config.cudagraph_mode
            in (
                CUDAGraphMode.FULL_AND_PIECEWISE,
                CUDAGraphMode.FULL_DECODE_ONLY,
                CUDAGraphMode.FULL,
            )
        )

        # The launch grid for the 2D kernel is defined as (num_q_blocks, num_heads_kv).
        # A lower bound for num_q_blocks is the number of sequences.
        # To ensure the minimum launch grid size is achieved, the number of sequences
        # must be at least equal to the threshold below.
        # If this threshold is not reached (i.e., the batch size is not large enough),
        # the 3D kernel will be selected instead.
        self.seq_threshold_3D = MIN_LAUNCH_GRID_SIZE_2D // self.num_heads_kv

        # Modify the threshold if needed.
        if self.decode_cudagraph_enabled:
            capture_sizes = self.vllm_config.compilation_config.cudagraph_capture_sizes
            assert capture_sizes, "CUDA Graphs enabled but no capture sizes specified."

            # Select the CUDA Graph capture size closest to self.seq_threshold_3D
            # as threshold. This ensures that each captured graph covers the
            # correct execution path.
            self.seq_threshold_3D = min(
                capture_sizes,
                key=lambda x: abs(x - self.seq_threshold_3D),
            )

        self.num_par_softmax_segments = (
            envs.VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS
            or NUM_PAR_SOFTMAX_SEGMENTS
        )
        softmax_segm_rows = self.seq_threshold_3D
        if envs.VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D:
            env_rows = envs.VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS
            # Invariant: the small-q 3D verifier consumes (K+1) scratch rows
            # per active sequence, so size the scratch for max_num_seqs even
            # when the env var lags a config change. Otherwise CUDA graphs
            # captured for batches above env_rows // (K+1) sequences silently
            # fall back to the 2D kernel.
            spec_config = vllm_config.speculative_config
            num_spec = (
                spec_config.num_speculative_tokens
                if spec_config is not None
                else 0
            )
            required_rows = vllm_config.scheduler_config.max_num_seqs * (
                num_spec + 1
            )
            if env_rows and required_rows > env_rows:
                logger.warning(
                    "VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS=%d is below "
                    "max_num_seqs (%d) x (num_speculative_tokens + 1) (%d) = "
                    "%d; raising scratch rows to %d so the 3D verifier stays "
                    "active at full batch.",
                    env_rows,
                    vllm_config.scheduler_config.max_num_seqs,
                    num_spec + 1,
                    required_rows,
                    required_rows,
                )
            softmax_segm_rows = max(
                softmax_segm_rows,
                env_rows,
                required_rows,
            )
        headdim_padded = next_power_of_2(self.headdim)
        self.softmax_segm_output = torch.empty(
            (
                softmax_segm_rows,
                self.num_heads_q,
                self.num_par_softmax_segments,
                headdim_padded,
            ),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_max = torch.empty(
            (softmax_segm_rows, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )
        self.softmax_segm_expsum = torch.empty(
            (softmax_segm_rows, self.num_heads_q, self.num_par_softmax_segments),
            dtype=torch.float32,
            device=device,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> TritonAttentionMetadata:
        attn_metadata = self.build(0, common_attn_metadata)
        # When doing full graph capture, setting seq_lens to
        # max_model_len will cause graph capture to be extremely
        # slow, so here we set it to 1.
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> TritonAttentionMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len

        max_seq_len = common_attn_metadata.max_seq_len
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        use_cascade = common_prefix_len > 0

        if use_cascade:
            cu_prefix_query_lens = torch.tensor(
                [0, num_actual_tokens], dtype=torch.int32, device=self.device
            )
            prefix_kv_lens = torch.tensor(
                [common_prefix_len], dtype=torch.int32, device=self.device
            )
            suffix_kv_lens = common_attn_metadata.seq_lens.cpu() - common_prefix_len
            suffix_kv_lens = suffix_kv_lens.to(self.device)
        else:
            cu_prefix_query_lens = None
            prefix_kv_lens = None
            suffix_kv_lens = None
            prefix_scheduler_metadata = None

        attn_metadata = TritonAttentionMetadata(
            num_actual_tokens=num_actual_tokens,
            max_query_len=max_query_len,
            query_start_loc=query_start_loc,
            max_seq_len=max_seq_len,
            seq_lens=seq_lens,
            block_table=block_table_tensor,
            slot_mapping=slot_mapping,
            causal=common_attn_metadata.causal,
            use_cascade=use_cascade,
            common_prefix_len=common_prefix_len,
            cu_prefix_query_lens=cu_prefix_query_lens,
            prefix_kv_lens=prefix_kv_lens,
            suffix_kv_lens=suffix_kv_lens,
            prefix_scheduler_metadata=prefix_scheduler_metadata,
            seq_threshold_3D=self.seq_threshold_3D,
            num_par_softmax_segments=self.num_par_softmax_segments,
            softmax_segm_output=self.softmax_segm_output,
            softmax_segm_max=self.softmax_segm_max,
            softmax_segm_expsum=self.softmax_segm_expsum,
        )

        mm_ranges = common_attn_metadata.mm_req_doc_ranges
        if mm_ranges is not None:
            attn_metadata.mm_prefix_range = mm_ranges
            attn_metadata.mm_prefix_range_tensor = compute_mm_prefix_range_tensor(
                mm_ranges, num_reqs, seq_lens.device
            )

        # FA4 SWA-prefill: precompute the fp8-paged->bf16 gather indices here,
        # where seq lens are known on host — the naive per-forward-call
        # construction measured a flat ~0.6-0.8 ms host-sync tax (.item() +
        # repeat_interleave sizing) that erased the FA4 win at short prefill.
        # The gather is CROPPED to the SWA union each query chunk can see
        # (per seq [max(0, seq_len - q_len - window_left), seq_len)) — the
        # full-seq gather read/wrote ~6x excess bytes at a 9.7k prompt.
        # Prefill batches are never CUDA-graph captured (capture is uniform
        # decode, max_query_len = 1 + num_spec < MIN_Q), so this stays eager.
        sliding_window = getattr(self.kv_cache_spec, "sliding_window", None)
        if (
            envs.VLLM_WONDERFUL_FA4_SWA_PREFILL
            and sliding_window is not None
            and max_query_len >= envs.VLLM_WONDERFUL_FA4_SWA_PREFILL_MIN_Q
        ):
            window_left = sliding_window - 1
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu[:num_reqs].to(
                torch.long
            )
            qsl_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
            q_lens_cpu = (qsl_cpu[1:] - qsl_cpu[:-1]).to(torch.long)
            crop_start_cpu = (seq_lens_cpu - q_lens_cpu - window_left).clamp_(
                min=0
            )
            cropped_cpu = seq_lens_cpu - crop_start_cpu
            total_k = int(cropped_cpu.sum())
            if total_k > 0:
                device = seq_lens.device
                cropped = cropped_cpu.to(device, non_blocking=True)
                crop_start = crop_start_cpu.to(device, non_blocking=True)
                cu_k = torch.zeros(
                    num_reqs + 1, device=device, dtype=torch.int32
                )
                cu_k[1:] = cropped.cumsum(0).to(torch.int32)
                seq_ids = torch.repeat_interleave(
                    torch.arange(num_reqs, device=device),
                    cropped,
                    output_size=total_k,
                )
                within_pos = (
                    torch.arange(total_k, device=device)
                    - cu_k[seq_ids].to(torch.long)
                    + crop_start[seq_ids]
                )
                attn_metadata.fa4_gather_seq_ids = seq_ids
                attn_metadata.fa4_within_pos = within_pos
                attn_metadata.fa4_cu_seqlens_k = cu_k
                attn_metadata.fa4_seqused_k = cropped.to(torch.int32)
                attn_metadata.fa4_max_seqlen_k = int(cropped_cpu.max())

        return attn_metadata


class TritonAttentionBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
        "int4_per_token_head",
        "int8_per_token_head",
        "fp8_per_token_head",
    ]

    @staticmethod
    def get_supported_kernel_block_sizes() -> list[int | MultipleOf]:
        return [MultipleOf(16)]

    @classmethod
    def supports_block_size(cls, block_size: int | None) -> bool:
        if block_size is None:
            return True
        return block_size % 16 == 0

    forward_includes_kv_cache_update: bool = False

    @classmethod
    def supports_non_causal(cls) -> bool:
        return True

    @staticmethod
    def get_name() -> str:
        return "TRITON_ATTN"

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type["TritonAttentionImpl"]:
        return TritonAttentionImpl

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "auto",
    ) -> tuple[int, ...]:
        if block_size % 16 != 0:
            raise ValueError("Block size must be a multiple of 16.")
        if kv_cache_uses_per_token_head_scales(cache_dtype_str):
            # Pad the head dim by sizeof(float32)/sizeof(cache_dtype) so the
            # per-(token, head) scale fits inline after the quantized data;
            # the backend extracts data[:head_size] and scale[head_size:] via
            # typed views (see _ensure_scale_caches).  INT4 packs two values
            # per byte, so the data occupies only head_size // 2 bytes.
            from vllm.utils.torch_utils import (
                STR_DTYPE_TO_TORCH_DTYPE,
                get_dtype_size,
            )

            cache_dtype = STR_DTYPE_TO_TORCH_DTYPE[cache_dtype_str]
            scale_pad = get_dtype_size(torch.float32) // get_dtype_size(cache_dtype)
            if get_kv_quant_mode(cache_dtype_str) == KVQuantMode.INT4_PER_TOKEN_HEAD:
                data_head_size = head_size // 2
            else:
                data_head_size = head_size
            return (num_blocks, 2, block_size, num_kv_heads, data_head_size + scale_pad)
        return (num_blocks, 2, block_size, num_kv_heads, head_size)

    @staticmethod
    def get_kv_cache_stride_order(
        include_num_layers_dimension: bool = False,
    ) -> tuple[int, ...]:
        # `stride_order` indicates the permutation that gets
        # us from `get_kv_cache_shape` to the actual memory layout we want.
        cache_layout = get_kv_cache_layout()
        if cache_layout == "NHD" and include_num_layers_dimension:
            # (num_blocks, num_layers, 2, block_size, num_kv_heads, head_size)
            return (1, 0, 2, 3, 4, 5)
        elif cache_layout == "NHD":
            stride_order = (0, 1, 2, 3, 4)
        elif cache_layout == "HND" and include_num_layers_dimension:
            # (num_blocks, num_kv_heads, num_layers, 2, block_size, head_size)
            return (1, 4, 0, 2, 3, 5)
        elif cache_layout == "HND":
            stride_order = (0, 1, 3, 2, 4)
        else:
            raise ValueError(f"Unknown cache layout: {cache_layout}")
        return stride_order

    @staticmethod
    def use_cascade_attention(*args, **kwargs) -> bool:
        return False

    @staticmethod
    def get_builder_cls() -> type["TritonAttentionMetadataBuilder"]:
        return TritonAttentionMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size >= 32

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        """TritonAttention supports all attention types."""
        return attn_type in (
            AttentionType.DECODER,
            AttentionType.ENCODER,
            AttentionType.ENCODER_ONLY,
            AttentionType.ENCODER_DECODER,
        )

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return True


class TritonAttentionImpl(AttentionImpl):
    # Per-token-head quant: scale views carved from inline head padding.
    _k_scale_cache: torch.Tensor | None = None
    _v_scale_cache: torch.Tensor | None = None

    def _ensure_scale_caches(self, kv_cache: torch.Tensor) -> None:
        """Extract per-head scale views from the padded head dimension.

        The KV cache shape is ``(num_blocks, 2, block_size, nkv, hs+pad)``
        where ``pad = sizeof(float32) / sizeof(cache_dtype)``.  The last
        ``pad`` elements of each head hold one float32 scale.  We create
        strided float32 views over those bytes.

        Scale shape: ``(num_blocks, block_size, num_kv_heads)``
        """
        if self._k_scale_cache is not None:
            return
        from vllm.utils.torch_utils import get_dtype_size

        num_blocks, _, block_size, nkv, padded_hs = kv_cache.shape
        dtype_sz = kv_cache.element_size()
        scale_pad = get_dtype_size(torch.float32) // dtype_sz  # e.g. 4
        hs = padded_hs - scale_pad

        raw = kv_cache.untyped_storage()
        base_f32 = torch.tensor([], dtype=torch.float32, device=kv_cache.device).set_(
            raw
        )

        # In the raw bytes, each (block, kv_half, slot, head) occupies
        # padded_hs * dtype_sz bytes.  The scale float32 sits at byte
        # offset hs * dtype_sz within that region.
        kv_half_bytes = block_size * nkv * padded_hs * dtype_sz
        full_block_f32 = 2 * kv_half_bytes // 4  # stride between blocks
        slot_f32 = nkv * padded_hs * dtype_sz // 4  # stride between slots
        head_f32 = padded_hs * dtype_sz // 4  # stride between heads
        scale_off_f32 = hs * dtype_sz // 4  # offset to scale within head

        # K scales: kv_half=0
        self._k_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(full_block_f32, slot_f32, head_f32),
            storage_offset=scale_off_f32,
        )
        self._k_scale_cache.fill_(1.0)

        # V scales: kv_half=1, offset by kv_half_bytes
        v_base_f32 = kv_half_bytes // 4
        self._v_scale_cache = torch.as_strided(
            base_f32,
            size=(num_blocks, block_size, nkv),
            stride=(full_block_f32, slot_f32, head_f32),
            storage_offset=v_base_f32 + scale_off_f32,
        )
        self._v_scale_cache.fill_(1.0)

    def fused_output_quant_supported(self, quant_key: QuantKey):
        return quant_key == kFp8StaticTensorSym

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: int | None = None,
        sinks: torch.Tensor | None = None,
        use_alibi_sqrt: bool = False,
        chunk_lookback: int = -1,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        if alibi_slopes is not None:
            alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
        self.alibi_slopes = alibi_slopes
        if sliding_window is None:
            self.sliding_window = (-1, -1)
        elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
            self.sliding_window = (sliding_window - 1, sliding_window - 1)
        else:
            self.sliding_window = (sliding_window - 1, 0)
        self.kv_cache_dtype = kv_cache_dtype
        if current_platform.is_cuda():
            cap = current_platform.get_device_capability()
            cap_str = cap.as_version_str() if cap is not None else "unknown"
            dev = current_platform.get_device_name()
            if self.kv_cache_dtype.startswith("fp8") and not (
                current_platform.has_device_capability(89)
            ):
                suggested = (
                    "float16" if (cap is None or cap.to_int() < 80) else "bfloat16"
                )
                raise ValueError(
                    f"FP8 KV cache is not supported by the Triton attention backend "
                    f"on {dev} (compute capability {cap_str}); native FP8 (fp8e4nv) "
                    f"requires SM89+. Re-run with --kv-cache-dtype {suggested}."
                )
            if self.kv_cache_dtype == "bfloat16" and not (
                current_platform.has_device_capability(80)
            ):
                raise ValueError(
                    f"bfloat16 KV cache is not supported on {dev} (compute capability "
                    f"{cap_str}); bfloat16 requires SM80+. Re-run with "
                    f"--kv-cache-dtype float16."
                )
        if logits_soft_cap is None:
            # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
            logits_soft_cap = 0
        self.logits_soft_cap = logits_soft_cap
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

        self.num_queries_per_kv = self.num_heads // self.num_kv_heads

        self.attn_type = attn_type
        self.fp8_dtype = current_platform.fp8_dtype()

        self.sinks = sinks
        if sinks is not None:
            assert sinks.shape[0] == num_heads, (
                "Sinks must have the same number of heads as the number of "
                f"heads in the layer. Sinks shape: {sinks.shape}, "
                f"num_heads: {num_heads}."
            )
        self.use_alibi_sqrt = use_alibi_sqrt
        self.chunk_lookback = chunk_lookback
        self.supports_quant_query_input = current_platform.is_cuda()

        self._kv_quant_mode = get_kv_quant_mode(kv_cache_dtype)
        self._is_per_token_head_quant = self._kv_quant_mode.is_per_token_head

        # Enable tensor descriptors for Q/K/V load/store on platforms that
        # benefit from HW 2D block reads (Intel Xe2/Xe3).  The dead branch
        # is eliminated at Triton compile time, so other platforms see
        # zero cost when TD is off.
        #
        # ``VLLM_TRITON_ATTN_USE_TD`` is tri-state:
        #   - unset (None): auto-select (TD on for XPU, off elsewhere),
        #   - ``1``: force TD on regardless of platform,
        #   - ``0``: force TD off regardless of platform (useful for A/B).
        td_override = envs.VLLM_TRITON_ATTN_USE_TD
        if td_override is None:
            self.use_td = current_platform.is_xpu()
        else:
            self.use_td = td_override
        self.use_gemma4_sliding_prefill_specialization = (
            envs.VLLM_USE_GEMMA4_SLIDING_PREFILL_SPECIALIZATION
        )
        self.use_gemma4_grouped_decode_specialization = (
            envs.VLLM_USE_GEMMA4_GROUPED_DECODE_SPECIALIZATION
        )
        self.use_gemma4_grouped_global_decode_specialization = (
            envs.VLLM_USE_GEMMA4_GROUPED_GLOBAL_DECODE_SPECIALIZATION
        )
        self._sliding_prefill_attempts = 0
        self._sliding_prefill_hits = 0
        self._sliding_prefill_misses: dict[str, int] = {}
        self._sliding_prefill_first_hit_logged = False
        self._sliding_prefill_log_interval = max(
            0, envs.VLLM_GEMMA4_SLIDING_PREFILL_LOG_INTERVAL
        )
        self._grouped_decode_attempts = 0
        self._grouped_decode_hits = 0
        self._grouped_decode_first_hit_logged = False
        self._grouped_global_decode_attempts = 0
        self._grouped_global_decode_hits = 0
        self._grouped_global_decode_first_hit_logged = False
        self._grouped_global_decode_first_miss_logged = False
        self._grouped_global_decode_min_kv_len = max(
            0, envs.VLLM_GEMMA4_GROUPED_GLOBAL_DECODE_MIN_KV_LEN
        )
        self._grouped_decode_log_interval = max(
            0, envs.VLLM_GEMMA4_GROUPED_DECODE_LOG_INTERVAL
        )
        self._grouped_decode_min_batch = max(
            0, envs.VLLM_GEMMA4_GROUPED_DECODE_MIN_BATCH
        )
        self._decode_route_attempts = 0
        self._decode_route_3d = 0
        self._decode_route_2d = 0
        self._decode_route_non_decode = 0
        self._decode_route_log_interval = max(
            0, envs.VLLM_GEMMA4_DECODE_ROUTE_LOG_INTERVAL
        )
        self._decode_num_stages = envs.VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_STAGES
        self._decode_num_warps = envs.VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_WARPS

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass with Paged Attention impl. in Triton.

        Args:
            query: shape = [num_tokens, num_heads, head_size]
            key: shape = [num_tokens, num_kv_heads, head_size]
            value: shape = [num_tokens, num_kv_heads, head_size]
            kv_cache: shape =
                [num_blocks, 2, block_size, num_kv_heads, head_size]
            attn_metadata: Metadata for attention.
        Returns:
            shape = [num_tokens, num_heads * head_size]
        """
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not yet supported"
                " for TritonAttentionImpl"
            )

        if attn_metadata is None:
            # Profiling run.
            return output.fill_(0)

        assert attn_metadata.use_cascade is False

        # IMPORTANT!
        # NOTE(woosuk): With piece-wise CUDA graphs, this method is executed in
        # eager-mode PyTorch. Thus, we need to be careful about any CPU overhead
        # in this method. For example, `view` and `slice` (or `[:n]`) operations
        # are surprisingly slow even in the case they do not invoke any GPU ops.
        # Minimize the PyTorch ops in this method as much as possible.
        # Whenever making a change in this method, please benchmark the
        # performance to make sure it does not introduce any overhead.

        num_actual_tokens = attn_metadata.num_actual_tokens

        # Handle encoder attention differently - no KV cache needed
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return self._forward_encoder_attention(
                query[:num_actual_tokens],
                key[:num_actual_tokens],
                value[:num_actual_tokens],
                output[:num_actual_tokens],
                attn_metadata,
                layer,
            )

        # Per-token-head quantized KV cache: handled by the core unified
        # kernel, which dequantizes per-(token, head) inline via constexpr
        # branches (INT8 / FP8) and dispatches to the packed INT4 kernel.
        if self._is_per_token_head_quant:
            key_cache, value_cache = self._pth_key_value_caches(kv_cache)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            q_descale = k_descale = v_descale = None
        # FP8 per-tensor / auto path (original flow).
        else:
            key_cache, value_cache = kv_cache.unbind(1)
            if (
                is_quantized_kv_cache(self.kv_cache_dtype)
                and key_cache.dtype != self.fp8_dtype
            ):
                key_cache = key_cache.view(self.fp8_dtype)
                value_cache = value_cache.view(self.fp8_dtype)
            descale_shape = (
                attn_metadata.query_start_loc.shape[0] - 1,
                key_cache.shape[2],
            )
            q_descale = (
                layer._q_scale
                if (
                    self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
                    and query.dtype == self.fp8_dtype
                )
                else None
            )
            k_descale = layer._k_scale.expand(descale_shape)
            v_descale = layer._v_scale.expand(descale_shape)
            k_scale_cache = None
            v_scale_cache = None

        cu_seqlens_q = attn_metadata.query_start_loc
        seqused_k = attn_metadata.seq_lens
        max_seqlen_q = attn_metadata.max_query_len
        max_seqlen_k = attn_metadata.max_seq_len
        block_table = attn_metadata.block_table

        seq_threshold_3D = attn_metadata.seq_threshold_3D
        num_par_softmax_segments = attn_metadata.num_par_softmax_segments
        softmax_segm_output = attn_metadata.softmax_segm_output
        softmax_segm_max = attn_metadata.softmax_segm_max
        softmax_segm_expsum = attn_metadata.softmax_segm_expsum

        mm_prefix_range_tensor = attn_metadata.mm_prefix_range_tensor

        if (
            self.use_gemma4_grouped_global_decode_specialization
            and self.attn_type == AttentionType.DECODER
            and max_seqlen_q == 1
            and max_seqlen_k >= self._grouped_global_decode_min_kv_len
            and self.sliding_window == (-1, -1)
            and attn_metadata.causal is True
            and not self._is_per_token_head_quant
        ):
            q_view = query[:num_actual_tokens]
            out_view = output[:num_actual_tokens]
            q_descale_arg = layer._q_scale_float if q_descale is not None else None
            k_descale_arg = layer._k_scale_float if k_descale is not None else None
            v_descale_arg = layer._v_scale_float if v_descale is not None else None
            grouped_global_hit = gemma4_grouped_global_decode_attention(
                q=q_view,
                k=key_cache,
                v=value_cache,
                out=out_view,
                cu_seqlens_q=cu_seqlens_q,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                block_table=block_table,
                q_descale=q_descale_arg,
                k_descale=k_descale_arg,
                v_descale=v_descale_arg,
                kv_quant_mode=self._kv_quant_mode,
                softmax_scale=self.scale,
                window_size=self.sliding_window,
                softcap=self.logits_soft_cap,
                output_scale=output_scale,
                qq_bias=None,
                sinks=self.sinks,
                mm_prefix_range=mm_prefix_range_tensor,
                chunk_lookback=self.chunk_lookback,
                num_par_softmax_segments=num_par_softmax_segments,
                softmax_segm_output=softmax_segm_output,
                softmax_segm_max=softmax_segm_max,
                softmax_segm_expsum=softmax_segm_expsum,
            )
            self._record_grouped_global_decode_result(
                grouped_global_hit,
                max_seqlen_q,
                max_seqlen_k,
                num_q_heads=q_view.shape[1],
                num_kv_heads=key_cache.shape[2],
                head_dim=q_view.shape[2],
                is_kv_shared=self.kv_sharing_target_layer_name is not None,
            )
            if grouped_global_hit:
                return output

        if (
            self.use_gemma4_grouped_decode_specialization
            and self.attn_type == AttentionType.DECODER
            and max_seqlen_q == 1
            and seqused_k.shape[0] >= self._grouped_decode_min_batch
            and attn_metadata.causal is True
            and not self._is_per_token_head_quant
        ):
            q_view = query[:num_actual_tokens]
            out_view = output[:num_actual_tokens]
            q_descale_arg = layer._q_scale_float if q_descale is not None else None
            k_descale_arg = layer._k_scale_float if k_descale is not None else None
            v_descale_arg = layer._v_scale_float if v_descale is not None else None
            grouped_hit = gemma4_grouped_sliding_decode_attention(
                q=q_view,
                k=key_cache,
                v=value_cache,
                out=out_view,
                seqused_k=seqused_k,
                block_table=block_table,
                q_descale=q_descale_arg,
                k_descale=k_descale_arg,
                v_descale=v_descale_arg,
                kv_quant_mode=self._kv_quant_mode,
                softmax_scale=self.scale,
                window_size=self.sliding_window,
                softcap=self.logits_soft_cap,
                output_scale=output_scale,
                qq_bias=None,
                sinks=self.sinks,
                mm_prefix_range=mm_prefix_range_tensor,
                chunk_lookback=self.chunk_lookback,
                use_td=self.use_td,
            )
            self._record_grouped_decode_result(
                grouped_hit, max_seqlen_q, max_seqlen_k
            )
            if grouped_hit:
                return output

        # FA4 (CuTeDSL SM90) Arm-B route for SWA-layer cold prefill (large q),
        # gated (default off). Small-q decode/verify falls through to the
        # promoted Triton two-regime kernel below. Keeps the production
        # arithmetic contract (fp8 QK with folded scales; only V dequants to
        # bf16) — see fa4_swa_prefill.py and .cache/fa4-correctness-audit.md.
        # Runs eager — prefill is not CUDA-graph captured.
        if (
            envs.VLLM_WONDERFUL_FA4_SWA_PREFILL
            and self.attn_type == AttentionType.DECODER
            and self.sliding_window != (-1, -1)
            and key_cache.shape[-1] == 256
            and max_seqlen_q >= envs.VLLM_WONDERFUL_FA4_SWA_PREFILL_MIN_Q
            and attn_metadata.causal is True
            and key_cache.dtype == self.fp8_dtype
            and self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
            and not self._is_per_token_head_quant
            # Builder-precomputed cropped gather indices are REQUIRED — their
            # absence (foreign metadata builder / non-SWA KV group) makes the
            # batch ineligible; never take a slow per-call construction path.
            and attn_metadata.fa4_cu_seqlens_k is not None
            # Fused fp8 OUTPUT quantization (output_scale) is part of the
            # production Triton contract; FA4 does not implement it — fail
            # closed rather than emit mis-scaled o_proj inputs.
            and output_scale is None
            # Arm-B route: fp8 Q is passed through to the fp8 QK WGMMA to keep
            # the production arithmetic contract (audit: bf16-dequant QK
            # drifted). A bf16 query has no scale — fail closed to Triton.
            and query.dtype == self.fp8_dtype
        ):
            from vllm.v1.attention.ops.fa4_swa_prefill import (
                fa4_swa_prefill_attention,
            )
            self._fa4_swa_fire_count = (
                getattr(self, "_fa4_swa_fire_count", 0) + 1
            )
            if self._fa4_swa_fire_count % 100 == 1:
                logger.info(
                    "FA4_SWA_PREFILL fired count=%d max_seqlen_q=%d "
                    "max_seqlen_k=%d",
                    self._fa4_swa_fire_count, max_seqlen_q, max_seqlen_k,
                )
            _q = query[:num_actual_tokens]
            fa4_swa_prefill_attention(
                query=_q,
                key_cache=key_cache,
                value_cache=value_cache,
                out=output[:num_actual_tokens],
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=attn_metadata.fa4_max_seqlen_k,
                block_table=block_table,
                q_scale=layer._q_scale_float,
                k_scale=layer._k_scale_float,
                v_scale=layer._v_scale_float,
                softmax_scale=self.scale,
                window_left=self.sliding_window[0],
                softcap=self.logits_soft_cap or 0.0,
                sinks=self.sinks,
                gather_seq_ids=attn_metadata.fa4_gather_seq_ids,
                within_pos=attn_metadata.fa4_within_pos,
                cu_seqlens_k=attn_metadata.fa4_cu_seqlens_k,
                seqused_k=attn_metadata.fa4_seqused_k,
            )
            return output

        if self.use_gemma4_sliding_prefill_specialization:
            q_view = query[:num_actual_tokens]
            out_view = output[:num_actual_tokens]
            q_descale_arg = layer._q_scale_float if q_descale is not None else None
            k_descale_arg = layer._k_scale_float if k_descale is not None else None
            v_descale_arg = layer._v_scale_float if v_descale is not None else None
            miss_reason = gemma4_sliding_prefill_attention(
                q=q_view,
                k=key_cache,
                v=value_cache,
                out=out_view,
                cu_seqlens_q=cu_seqlens_q,
                max_seqlen_q=max_seqlen_q,
                seqused_k=seqused_k,
                max_seqlen_k=max_seqlen_k,
                block_table=block_table,
                q_descale=q_descale_arg,
                k_descale=k_descale_arg,
                v_descale=v_descale_arg,
                kv_quant_mode=self._kv_quant_mode,
                softmax_scale=self.scale,
                causal=attn_metadata.causal,
                window_size=self.sliding_window,
                softcap=self.logits_soft_cap,
                output_scale=output_scale,
                alibi_slopes=self.alibi_slopes,
                use_alibi_sqrt=self.use_alibi_sqrt,
                qq_bias=None,
                sinks=self.sinks,
                mm_prefix_range=mm_prefix_range_tensor,
                chunk_lookback=self.chunk_lookback,
                use_td=self.use_td,
            )
            self._record_sliding_prefill_result(
                miss_reason, max_seqlen_q, max_seqlen_k
            )
            if miss_reason is None:
                return output

        # Flash-fp8 for GLOBAL head-512 prefill+verify (q>1), gated (default off).
        # q=1 decode and all sliding/local layers stay on the promoted Triton kernels
        # (flash loses there). fp8 query is dequantized to bf16 (the fp8-dequant paged
        # kernel is the only fp8-capable path); quality-equivalent to the promoted fp8-q
        # path (identical error vs full precision). CUDA-graph safe.
        if (
            envs.VLLM_WONDERFUL_FLASH_GLOBAL
            and self.attn_type == AttentionType.DECODER
            and key_cache.shape[-1] == 512
            and self.sliding_window == (-1, -1)
            and max_seqlen_q >= envs.VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q
            and key_cache.dtype == self.fp8_dtype
            and attn_metadata.causal is True
            and self._kv_quant_mode == KVQuantMode.FP8_PER_TENSOR
            and not self._is_per_token_head_quant
        ):
            from flash_attn_interface import _flash_attn_forward as _flash_global_fwd
            self._flash_global_fire_count = (
                getattr(self, "_flash_global_fire_count", 0) + 1
            )
            if self._flash_global_fire_count % 100 == 1:
                logger.info(
                    "FLASH_GLOBAL fired count=%d max_seqlen_q=%d max_seqlen_k=%d",
                    self._flash_global_fire_count, max_seqlen_q, max_seqlen_k,
                )
            _q = query[:num_actual_tokens]
            if _q.dtype == self.fp8_dtype:
                _q = _q.to(torch.bfloat16) * layer._q_scale_float
            _flash_global_fwd(
                _q, key_cache, value_cache,
                None, None, None, output[:num_actual_tokens],
                cu_seqlens_q, None, None, None, seqused_k,
                max_seqlen_q, max_seqlen_k, block_table, None, None,
                None, None, None,
                None, k_descale, v_descale,
                self.scale, True, (-1, -1), self.logits_soft_cap,
                True, None, (1 if max_seqlen_q >= 64 else 16), None, 0,
            )
            return output

        if self._decode_route_log_interval:
            self._record_unified_attention_route(
                max_seqlen_q=max_seqlen_q,
                num_query_tokens=num_actual_tokens,
                num_seqs=seqused_k.shape[0],
                seq_threshold_3D=seq_threshold_3D,
                num_par_softmax_segments=num_par_softmax_segments,
                softmax_segm_output=softmax_segm_output,
                softmax_segm_max=softmax_segm_max,
                softmax_segm_expsum=softmax_segm_expsum,
            )

        unified_attention(
            q=query[:num_actual_tokens],
            k=key_cache,
            v=value_cache,
            out=output[:num_actual_tokens],
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            seqused_k=seqused_k,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            window_size=self.sliding_window,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=seq_threshold_3D,
            num_par_softmax_segments=num_par_softmax_segments,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
            sinks=self.sinks,
            output_scale=output_scale,
            mm_prefix_range=mm_prefix_range_tensor,
            kv_quant_mode=self._kv_quant_mode,
            k_scale_cache=k_scale_cache,
            v_scale_cache=v_scale_cache,
            chunk_lookback=self.chunk_lookback,
            use_td=self.use_td,
            decode_num_stages=self._decode_num_stages,
            decode_num_warps=self._decode_num_warps,
        )

        return output

    def _record_unified_attention_route(
        self,
        max_seqlen_q: int,
        num_query_tokens: int,
        num_seqs: int,
        seq_threshold_3D: int | None,
        num_par_softmax_segments: int | None,
        softmax_segm_output: torch.Tensor | None,
        softmax_segm_max: torch.Tensor | None,
        softmax_segm_expsum: torch.Tensor | None,
    ) -> None:
        self._decode_route_attempts += 1
        softmax_segm_rows = (
            None if softmax_segm_output is None else softmax_segm_output.shape[0]
        )
        small_q_3d = can_use_small_q_3d_verifier(
            enabled=envs.VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D,
            max_seqlen_q=max_seqlen_q,
            num_query_tokens=num_query_tokens,
            softmax_segm_rows=softmax_segm_rows,
        )
        if max_seqlen_q != 1 and not small_q_3d:
            self._decode_route_non_decode += 1
        else:
            use_3d = not (
                seq_threshold_3D is None
                or num_par_softmax_segments is None
                or softmax_segm_output is None
                or softmax_segm_max is None
                or softmax_segm_expsum is None
                or (max_seqlen_q > 1 and not small_q_3d)
                or (num_seqs > seq_threshold_3D and not small_q_3d)
                or envs.VLLM_BATCH_INVARIANT
            )
            if use_3d:
                self._decode_route_3d += 1
            else:
                self._decode_route_2d += 1

        interval = self._decode_route_log_interval
        if self._decode_route_attempts % interval != 0:
            return

        logger.info(
            "Gemma4 unified attention route stats: attempts=%d decode_3d=%d "
            "decode_2d=%d non_decode=%d seq_threshold_3D=%s segments=%s "
            "decode_num_stages=%s decode_num_warps=%s",
            self._decode_route_attempts,
            self._decode_route_3d,
            self._decode_route_2d,
            self._decode_route_non_decode,
            seq_threshold_3D,
            num_par_softmax_segments,
            self._decode_num_stages,
            self._decode_num_warps,
        )

    def _record_grouped_decode_result(
        self,
        hit: bool,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> None:
        self._grouped_decode_attempts += 1
        if hit:
            self._grouped_decode_hits += 1
            if not self._grouped_decode_first_hit_logged:
                self._grouped_decode_first_hit_logged = True
                logger.info(
                    "Gemma4 grouped decode specialization first hit: "
                    "q_len=%d kv_len=%d",
                    max_seqlen_q,
                    max_seqlen_k,
                )

        interval = self._grouped_decode_log_interval
        if interval == 0 or self._grouped_decode_attempts % interval != 0:
            return

        logger.info(
            "Gemma4 grouped decode specialization stats: attempts=%d hits=%d "
            "misses=%d",
            self._grouped_decode_attempts,
            self._grouped_decode_hits,
            self._grouped_decode_attempts - self._grouped_decode_hits,
        )

    def _record_grouped_global_decode_result(
        self,
        hit: bool,
        max_seqlen_q: int,
        max_seqlen_k: int,
        num_q_heads: int = -1,
        num_kv_heads: int = -1,
        head_dim: int = -1,
        is_kv_shared: bool = False,
    ) -> None:
        # ``is_kv_shared`` is True for the Gemma4 MTP drafter's attention
        # layers (their KV comes from the target via kv_sharing_target_layer_name)
        # and False for the target's own layers -- this lets the drafter's
        # split-KV hit/miss be distinguished in the logs (item #2 "measure
        # first"). Shape is logged so a miss reveals whether the drafter's
        # (q_heads, kv_heads, head_dim) tuple is what the guard rejected.
        self._grouped_global_decode_attempts += 1
        role = "draft" if is_kv_shared else "target"
        if hit:
            self._grouped_global_decode_hits += 1
            if not self._grouped_global_decode_first_hit_logged:
                self._grouped_global_decode_first_hit_logged = True
                logger.info(
                    "Gemma4 grouped global decode specialization first hit "
                    "[%s]: q_len=%d kv_len=%d q_heads=%d kv_heads=%d head_dim=%d",
                    role,
                    max_seqlen_q,
                    max_seqlen_k,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                )
        elif not self._grouped_global_decode_first_miss_logged:
            self._grouped_global_decode_first_miss_logged = True
            logger.info(
                "Gemma4 grouped global decode specialization first miss "
                "[%s]: q_len=%d kv_len=%d q_heads=%d kv_heads=%d head_dim=%d "
                "(guard rejected; set VLLM_WONDERFUL_DRAFT_GROUPED=1 to widen "
                "the head-count allowlist for the drafter)",
                role,
                max_seqlen_q,
                max_seqlen_k,
                num_q_heads,
                num_kv_heads,
                head_dim,
            )

        interval = self._grouped_decode_log_interval
        if interval == 0 or self._grouped_global_decode_attempts % interval != 0:
            return

        logger.info(
            "Gemma4 grouped global decode specialization stats: attempts=%d "
            "hits=%d misses=%d",
            self._grouped_global_decode_attempts,
            self._grouped_global_decode_hits,
            self._grouped_global_decode_attempts - self._grouped_global_decode_hits,
        )

    def _record_sliding_prefill_result(
        self,
        miss_reason: str | None,
        max_seqlen_q: int,
        max_seqlen_k: int,
    ) -> None:
        self._sliding_prefill_attempts += 1
        if miss_reason is None:
            self._sliding_prefill_hits += 1
            if not self._sliding_prefill_first_hit_logged:
                self._sliding_prefill_first_hit_logged = True
                logger.info(
                    "Gemma4 sliding-prefill specialization first hit: "
                    "q_len=%d seq_len=%d",
                    max_seqlen_q,
                    max_seqlen_k,
                )
        else:
            self._sliding_prefill_misses[miss_reason] = (
                self._sliding_prefill_misses.get(miss_reason, 0) + 1
            )

        interval = self._sliding_prefill_log_interval
        if interval == 0 or self._sliding_prefill_attempts % interval != 0:
            return

        misses = self._sliding_prefill_attempts - self._sliding_prefill_hits
        top_misses = ", ".join(
            f"{reason}={count}"
            for reason, count in sorted(
                self._sliding_prefill_misses.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:8]
        )
        logger.info(
            "Gemma4 sliding-prefill specialization stats: attempts=%d hits=%d "
            "misses=%d miss_reasons=%s",
            self._sliding_prefill_attempts,
            self._sliding_prefill_hits,
            misses,
            top_misses or "none",
        )

    def _pth_key_value_caches(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token-head K/V cache views (ensures scale caches; FP8 retyped)."""
        self._ensure_scale_caches(kv_cache)
        key_cache, value_cache = kv_cache.unbind(1)
        if self._kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        return key_cache, value_cache

    def _forward_encoder_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: TritonAttentionMetadata,
        layer: torch.nn.Module,
    ) -> torch.Tensor:
        """Forward pass for encoder attention without KV cache.

        Args:
            query: shape = [num_encoder_tokens, num_heads, head_size]
            key: shape = [num_encoder_tokens, num_kv_heads, head_size]
            value: shape = [num_encoder_tokens, num_kv_heads, head_size]
            output: shape = [num_encoder_tokens, num_heads, head_size]
            attn_metadata: Encoder attention metadata
            layer: The attention layer
        """
        # Quantized KV cache is not supported for encoder attention.
        if is_quantized_kv_cache(self.kv_cache_dtype):
            raise NotImplementedError(
                "quantized KV cache is not supported for encoder attention"
            )

        # Use encoder-specific metadata for sequence information
        query_start_loc = attn_metadata.query_start_loc
        seq_lens = attn_metadata.seq_lens
        max_query_len = attn_metadata.max_query_len

        # Call flash attention directly on Q, K, V tensors
        context_attention_fwd(
            q=query,
            k=key,
            v=value,
            o=output,
            b_start_loc=query_start_loc,
            b_seq_len=seq_lens,
            max_input_len=max_query_len,
            is_causal=False,  # Encoder attention is bidirectional
            softmax_scale=self.scale,
            sliding_window_q=self.sliding_window[0],
            sliding_window_k=self.sliding_window[1],
        )
        return output

    def do_kv_cache_update(
        self,
        layer: AttentionLayer,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ):
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            # For encoder attention,
            # we use direct Q, K, V tensors without caching
            return
        # Reshape the input keys and values and store them in the cache.
        if self._is_per_token_head_quant:
            self._ensure_scale_caches(kv_cache)
            key_cache, value_cache = kv_cache.unbind(1)
            k_scale_cache = self._k_scale_cache
            v_scale_cache = self._v_scale_cache
            if self._kv_quant_mode == KVQuantMode.FP8_PER_TOKEN_HEAD:
                key_cache = key_cache.view(self.fp8_dtype)
                value_cache = value_cache.view(self.fp8_dtype)
            triton_reshape_and_cache_flash_per_token_head_quant(
                key,
                value,
                key_cache,
                value_cache,
                k_scale_cache,
                v_scale_cache,
                slot_mapping,
                kv_quant_mode=self._kv_quant_mode,
            )
            return
        # For decoder and cross-attention, use KV cache as before.
        key_cache, value_cache = kv_cache.unbind(1)
        if is_quantized_kv_cache(self.kv_cache_dtype):
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        triton_reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def fused_rope_kvcache_supported(self):
        if self._is_per_token_head_quant:
            return False
        return rocm_aiter_ops.is_enabled()

    def do_rope_and_kv_cache_update(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
    ):
        key_cache, value_cache = kv_cache.unbind(1)
        flash_layout = True

        is_fp8_kv_cache = is_quantized_kv_cache(self.kv_cache_dtype)
        if is_fp8_kv_cache:
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)

        rocm_aiter_ops.triton_rope_and_cache(
            query,
            key,
            value,
            positions,
            cos_sin_cache,
            is_neox,
            key_cache,
            value_cache,
            layer_slot_mapping,
            layer._k_scale,
            layer._v_scale,
            flash_layout,
            is_fp8_kv_cache,
        )
