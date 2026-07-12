# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SimpleCPUOffloadConnector: minimal CPU KV cache offloading."""

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
    SupportsHMA,
)
from vllm.logger import init_logger
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.simple_kv_offload.manager import (
    SimpleCPUOffloadScheduler,
)
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
)
from vllm.v1.simple_kv_offload.worker import (
    SimpleCPUOffloadWorker,
)

if TYPE_CHECKING:
    from vllm.forward_context import ForwardContext
    from vllm.v1.attention.backend import AttentionMetadata
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

logger = init_logger(__name__)

# Default CPU capacity: 8 GB
DEFAULT_CPU_CAPACITY_BYTES = 8 * (1024**3)


class SimpleCPUOffloadConnector(KVConnectorBase_V1, SupportsHMA):
    """CPU KV cache offloading with custom kernel transfers and BlockPool LRU."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, role, kv_cache_config)

        enable_prefix_caching = vllm_config.cache_config.enable_prefix_caching
        extra_config = self._kv_transfer_config.kv_connector_extra_config or {}

        cpu_capacity_bytes = int(
            extra_config.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES)
        )
        # cpu_bytes_to_use is server-wide for compatibility;
        # cpu_bytes_to_use_per_rank overrides for per-rank capacity.
        world_size = vllm_config.parallel_config.world_size
        cpu_capacity_per_rank = cpu_capacity_bytes // world_size
        if "cpu_bytes_to_use_per_rank" in extra_config:
            explicit = int(extra_config["cpu_bytes_to_use_per_rank"])
            if explicit != cpu_capacity_per_rank:
                logger.warning(
                    "cpu_bytes_to_use_per_rank (%.2f GB) != "
                    "cpu_bytes_to_use/world_size (%.2f GB). Using per-rank value.",
                    explicit / (1024**3),
                    cpu_capacity_per_rank / (1024**3),
                )
            cpu_capacity_per_rank = explicit

        lazy_offload = bool(extra_config.get("lazy_offload", False))
        max_store_blocks_per_step = int(
            extra_config.get("max_store_blocks_per_step", 0)
        )

        self.scheduler_manager: SimpleCPUOffloadScheduler | None = None
        self.worker_handler: SimpleCPUOffloadWorker | None = None

        if not enable_prefix_caching:
            logger.warning(
                "Detected prefix caching disabled, disabling CPU offload "
                "since it requires prefix caching."
            )
            return

        # Boot-time host-RAM validation (finding #2): the whole pinned pool is
        # allocated up-front and is non-swappable. In a DP deployment each of
        # the ``data_parallel_size`` engines independently pins
        # ``world_size * cpu_capacity_per_rank`` bytes on the SAME box, so the
        # box-wide pinned total must fit host RAM. cpu_bytes_to_use is
        # DP-unaware, so enforce it here (config-only, before any allocation).
        # Widened collision / cross-tenant window (finding #4): DRAM retention
        # extends cache lifetime from GPU-churn (seconds) to cross-session DRAM
        # (minutes-hours), so a non-cryptographic block hash accumulates far
        # more collision exposure than GPU-only caching. Recommend sha256
        # (the default) and per-tenant cache_salt for cross-tenant isolation.
        hash_algo = vllm_config.cache_config.prefix_caching_hash_algo
        if hash_algo not in ("sha256", "sha256_cbor"):
            logger.warning(
                "SimpleCPUOffloadConnector active with prefix_caching_hash_algo="
                "%r. Long-lived DRAM KV retention magnifies hash-collision "
                "exposure; use --prefix-caching-hash-algo sha256 and set a "
                "per-tenant cache_salt for cross-tenant isolation.",
                hash_algo,
            )

        allow_undersized = bool(extra_config.get("allow_undersized_pool", False))
        self._validate_host_ram(
            vllm_config,
            cpu_capacity_per_rank,
            world_size,
            allow_oversized=bool(extra_config.get("allow_host_ram_overcommit", False)),
        )

        logger.info(
            "SimpleCPUOffloadConnector: role=%s, "
            "per_rank=%.2f GB, world_size=%d, mode=%s",
            role.name,
            cpu_capacity_per_rank / (1024**3),
            world_size,
            "lazy" if lazy_offload else "eager",
        )

        if role == KVConnectorRole.SCHEDULER:
            from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

            assert kv_cache_config is not None
            scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )
            self.scheduler_manager = SimpleCPUOffloadScheduler(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                scheduler_block_size=scheduler_block_size,
                hash_block_size=hash_block_size,
                lazy_offload=lazy_offload,
                max_store_blocks_per_step=max_store_blocks_per_step,
            )
            # Pool must exceed GPU-KV or offload is pointless: a DRAM pool
            # smaller than GPU-KV gets churn-evicted before/as the GPU copy,
            # so page-in never hits -> silent thrash (finding #2, measured:
            # a 64GB pool vs 72GB GPU-KV had every resume MISS). Fail fast.
            num_gpu_blocks = kv_cache_config.num_blocks
            num_cpu_blocks = self.scheduler_manager.num_cpu_blocks
            if num_cpu_blocks < num_gpu_blocks and not allow_undersized:
                raise ValueError(
                    "SimpleCPUOffloadConnector: DRAM pool must exceed GPU-KV. "
                    f"Derived {num_cpu_blocks} CPU blocks < {num_gpu_blocks} "
                    "GPU-KV blocks; a smaller pool is churn-evicted before "
                    "page-in and never hits (pointless offload). Increase "
                    "--kv-offloading-size (recommend 2-3x GPU-KV bytes) or set "
                    "kv_connector_extra_config.allow_undersized_pool=true to "
                    "override."
                )
        elif role == KVConnectorRole.WORKER:
            self.worker_handler = SimpleCPUOffloadWorker(
                vllm_config, kv_cache_config, cpu_capacity_per_rank
            )

    @staticmethod
    def _read_mem_total_bytes() -> int | None:
        """Total host RAM in bytes from /proc/meminfo, or None if unreadable
        (e.g. non-Linux) so the check degrades to a no-op."""
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024  # kB -> bytes
        except (OSError, ValueError, IndexError):
            return None
        return None

    # Fraction of host RAM the box-wide pinned pool may consume; leaves
    # headroom for weights host-copies, page cache, and the OS.
    HOST_RAM_FRACTION = 0.65

    def _validate_host_ram(
        self,
        vllm_config: VllmConfig,
        cpu_capacity_per_rank: int,
        world_size: int,
        allow_oversized: bool,
    ) -> None:
        mem_total = self._read_mem_total_bytes()
        if mem_total is None:
            return
        dp_size = vllm_config.parallel_config.data_parallel_size
        box_pinned = dp_size * world_size * cpu_capacity_per_rank
        budget = int(self.HOST_RAM_FRACTION * mem_total)
        if box_pinned > budget and not allow_oversized:
            raise ValueError(
                "SimpleCPUOffloadConnector: box-wide pinned DRAM pool "
                f"{box_pinned / (1024**3):.1f} GB "
                f"(DP={dp_size} x world_size={world_size} x "
                f"{cpu_capacity_per_rank / (1024**3):.1f} GB/rank) exceeds "
                f"{self.HOST_RAM_FRACTION:.0%} of MemTotal "
                f"({budget / (1024**3):.1f} GB of "
                f"{mem_total / (1024**3):.1f} GB). Pinned RAM is "
                "non-swappable; oversizing risks the host OOM-killer. Reduce "
                "--kv-offloading-size or set "
                "kv_connector_extra_config.allow_host_ram_overcommit=true."
            )

    # --- Worker-side methods ---

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if self.worker_handler is not None:
            self.worker_handler.register_kv_caches(kv_caches)

    def bind_connector_metadata(
        self,
        connector_metadata: KVConnectorMetadata,
    ) -> None:
        super().bind_connector_metadata(connector_metadata)
        if self.worker_handler is not None:
            assert isinstance(connector_metadata, SimpleCPUOffloadMetadata)
            self.worker_handler.bind_connector_metadata(connector_metadata)

    def clear_connector_metadata(self) -> None:
        super().clear_connector_metadata()
        if self.worker_handler is not None:
            self.worker_handler.clear_connector_metadata()

    def handle_preemptions(self, kv_connector_metadata: KVConnectorMetadata) -> None:
        if self.worker_handler is not None:
            assert isinstance(kv_connector_metadata, SimpleCPUOffloadMetadata)
            self.worker_handler.handle_preemptions(kv_connector_metadata)

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        pass  # Launch loads ops in get_finished() after launching model execution

    def wait_for_layer_load(self, layer_name: str) -> None:
        pass  # Always load asynchronously and deferred to get_finished()

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: "AttentionMetadata",
        **kwargs: Any,
    ) -> None:
        pass  # Always save asynchronously and deferred to get_finished()

    def wait_for_save(self) -> None:
        pass  # All stores are driven by get_finished() and no wait needed

    def get_finished(
        self,
        finished_req_ids: set[str],
    ) -> tuple[set[str] | None, set[str] | None]:
        if self.worker_handler is not None:
            return self.worker_handler.get_finished(finished_req_ids)
        return None, None

    def get_block_ids_with_load_errors(self) -> set[int]:
        if self.worker_handler is not None:
            return self.worker_handler.get_block_ids_with_load_errors()
        return set()

    def build_connector_worker_meta(self):
        if self.worker_handler is not None:
            return self.worker_handler.build_connector_worker_meta()
        return None

    # --- Scheduler-side methods ---

    def bind_gpu_block_pool(self, gpu_block_pool: "BlockPool") -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.bind_gpu_block_pool(gpu_block_pool)

    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_num_new_matched_tokens(
                request, num_computed_tokens
            )
        return 0, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_state_after_alloc(
                request, blocks, num_external_tokens
            )

    def build_connector_meta(
        self,
        scheduler_output: SchedulerOutput,
    ) -> KVConnectorMetadata:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.build_connector_meta(scheduler_output)
        return SimpleCPUOffloadMetadata()

    def update_connector_output(
        self,
        connector_output: KVConnectorOutput,
    ) -> None:
        if self.scheduler_manager is not None:
            self.scheduler_manager.update_connector_output(connector_output)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished(request, block_ids)
        return False, None

    def request_finished_all_groups(
        self,
        request: "Request",
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.request_finished_all_groups(
                request, block_ids
            )
        return False, None

    # NOTE: New API only for SimpleCPUOffloadConnector.
    def has_pending_transfers(self) -> bool:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.has_pending_stores()
        return False

    def take_events(self) -> Iterable[KVCacheEvent]:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.take_events()
        return []

    # --- Metrics (M1-M10): exposed via the standard vLLM metrics endpoint ---

    def get_kv_connector_stats(self):
        if self.scheduler_manager is not None:
            return self.scheduler_manager.get_stats()
        return None

    @classmethod
    def build_kv_connector_stats(cls, data: dict[str, Any] | None = None):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
            OffloadingConnectorStats,
        )

        return (
            OffloadingConnectorStats(data=data)
            if data is not None
            else OffloadingConnectorStats()
        )

    @classmethod
    def build_prom_metrics(
        cls,
        vllm_config: VllmConfig,
        metric_types,
        labelnames,
        per_engine_labelvalues,
    ):
        from vllm.v1.simple_kv_offload.metrics import SimpleOffloadPromMetrics

        return SimpleOffloadPromMetrics(
            vllm_config, metric_types, labelnames, per_engine_labelvalues
        )

    # NOTE: Workers are not contacted. In-flight transfers drain naturally,
    # and stale completions are ignored by the guarded
    # SimpleCPUOffloadScheduler._process_store_event().
    def reset_cache(self) -> bool | None:
        if self.scheduler_manager is not None:
            return self.scheduler_manager.reset()
        return None
