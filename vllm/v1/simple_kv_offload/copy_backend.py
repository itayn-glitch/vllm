# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DMA copy backend for GPU<->CPU block transfers."""

from __future__ import annotations

import queue
import threading

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    BatchMemcpyParams,
    build_params,
    copy_blocks,
)

logger = init_logger(__name__)


class DmaCopyBackend:
    """cuMemcpyBatchAsync copy backend (background thread)."""

    def __init__(self) -> None:
        self._store_params: BatchMemcpyParams | None = None
        self._load_params: BatchMemcpyParams | None = None
        self._load_stream: torch.cuda.Stream | None = None
        self._store_stream: torch.cuda.Stream | None = None
        self._queue: queue.SimpleQueue | None = None
        self._thread: threading.Thread | None = None
        self._shutdown: bool = False
        # Health / fail-closed state (finding #1). Once a copy raises, the
        # backend is marked dead: it stops attempting real DMAs but keeps
        # draining the queue (recording a completion event for every enqueued
        # transfer) so waiters never hang and refs never leak. Failed store
        # events are surfaced so the scheduler releases their blocks WITHOUT
        # caching (never make half/never-copied KV discoverable).
        self._alive: bool = True
        self._lock: threading.Lock = threading.Lock()
        self._failed_store_events: set[int] = set()
        self._failed_load_events: set[int] = set()
        # GPU block ids of failed loads, reported via the worker's
        # get_block_ids_with_load_errors() so the scheduler recomputes those
        # blocks instead of decoding on never-copied KV.
        self._failed_load_gpu_blocks: set[int] = set()

    def init(
        self,
        gpu_caches: dict[str, torch.Tensor],
        cpu_caches: dict[str, torch.Tensor],
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        self._load_stream = load_stream
        self._store_stream = store_stream

        # Stores read the live KV cache -> STREAM (paired with the compute-done
        # wait in get_finished); loads read stable pinned host memory -> ANY.
        self._store_params = build_params(
            gpu_caches,
            cpu_caches,
            store_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
        )
        self._load_params = build_params(
            cpu_caches,
            gpu_caches,
            load_stream,
            src_access_order=CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
        )

        self._queue = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._copy_loop,
            args=(self._queue, device, load_stream, store_stream),
            daemon=True,
            name="kv-offload-copy",
        )
        self._thread.start()

    def is_alive(self) -> bool:
        """False once a copy has failed (offload should be disabled)."""
        return self._alive

    def pop_failed_store_events(self) -> set[int]:
        """Drain store event indices whose DMA failed (route to non-caching
        release on the scheduler side)."""
        with self._lock:
            failed = self._failed_store_events
            self._failed_store_events = set()
            return failed

    def pop_failed_load_events(self) -> set[int]:
        with self._lock:
            failed = self._failed_load_events
            self._failed_load_events = set()
            return failed

    def pop_failed_load_gpu_blocks(self) -> set[int]:
        """Drain GPU block ids whose H2D load failed (never/partially copied).
        Reported as invalid_block_ids so the scheduler recomputes them."""
        with self._lock:
            failed = self._failed_load_gpu_blocks
            self._failed_load_gpu_blocks = set()
            return failed

    def launch_copy(
        self,
        src_blocks: list[int],
        dst_blocks: list[int],
        is_store: bool,
        event_idx: int,
        events_list: list[tuple[int, torch.Event]],
        wait_event: torch.Event | None = None,
    ) -> None:
        params = self._store_params if is_store else self._load_params
        assert params is not None and self._queue is not None
        self._queue.put(
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            )
        )

    def shutdown(self) -> None:
        if self._shutdown:
            return
        self._shutdown = True
        if self._queue is not None:
            self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def _mark_failed(
        self, is_store: bool, event_idx: int, dst_blocks: list[int]
    ) -> None:
        with self._lock:
            self._alive = False
            if is_store:
                self._failed_store_events.add(event_idx)
            else:
                self._failed_load_events.add(event_idx)
                # For loads, dst = the GPU blocks that now hold garbage.
                self._failed_load_gpu_blocks.update(dst_blocks)

    def _copy_loop(
        self,
        q: queue.SimpleQueue,
        device: torch.device,
        load_stream: torch.cuda.Stream,
        store_stream: torch.cuda.Stream,
    ) -> None:
        current_platform.set_device(device)
        while True:
            item = q.get()
            if item is None:
                return
            (
                src_blocks,
                dst_blocks,
                params,
                is_store,
                event_idx,
                events_list,
                wait_event,
            ) = item
            stream = store_stream if is_store else load_stream
            # Fail-closed: attempt the real DMA only while healthy. On any
            # error, mark dead and fall through to drain mode -- we STILL
            # record a completion event for this (and every later) transfer so
            # the worker's poll always drains and never leaks ref-pinned blocks
            # or hangs a resume. Failed stores are tracked so the scheduler
            # releases their blocks without caching un/half-copied KV.
            try:
                if self._alive:
                    if wait_event is not None:
                        stream.wait_event(wait_event)
                    copy_blocks(src_blocks, dst_blocks, params)
                else:
                    self._mark_failed(is_store, event_idx, dst_blocks)
            except Exception:
                logger.exception(
                    "KV-offload DMA copy failed (is_store=%s, event=%d); "
                    "disabling offload and draining to re-prefill.",
                    is_store,
                    event_idx,
                )
                self._mark_failed(is_store, event_idx, dst_blocks)
            event = torch.Event()
            event.record(stream)
            events_list.append((event_idx, event))
