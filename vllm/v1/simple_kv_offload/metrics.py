# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prometheus metrics for SimpleCPUOffloadConnector (memo M1-M10).

Reuses the generic, IPC-safe ``OffloadingConnectorStats`` container (flat,
self-describing counter/gauge payload) from the offloading connector, and
registers the offload-specific metric definitions below onto the standard
vLLM metrics endpoint via ``SimpleOffloadPromMetrics``.

Scheduler-side collection (see manager.get_stats). Metrics already exposed by
vLLM core -- external_prefix_cache_{queries,hits} (page-in hit-rate / M3),
prompt_tokens_by_source{external_kv_transfer}, num_preemptions,
kv_cache_usage_perc -- are intentionally NOT duplicated here.
"""

from __future__ import annotations

from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    PromMetric,
    PromMetricT,
)
from vllm.v1.kv_offload.base import (
    OffloadingCounterMetadata,
    OffloadingGaugeMetadata,
    OffloadingMetricMetadata,
)


class MetricName:
    PAGEOUT_BLOCKS = "vllm:kv_offload_pageout_blocks_total"  # M1
    PAGEIN_BLOCKS = "vllm:kv_offload_pagein_blocks_total"  # M1
    STORE_SKIPPED = "vllm:kv_offload_store_skipped_total"  # M7
    POOL_UTILIZATION = "vllm:kv_offload_pool_utilization"  # M5
    BLOCKS_INFLIGHT = "vllm:kv_offload_blocks_inflight"  # M10
    COPY_THREAD_ALIVE = "vllm:kv_offload_copy_thread_alive"  # M9


def get_metric_definitions() -> dict[str, OffloadingMetricMetadata]:
    return {
        MetricName.PAGEOUT_BLOCKS: OffloadingCounterMetadata(
            documentation="Blocks offloaded GPU->CPU (page-out).",
        ),
        MetricName.PAGEIN_BLOCKS: OffloadingCounterMetadata(
            documentation="Blocks paged-in CPU->GPU on resume (page-in).",
        ),
        MetricName.STORE_SKIPPED: OffloadingCounterMetadata(
            documentation="Store blocks skipped because the DRAM pool was full.",
        ),
        MetricName.POOL_UTILIZATION: OffloadingGaugeMetadata(
            documentation="DRAM offload pool utilization (used/total blocks).",
        ),
        MetricName.BLOCKS_INFLIGHT: OffloadingGaugeMetadata(
            documentation="Ref-pinned GPU blocks awaiting an in-flight store.",
        ),
        MetricName.COPY_THREAD_ALIVE: OffloadingGaugeMetadata(
            documentation="Copy-thread health / offload enabled (1) or "
            "failed-disabled (0). Page P1 on 0.",
        ),
    }


class SimpleOffloadPromMetrics(KVConnectorPromMetrics):
    """Maps the flat stats payload onto per-engine Prometheus metrics."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ):
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)
        self._defs = get_metric_definitions()
        self._metrics: dict[str, PromMetricT] = {}
        for name, meta in self._defs.items():
            if isinstance(meta, OffloadingCounterMetadata):
                cls = self._counter_cls
            else:
                cls = self._gauge_cls
            self._metrics[name] = cls(
                name=name, documentation=meta.documentation, labelnames=labelnames
            )
        # (engine_idx, name) -> label-bound metric
        self._bound: dict[tuple[int, str], PromMetricT] = {}

    def _bind(self, name: str, engine_idx: int) -> PromMetricT:
        key = (engine_idx, name)
        m = self._bound.get(key)
        if m is None:
            m = self._metrics[name].labels(*self.per_engine_labelvalues[engine_idx])
            self._bound[key] = m
        return m

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        # Payload layout mirrors OffloadingConnectorStats: {"types": {...},
        # "data": {name: {labelvalues: value}}}.
        types = transfer_stats_data.get("types", {})
        data = transfer_stats_data.get("data", {})
        for name, label_map in data.items():
            if name not in self._metrics:
                continue
            value = label_map.get((), 0)
            metric = self._bind(name, engine_idx)
            if types.get(name) == "counter":
                metric.inc(value)
            else:
                metric.set(value)
