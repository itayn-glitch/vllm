# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Runtime-variable speculative depth (adaptive-K) for the Gemma-4 MTP lane.

A profiled batch-size -> K lookup table selects the LINEAR MTP draft depth
per engine step from the current per-engine running-seq count (num_reqs).
This drives a genuine early exit of the serial MTP draft loop (fewer draft
forwards) AND a matching verify-width reduction (q = K+1) via
``num_draft_tokens_per_req``.

Design constraints (per lane brief):
  * Simple profiled lookup table only. NO learned / confidence / recent-
    acceptance heuristic (acceptance autocorrelation ~+0.16 => weak).
  * Default OFF => byte-identical to the static num_speculative_tokens path.
  * Lossless: reducing K never changes the output distribution (rejection
    sampling still emits the target's own tokens); no teacher gate needed.

Env:
  VLLM_WONDERFUL_ADAPTIVE_K
      Comma-separated ``threshold:k`` pairs with ASCENDING thresholds on the
      per-engine running-seq count B (num_reqs). For a given B, the selected K
      is the k of the largest threshold <= B. Example: "0:4,12:3,20:0" means
      B in [0,12) -> K=4, [12,20) -> K=3, [20,inf) -> K=0 (spec off).
      Empty / unset => adaptive-K disabled.
  VLLM_WONDERFUL_ADAPTIVE_K_HYST
      Integer hysteresis band (in B units, default 0). A downward K switch
      only triggers once B has risen ``hyst`` past the threshold, and an
      upward switch once B has fallen ``hyst`` below it. Smooths flapping at a
      band edge. 0 = per-step switching (no smoothing).
  VLLM_WONDERFUL_ADAPTIVE_K_HIST
      1 => log a periodic (B, K) histogram to the serve log (diagnostics only;
      off by default => zero prod logging tax).
"""

import os

from vllm.logger import init_logger

logger = init_logger(__name__)


def _parse_table(spec: str) -> list[tuple[int, int]]:
    table: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        thr_s, k_s = part.split(":")
        table.append((int(thr_s), int(k_s)))
    table.sort(key=lambda x: x[0])
    if table and table[0][0] != 0:
        # Ensure a value exists for B below the first threshold: the caller's
        # static num_speculative_tokens is used for B < first threshold, but a
        # 0-anchored table is clearer. We keep as-is and fall back in select_k.
        pass
    return table


class AdaptiveKConfig:
    """Immutable, import-time-cached adaptive-K configuration."""

    def __init__(self) -> None:
        spec = os.getenv("VLLM_WONDERFUL_ADAPTIVE_K", "").strip()
        self.enabled = bool(spec)
        self.table = _parse_table(spec) if spec else []
        self.hyst = int(os.getenv("VLLM_WONDERFUL_ADAPTIVE_K_HYST", "0"))
        self.hist = bool(int(os.getenv("VLLM_WONDERFUL_ADAPTIVE_K_HIST", "0")))
        # Profiling-only override: if VLLM_WONDERFUL_ADAPTIVE_K_FORCE_FILE points
        # to a file containing a single integer K, that K is forced for EVERY
        # step (ignoring the table). Lets a single serve sweep K without the
        # ~5min prewarm restart. Default unset => no effect on prod. Re-read on
        # mtime change only (cheap).
        self.force_file = os.getenv("VLLM_WONDERFUL_ADAPTIVE_K_FORCE_FILE", "").strip()
        if self.force_file:
            self.enabled = True
        self._force_k: int | None = None
        self._force_mtime: float = -1.0
        # Hysteresis / histogram runtime state.
        self._last_k: int | None = None
        self._hist_counts: dict[tuple[int, int], int] = {}
        self._hist_n = 0
        if self.enabled:
            logger.info(
                "Adaptive-K ENABLED: table=%s hyst=%d hist=%s",
                self.table,
                self.hyst,
                self.hist,
            )

    def _raw_k(self, num_reqs: int, default_k: int) -> int:
        """Table lookup with no hysteresis. default_k for B below table[0]."""
        k = default_k
        for thr, kk in self.table:
            if num_reqs >= thr:
                k = kk
            else:
                break
        return k

    def select_k(self, num_reqs: int, num_speculative_steps: int) -> int:
        """Return the K to run this step, clamped to [0, num_speculative_steps].

        num_speculative_steps is the serve-configured (max) draft depth and is
        also the default for B below the first table threshold.
        """
        if not self.enabled:
            return num_speculative_steps

        # Profiling force-file override (see __init__).
        if self.force_file:
            try:
                mt = os.path.getmtime(self.force_file)
                if mt != self._force_mtime:
                    with open(self.force_file) as fh:
                        self._force_k = int(fh.read().strip())
                    self._force_mtime = mt
            except (OSError, ValueError):
                pass
            if self._force_k is not None:
                return max(0, min(self._force_k, num_speculative_steps))

        target = self._raw_k(num_reqs, num_speculative_steps)
        target = max(0, min(target, num_speculative_steps))

        if self.hyst > 0 and self._last_k is not None and target != self._last_k:
            # Only switch if B has moved a full hyst band past the boundary in
            # the direction of the switch, using the neighbouring raw-K probes.
            if target < self._last_k:
                # Downward switch: require B - hyst still maps to the lower K.
                probe = self._raw_k(max(0, num_reqs - self.hyst),
                                    num_speculative_steps)
                probe = max(0, min(probe, num_speculative_steps))
                if probe >= self._last_k:
                    target = self._last_k
            else:
                # Upward switch: require B + hyst still maps to the higher K.
                probe = self._raw_k(num_reqs + self.hyst, num_speculative_steps)
                probe = max(0, min(probe, num_speculative_steps))
                if probe <= self._last_k:
                    target = self._last_k

        self._last_k = target

        if self.hist:
            self._hist_n += 1
            key = (num_reqs, target)
            self._hist_counts[key] = self._hist_counts.get(key, 0) + 1
            if self._hist_n % 500 == 0:
                logger.info("Adaptive-K hist (n=%d): %s",
                            self._hist_n, dict(sorted(self._hist_counts.items())))
        return target


_CONFIG: AdaptiveKConfig | None = None


def get_adaptive_k_config() -> AdaptiveKConfig:
    global _CONFIG
    if _CONFIG is None:
        _CONFIG = AdaptiveKConfig()
    return _CONFIG
