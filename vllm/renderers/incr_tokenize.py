# SPDX-License-Identifier: Apache-2.0
"""Incremental / session-cached tokenization for warm multi-turn chat.

Warm turns re-encode the entire ~11k-token rendered chat prompt on every turn
(~11ms/req, the single host-side hot function per the host-overhead profile),
even though only the final turn changed. This caches the token ids of a
rendered-prompt prefix keyed by the prefix string and re-encodes only from the
last special-token boundary before the divergence point, yielding a
byte/token-identical result to a full re-encode.

Seam safety: HF fast tokenizers isolate added/special tokens via the
AddedVocabulary trie before BPE, so BPE merges never cross a special-token
boundary. Cutting exactly at the end of a special token therefore coincides
with a chunk boundary the tokenizer would create anyway:

    encode(S) == encode(S[:c]) ++ encode(S[c:], add_special_tokens=False)

for any offset ``c`` at the end of a special token. Gemma-4's chat template
emits ``<bos>``/``<start_of_turn>``/``<end_of_turn>`` at every message boundary,
giving dense safe seams. See results/incr-tokenize/DESIGN.md for the full proof.

Env-gated, default OFF. Fails safe: any ineligible request or internal
inconsistency falls back to a normal full encode.
"""

from __future__ import annotations

import os
import threading
from bisect import bisect_right
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - allows standalone unit testing
    import logging

    logger = logging.getLogger(__name__)


def _env_bool(name: str, default: str = "0") -> bool:
    try:
        import vllm.envs as envs

        if hasattr(envs, name):
            return bool(getattr(envs, name))
    except Exception:
        pass
    return bool(int(os.getenv(name, default)))


def _env_int(name: str, default: int) -> int:
    try:
        import vllm.envs as envs

        if hasattr(envs, name):
            return int(getattr(envs, name))
    except Exception:
        pass
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


@dataclass
class IncrTokenizeStats:
    hits: int = 0
    misses: int = 0
    # partial: eligible + a candidate found, but no usable seam -> full encode
    partial: int = 0
    ineligible: int = 0
    tokens_reused: int = 0
    tokens_encoded: int = 0
    verify_checks: int = 0

    def snapshot(self) -> dict[str, int]:
        return dict(self.__dict__)


STATS = IncrTokenizeStats()


@dataclass
class _Entry:
    text: str
    ids: list[int]
    # sorted by char_end; each is (char_end_offset, num_tokens_up_to_here)
    seams: list[tuple[int, int]] = field(default_factory=list)


class _TokenizerCache:
    """Bounded LRU of rendered-prompt -> token-id encodings, bucketed by the
    first ``_BUCKET_CHARS`` chars so same-system-prompt sessions cluster."""

    _BUCKET_CHARS = 256

    def __init__(self, max_entries: int, max_chars: int) -> None:
        self.max_entries = max_entries
        self.max_chars = max_chars
        self._lock = threading.Lock()
        # bucket_key -> OrderedDict[text -> _Entry] (LRU within bucket)
        self._buckets: dict[int, OrderedDict[str, _Entry]] = {}
        self._n = 0
        self._chars = 0

    def _bucket_key(self, text: str) -> int:
        return hash(text[: self._BUCKET_CHARS])

    def best_candidate(self, text: str) -> _Entry | None:
        """Return the cached entry sharing the longest char prefix with ``text``
        (most-recently-used tie-break). Read-only; returns a snapshot-safe ref."""
        bk = self._bucket_key(text)
        with self._lock:
            bucket = self._buckets.get(bk)
            if not bucket:
                return None
            best: _Entry | None = None
            best_lcp = -1
            # iterate MRU-first
            for entry in reversed(bucket.values()):
                lcp = _common_prefix_len(text, entry.text)
                if lcp > best_lcp:
                    best_lcp = lcp
                    best = entry
            return best

    def insert(self, entry: _Entry) -> None:
        bk = self._bucket_key(entry.text)
        with self._lock:
            bucket = self._buckets.setdefault(bk, OrderedDict())
            old = bucket.pop(entry.text, None)
            if old is not None:
                self._chars -= len(old.text)
                self._n -= 1
            bucket[entry.text] = entry
            self._n += 1
            self._chars += len(entry.text)
            if not bucket:
                self._buckets.pop(bk, None)
            self._evict()

    def _evict(self) -> None:
        # called under lock. Evict oldest across buckets until within bounds.
        while self._n > self.max_entries or self._chars > self.max_chars:
            victim_bk = None
            for k, b in self._buckets.items():
                if b:
                    victim_bk = k
                    break
            if victim_bk is None:
                break
            b = self._buckets[victim_bk]
            _, old = b.popitem(last=False)
            self._chars -= len(old.text)
            self._n -= 1
            if not b:
                self._buckets.pop(victim_bk, None)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()
            self._n = 0
            self._chars = 0


def _common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    # os.path.commonprefix is O(n) C-ish over lists; do a direct scan with a
    # fast-path chunk compare to keep this well under the tokenize cost.
    if a[:n] == b[:n]:
        return n
    lo, hi = 0, n
    # binary search the divergence point on equal-prefix predicate
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[:mid] == b[:mid]:
            lo = mid
        else:
            hi = mid - 1
    return lo


# id(tokenizer) -> cache
_CACHES: dict[int, _TokenizerCache] = {}
_CACHES_LOCK = threading.Lock()
# id(tokenizer) -> frozenset special ids
_SPECIAL_IDS: dict[int, frozenset[int]] = {}


def _get_cache(tokenizer: Any) -> _TokenizerCache:
    key = id(tokenizer)
    with _CACHES_LOCK:
        c = _CACHES.get(key)
        if c is None:
            c = _TokenizerCache(
                max_entries=_env_int(
                    "VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", 256
                ),
                max_chars=_env_int(
                    "VLLM_WONDERFUL_INCR_TOKENIZE_MAX_CHARS", 4_000_000
                ),
            )
            _CACHES[key] = c
        return c


def _special_ids(tokenizer: Any) -> frozenset[int]:
    key = id(tokenizer)
    ids = _SPECIAL_IDS.get(key)
    if ids is None:
        collected: set[int] = set()
        try:
            for i in getattr(tokenizer, "all_special_ids", []) or []:
                collected.add(int(i))
        except Exception:
            pass
        # also any explicitly-special entry in the added-token table
        try:
            for tid, tok in getattr(
                tokenizer, "added_tokens_decoder", {}
            ).items():
                if getattr(tok, "special", False):
                    collected.add(int(tid))
        except Exception:
            pass
        ids = frozenset(collected)
        _SPECIAL_IDS[key] = ids
    return ids


def _build_seams(
    text: str,
    ids: list[int],
    offsets: list[tuple[int, int]],
    special: frozenset[int],
) -> list[tuple[int, int]]:
    """Build sorted (char_end, num_tokens) safe re-tokenization seams.

    A token boundary at char offset ``e`` is a safe seam when either the token
    ending there is a special/added token, or ``text[e-1]`` is whitespace. For a
    metaspace (SentencePiece) pre-tokenizer, whitespace marks a pre-token split
    point, so the text after it is tokenized independently of what precedes it
    (segment independence) — verified 0-failure over thousands of real Gemma-4
    boundaries incl. Hebrew + tool JSON. See DESIGN.md.
    """
    n = len(text)
    seams: list[tuple[int, int]] = []
    for pos, tid in enumerate(ids):
        end = int(offsets[pos][1])
        if end <= 0 or end > n:
            continue
        if tid in special or text[end - 1].isspace():
            seams.append((end, pos + 1))
    return seams


def is_enabled() -> bool:
    return _env_bool("VLLM_WONDERFUL_INCR_TOKENIZE", "0")


def maybe_incremental_encode(
    tokenizer: Any,
    text: str,
    encode_kwargs: dict[str, Any],
) -> list[int] | None:
    """Return token ids for ``text`` using the incremental path, or None to tell
    the caller to run its normal full encode.

    When it returns ids they are guaranteed byte/token-identical to
    ``tokenizer(text, **encode_kwargs)["input_ids"]`` (verified by the property
    tests, and at runtime when ``_VERIFY=1``).
    """
    if not is_enabled():
        return None
    # Eligibility: plain str, no offsets. Truncation is handled as a guard
    # below (vLLM sets truncation=True + max_length=max_model_len-max_out+1 on
    # EVERY request as a length ceiling, not an actual truncation), so we do NOT
    # reject on it here — instead we fall back to a full encode only if the
    # incremental result would actually exceed max_length.
    if not isinstance(text, str):
        STATS.ineligible += 1
        _maybe_dump_stats()
        return None
    if encode_kwargs.get("return_offsets_mapping"):
        STATS.ineligible += 1
        _maybe_dump_stats()
        return None
    # max_length may be an int ceiling; only a would-truncate result falls back.
    max_length = encode_kwargs.get("max_length")
    if not isinstance(max_length, int):
        max_length = None

    verify = _env_bool("VLLM_WONDERFUL_INCR_TOKENIZE_VERIFY", "0")
    min_prefix = _env_int("VLLM_WONDERFUL_INCR_TOKENIZE_MIN_PREFIX", 256)
    special = _special_ids(tokenizer)
    cache = _get_cache(tokenizer)

    add_special = encode_kwargs.get("add_special_tokens", True)

    ids: list[int]
    used_incremental = False
    candidate = cache.best_candidate(text)
    if candidate is not None:
        lcp = _common_prefix_len(text, candidate.text)
    else:
        lcp = 0

    if candidate is not None and lcp >= min_prefix and candidate.seams:
        # largest seam char_end <= lcp
        idx = bisect_right(candidate.seams, (lcp, 1 << 62)) - 1
        if idx >= 0:
            char_c, tok_k = candidate.seams[idx]
            if 0 < char_c <= lcp and 0 < tok_k <= len(candidate.ids):
                prefix_ids = candidate.ids[:tok_k]
                suffix_enc = tokenizer(
                    text[char_c:],
                    add_special_tokens=False,
                    return_offsets_mapping=True,
                )
                suffix_ids = list(suffix_enc["input_ids"])
                suffix_off = suffix_enc["offset_mapping"]
                ids = prefix_ids + suffix_ids
                used_incremental = True
                STATS.hits += 1
                STATS.tokens_reused += tok_k
                STATS.tokens_encoded += len(suffix_ids)
                # build new entry seams: reused prefix seams + shifted suffix
                suffix_text = text[char_c:]
                suffix_seams = _build_seams(
                    suffix_text, suffix_ids, suffix_off, special
                )
                shifted = [(char_c + e, tok_k + k2) for e, k2 in suffix_seams]
                new_seams = list(candidate.seams[: idx + 1]) + shifted
                cache.insert(_Entry(text=text, ids=ids, seams=new_seams))

    if not used_incremental:
        # Miss (or no usable seam): one full encode WITH offsets to seed the
        # cache. This is the encode the caller would have done anyway.
        if candidate is not None:
            STATS.partial += 1
        else:
            STATS.misses += 1
        full = tokenizer(
            text,
            add_special_tokens=add_special,
            return_offsets_mapping=True,
        )
        ids = list(full["input_ids"])
        STATS.tokens_encoded += len(ids)
        seams = _build_seams(text, ids, full["offset_mapping"], special)
        cache.insert(_Entry(text=text, ids=ids, seams=seams))

    # Truncation guard: vLLM passes max_length as a ceiling. If our (exact)
    # token count would exceed it, the caller's full encode must apply the
    # tokenizer's own truncation semantics — fall back rather than guess.
    if max_length is not None and len(ids) > max_length:
        STATS.ineligible += 1
        _maybe_dump_stats()
        return None

    _maybe_dump_stats()

    if verify:
        STATS.verify_checks += 1
        ref = list(tokenizer(text, **encode_kwargs)["input_ids"])
        if ref != ids:
            logger.error(
                "incr-tokenize VERIFY MISMATCH len(ref)=%d len(ids)=%d "
                "incremental=%s",
                len(ref),
                len(ids),
                used_incremental,
            )
            # fail safe: trust the full encode
            return ref

    return ids


_last_dump = [0.0]


def _maybe_dump_stats() -> None:
    """Throttled JSON stats dump for out-of-process observation (bench/staging)."""
    path = os.getenv("VLLM_WONDERFUL_INCR_TOKENIZE_STATS_PATH")
    if not path:
        return
    import time as _t

    now = _t.monotonic()
    if now - _last_dump[0] < 1.0:
        return
    _last_dump[0] = now
    try:
        import json as _j

        with open(path, "w") as f:
            f.write(_j.dumps(STATS.snapshot()))
    except Exception:
        pass


def get_stats() -> dict[str, int]:
    return STATS.snapshot()


def reset_stats_for_test() -> None:
    """Reset counters only, keeping the caches (test-only)."""
    global STATS
    STATS = IncrTokenizeStats()


def reset_for_test() -> None:
    """Clear all caches + stats (test-only)."""
    global STATS
    with _CACHES_LOCK:
        for c in _CACHES.values():
            c.clear()
        _CACHES.clear()
        _SPECIAL_IDS.clear()
    STATS = IncrTokenizeStats()
