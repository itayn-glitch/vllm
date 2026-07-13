# SPDX-License-Identifier: Apache-2.0
"""Incremental / session-cached tokenization for warm multi-turn chat.

Warm turns re-encode the entire ~11k-token rendered chat prompt on every turn
(~11ms/req, the single host-side hot function per the host-overhead profile),
even though only the final turn changed. This caches the token ids of a
rendered-prompt prefix and re-encodes only from the last safe seam before the
divergence point, yielding a byte/token-identical result to a full re-encode.

Lookup is sublinear in cache size: instead of scanning every cached
conversation, entries register hash "checkpoints" at their newline-preceded
safe-seam offsets into a global index; a query hashes its own newline offsets in
a single O(len) pass (outside the lock) and probes the index (O(1) each). No
held-lock linear scan, no per-cache-size cost. See DESIGN.md for the seam proof.

Seam safety: HF fast tokenizers isolate added/special tokens via the
AddedVocabulary trie before BPE, and (for a metaspace/SentencePiece
pre-tokenizer) whitespace marks a pre-token split point, so BPE merges never
cross a special-token or whitespace boundary:

    encode(S) == encode(S[:c]) ++ encode(S[c:], add_special_tokens=False)

for any offset ``c`` at a special-token boundary or immediately after
whitespace. Verified 0-failure over thousands of real Gemma-4 boundaries.

Env-gated, default OFF. Fails safe: any ineligible request or internal
inconsistency falls back to a normal full encode.
"""

from __future__ import annotations

import hashlib
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - allows standalone unit testing
    import logging

    logger = logging.getLogger(__name__)

_NEWLINE_RE = re.compile("\n")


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
    ineligible: int = 0
    tokens_reused: int = 0
    tokens_encoded: int = 0
    verify_checks: int = 0
    verify_mismatches: int = 0
    evictions: int = 0

    def snapshot(self) -> dict[str, int]:
        return dict(self.__dict__)


STATS = IncrTokenizeStats()


@dataclass
class _Entry:
    eid: int
    text: str
    ids: list[int]
    # sorted-by-char_end safe seams: (char_end_offset, num_tokens_up_to_here)
    seams: list[tuple[int, int]]
    ckpts: list[bytes] = field(default_factory=list)  # index keys, for cleanup
    nbytes: int = 0


def _est_bytes(text: str, ids: list[int], n_seams: int, n_ckpts: int) -> int:
    """Rough resident-byte estimate (not just source chars — the review noted
    MAX_CHARS undercounts ids/seams/ckpts)."""
    return len(text) + len(ids) * 32 + n_seams * 64 + n_ckpts * 80


class _Cache:
    """Global cache with a checkpoint index for O(len)-lookup and true LRU."""

    def __init__(self, max_entries: int, max_bytes: int, max_ckpts: int) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.max_ckpts = max_ckpts
        self._lock = threading.Lock()
        self._entries: OrderedDict[int, _Entry] = OrderedDict()
        self._index: dict[bytes, tuple[int, int, int]] = {}
        self._next_eid = 0
        self._bytes = 0

    def lookup(
        self, text: str, contract: bytes, min_prefix: int
    ) -> tuple[list[int], int, int, list[tuple[int, int]]] | None:
        """Longest cached newline-seam prefix of ``text`` under ``contract``.

        Returns (prefix_ids_copy, char_off, tok_count, prefix_seams_copy) or
        None. The O(len) hashing pass runs on the local string with NO lock
        held; only the O(1) index probes take the lock.
        """
        cand = _checkpoint_digests(text, contract, min_prefix, self.max_ckpts)
        if not cand:
            return None
        with self._lock:
            for off, hkey in reversed(cand):  # longest offset first
                hit = self._index.get(hkey)
                if hit is None:
                    continue
                eid, choff, tokc = hit
                if choff != off:
                    continue
                entry = self._entries.get(eid)
                if entry is None:
                    continue
                # collision guard: exact prefix equality (O(off), only on a hit)
                if entry.text[:off] != text[:off]:
                    continue
                self._entries.move_to_end(eid)  # LRU refresh on use
                idx = _seam_index_at(entry.seams, off)
                if idx < 0:
                    continue
                prefix_seams = list(entry.seams[: idx + 1])
                return list(entry.ids[:tokc]), off, tokc, prefix_seams
        return None

    def insert(
        self,
        text: str,
        ids: list[int],
        seams: list[tuple[int, int]],
        contract: bytes,
    ) -> None:
        ckpt_pairs = _entry_checkpoints(text, seams, contract, self.max_ckpts)
        with self._lock:
            eid = self._next_eid
            self._next_eid += 1
            ckpt_keys = [k for _, k in ckpt_pairs]
            nbytes = _est_bytes(text, ids, len(seams), len(ckpt_keys))
            self._entries[eid] = _Entry(
                eid=eid, text=text, ids=ids, seams=seams,
                ckpts=ckpt_keys, nbytes=nbytes,
            )
            self._bytes += nbytes
            for off, k in ckpt_pairs:
                self._index[k] = (eid, off, _tok_at(seams, off))
            self._evict()

    def _evict(self) -> None:
        while self._entries and (
            len(self._entries) > self.max_entries or self._bytes > self.max_bytes
        ):
            _, victim = self._entries.popitem(last=False)  # global oldest
            self._bytes -= victim.nbytes
            for k in victim.ckpts:
                cur = self._index.get(k)
                if cur is not None and cur[0] == victim.eid:
                    del self._index[k]
            STATS.evictions += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._index.clear()
            self._next_eid = 0
            self._bytes = 0

    def debug_state(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "index": len(self._index),
                "bytes": self._bytes,
            }


def _seam_index_at(seams: list[tuple[int, int]], off: int) -> int:
    lo, hi = 0, len(seams)
    while lo < hi:
        mid = (lo + hi) // 2
        if seams[mid][0] < off:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(seams) and seams[lo][0] == off:
        return lo
    return -1


def _tok_at(seams: list[tuple[int, int]], off: int) -> int:
    idx = _seam_index_at(seams, off)
    return seams[idx][1] if idx >= 0 else -1


def _newline_offsets(text: str, max_ckpts: int) -> list[int]:
    offs = [m.end() for m in _NEWLINE_RE.finditer(text)]
    if len(offs) > max_ckpts:
        offs = offs[-max_ckpts:]
    return offs


def _digests_at(
    text: str, offsets: list[int], contract: bytes
) -> list[tuple[int, bytes]]:
    """One O(len) pass: (offset, H(contract||text[:offset])) for each offset."""
    if not offsets:
        return []
    h = hashlib.blake2b(digest_size=16)
    h.update(contract)
    out: list[tuple[int, bytes]] = []
    prev = 0
    for off in offsets:
        h.update(text[prev:off].encode("utf-8"))
        prev = off
        out.append((off, h.copy().digest()))
    return out


def _checkpoint_digests(
    text: str, contract: bytes, min_prefix: int, max_ckpts: int
) -> list[tuple[int, bytes]]:
    offs = [o for o in _newline_offsets(text, max_ckpts) if o >= min_prefix]
    return _digests_at(text, offs, contract)


def _entry_checkpoints(
    text: str, seams: list[tuple[int, int]], contract: bytes, max_ckpts: int
) -> list[tuple[int, bytes]]:
    """Checkpoints at the entry's newline-preceded SEAM offsets (proven-safe
    subset of newline offsets), most-recent ``max_ckpts``."""
    seam_ends = {c for c, _ in seams}
    offs = [o for o in _newline_offsets(text, 10 ** 9) if o in seam_ends]
    if len(offs) > max_ckpts:
        offs = offs[-max_ckpts:]
    return _digests_at(text, offs, contract)


_CACHES: dict[int, _Cache] = {}
_CACHES_LOCK = threading.Lock()
_SPECIAL_IDS: dict[int, frozenset[int]] = {}


def _get_cache(tokenizer: Any) -> _Cache:
    key = id(tokenizer)
    with _CACHES_LOCK:
        c = _CACHES.get(key)
        if c is None:
            c = _Cache(
                max_entries=_env_int("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", 512),
                max_bytes=_env_int(
                    "VLLM_WONDERFUL_INCR_TOKENIZE_MAX_BYTES", 256 * 1024 * 1024
                ),
                max_ckpts=_env_int("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_CKPTS", 64),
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
        try:
            for tid, tok in getattr(tokenizer, "added_tokens_decoder", {}).items():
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
    """Sorted (char_end, num_tokens) safe seams: token boundary at ``e`` is safe
    when the token is special/added or ``text[e-1]`` is whitespace."""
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
    """Return token ids for ``text`` via the incremental path, or None to tell
    the caller to run its normal full encode. Returned ids are byte/token
    identical to ``tokenizer(text, **encode_kwargs)["input_ids"]``.
    """
    if not is_enabled():
        return None
    if not isinstance(text, str):
        STATS.ineligible += 1
        _maybe_dump_stats()
        return None
    if encode_kwargs.get("return_offsets_mapping"):
        STATS.ineligible += 1
        _maybe_dump_stats()
        return None
    max_length = encode_kwargs.get("max_length")
    if not isinstance(max_length, int):
        max_length = None

    verify = _env_bool("VLLM_WONDERFUL_INCR_TOKENIZE_VERIFY", "0")
    min_prefix = _env_int("VLLM_WONDERFUL_INCR_TOKENIZE_MIN_PREFIX", 256)
    special = _special_ids(tokenizer)
    cache = _get_cache(tokenizer)

    add_special = bool(encode_kwargs.get("add_special_tokens", True))
    # Cache namespace = full token-affecting contract. An entry produced with
    # add_special_tokens=True must NEVER be reused for a False request.
    contract = b"as1" if add_special else b"as0"

    used_incremental = False
    hit = cache.lookup(text, contract, min_prefix)
    if hit is not None:
        prefix_ids, char_c, tok_k, prefix_seams = hit
        suffix_enc = tokenizer(
            text[char_c:], add_special_tokens=False, return_offsets_mapping=True
        )
        suffix_ids = list(suffix_enc["input_ids"])
        suffix_off = suffix_enc["offset_mapping"]
        ids = prefix_ids + suffix_ids
        used_incremental = True
        STATS.hits += 1
        STATS.tokens_reused += tok_k
        STATS.tokens_encoded += len(suffix_ids)
        suffix_seams = _build_seams(text[char_c:], suffix_ids, suffix_off, special)
        new_seams = prefix_seams + [
            (char_c + c, tok_k + t) for c, t in suffix_seams
        ]
    else:
        STATS.misses += 1
        full = tokenizer(
            text, add_special_tokens=add_special, return_offsets_mapping=True
        )
        ids = list(full["input_ids"])
        STATS.tokens_encoded += len(ids)
        new_seams = _build_seams(text, ids, full["offset_mapping"], special)

    # VERIFY BEFORE INSERT — never poison the cache with a mismatching entry.
    if verify:
        STATS.verify_checks += 1
        ref = list(tokenizer(text, **encode_kwargs)["input_ids"])
        if ref != ids:
            STATS.verify_mismatches += 1
            logger.error(
                "incr-tokenize VERIFY MISMATCH len(ref)=%d len(ids)=%d "
                "incremental=%s — NOT caching; returning full encode",
                len(ref), len(ids), used_incremental,
            )
            _maybe_dump_stats()
            return ref  # do not insert the bad entry

    # Truncation guard: max_length is a ceiling; if our exact result would be
    # truncated, defer to the caller's tokenizer truncation semantics.
    if max_length is not None and len(ids) > max_length:
        STATS.ineligible += 1
        _maybe_dump_stats()
        return None

    cache.insert(text, ids, new_seams, contract)
    _maybe_dump_stats()
    return ids


_last_dump = [0.0]


def _maybe_dump_stats() -> None:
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


def debug_cache_state(tokenizer: Any) -> dict[str, int]:
    return _get_cache(tokenizer).debug_state()


def reset_stats_for_test() -> None:
    global STATS
    STATS = IncrTokenizeStats()


def reset_for_test() -> None:
    global STATS
    with _CACHES_LOCK:
        for c in _CACHES.values():
            c.clear()
        _CACHES.clear()
        _SPECIAL_IDS.clear()
    STATS = IncrTokenizeStats()
