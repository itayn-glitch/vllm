# SPDX-License-Identifier: Apache-2.0
"""Unit + identity property tests for incremental/session-cached tokenization.

The FakeTokenizer deliberately reproduces the BPE cross-boundary merge hazard
(it pair-merges characters over a whole non-special segment), so a naive
encode(prefix)+encode(suffix) at an arbitrary offset would give the WRONG token
stream. The incremental encoder must still be byte/token-identical because it
only cuts at special-token boundaries. A real-Gemma identity test (Hebrew +
tool JSON, random splits) runs on-box when GEMMA_TOKENIZER_PATH is set.
"""

from __future__ import annotations

import os
import random

import pytest

from vllm.renderers import incr_tokenize as it


# ---------------------------------------------------------------------------
# Fake tokenizer: atomic special tokens + parity-pairing "BPE" within segments.
# ---------------------------------------------------------------------------
_SPECIALS = {"<bos>": 1, "<s>": 2, "<e>": 3}  # bos / start-turn / end-turn


class FakeTokenizer:
    is_fast = True
    all_special_ids = list(_SPECIALS.values())
    added_tokens_decoder: dict = {}

    def _piece_id(self, piece: str) -> int:
        return 1000 + (hash(piece) % 100000)

    def _encode_segment(self, seg: str, start: int):
        # Metaspace-faithful: whitespace is a HARD token split (a boundary right
        # after whitespace is safe, matching real Gemma), while a non-whitespace
        # run is pair-merged so cutting mid-word at an odd offset changes the
        # stream (the BPE cross-boundary hazard the seam rule must avoid).
        ids, offs = [], []
        i, n = 0, len(seg)
        while i < n:
            if seg[i].isspace():
                ids.append(self._piece_id(seg[i]))
                offs.append((start + i, start + i + 1))
                i += 1
            else:
                j = i
                while j < n and not seg[j].isspace():
                    j += 1
                k = i
                while k < j:
                    piece = seg[k : k + 2]
                    ids.append(self._piece_id(piece))
                    offs.append((start + k, start + k + len(piece)))
                    k += 2
                i = j
        return ids, offs

    def __call__(
        self,
        text: str,
        add_special_tokens: bool = True,
        return_offsets_mapping: bool = False,
        truncation: bool = False,
        max_length=None,
        **kw,
    ):
        # add_special_tokens is a no-op (matches Gemma: no auto BOS).
        ids: list[int] = []
        offs: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            matched = None
            for surf, sid in _SPECIALS.items():
                if text.startswith(surf, i):
                    matched = (surf, sid)
                    break
            if matched is not None:
                surf, sid = matched
                ids.append(sid)
                offs.append((i, i + len(surf)))
                i += len(surf)
            else:
                # consume until next special
                j = i
                while j < n and not any(
                    text.startswith(s, j) for s in _SPECIALS
                ):
                    j += 1
                sids, soffs = self._encode_segment(text[i:j], i)
                ids += sids
                offs += soffs
                i = j
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


def _turn(role: str, body: str) -> str:
    return f"<s>{role}\n{body}<e>\n"


def _conversation(n_turns: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    words = ["shalom", "abcdef", "xy", "hello world", "12345", "tool_call{}"]
    s = "<bos>" + _turn("system", "you are a helpful agent " * 30)
    for t in range(n_turns):
        s += _turn("user", rng.choice(words) * rng.randint(1, 5))
        s += _turn("model", rng.choice(words) * rng.randint(1, 4))
    s += "<s>model\n"  # generation prompt
    return s


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE", "1")
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MIN_PREFIX", "8")
    it.reset_for_test()
    yield
    it.reset_for_test()


KW = {"truncation": False, "max_length": None, "add_special_tokens": True}


def _full(tok, text):
    return list(tok(text, **KW)["input_ids"])


# ---------------------------------------------------------------------------
# Identity property test (the load-bearing one)
# ---------------------------------------------------------------------------
def test_fake_naive_concat_would_be_wrong():
    """Sanity: the fake DOES exhibit the cross-boundary merge hazard."""
    tok = FakeTokenizer()
    seg = "abcdefg"  # odd length -> parity-sensitive
    assert _full(tok, seg) != (
        _full(tok, "abc") + list(tok("defg", add_special_tokens=False)["input_ids"])
    )


def test_identity_all_random_splits_fake():
    tok = FakeTokenizer()
    for seed in range(40):
        full_str = _conversation(n_turns=6, seed=seed)
        ref = _full(tok, full_str)
        # seed the cache with many prefixes ending at arbitrary (incl.
        # mid-segment) offsets, then encode the full string incrementally.
        rng = random.Random(seed + 100)
        for _ in range(4):
            cut = rng.randint(1, len(full_str) - 1)
            it.maybe_incremental_encode(tok, full_str[:cut], dict(KW))
        got = it.maybe_incremental_encode(tok, full_str, dict(KW))
        assert got == ref, f"seed={seed}"


def test_identity_growing_conversation_fake():
    """Simulate a real session: each turn extends the previous rendered str."""
    tok = FakeTokenizer()
    prev = ""
    for n in range(1, 12):
        s = _conversation(n_turns=n, seed=7)
        got = it.maybe_incremental_encode(tok, s, dict(KW))
        assert got == _full(tok, s), f"n_turns={n}"
        prev = s
    assert it.get_stats()["hits"] >= 1  # incremental path exercised


def test_high_reuse_on_append_fake():
    """Appending one turn must reuse ~all prior tokens (guards the regression
    where only the <bos> boundary is a seam)."""
    tok = FakeTokenizer()
    base = _conversation(n_turns=8, seed=5)
    it.maybe_incremental_encode(tok, base, dict(KW))
    it.reset_stats_for_test()
    nxt = base + _turn("user", "one more short question here") + "<s>model\n"
    ids = it.maybe_incremental_encode(tok, nxt, dict(KW))
    assert ids == _full(tok, nxt)
    st = it.get_stats()
    full_len = len(ids)
    # reused prefix must be the large majority of the full encode
    assert st["tokens_reused"] >= 0.8 * full_len, st


def test_identity_edited_history_fake():
    """History edited in the middle -> divergence earlier; still identical."""
    tok = FakeTokenizer()
    base = _conversation(n_turns=8, seed=3)
    it.maybe_incremental_encode(tok, base, dict(KW))
    edited = base.replace("shalom", "SHALOM_EDITED", 1)
    got = it.maybe_incremental_encode(tok, edited, dict(KW))
    assert got == _full(tok, edited)


def test_verify_mode_matches(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_VERIFY", "1")
    tok = FakeTokenizer()
    s = _conversation(n_turns=5, seed=1)
    it.maybe_incremental_encode(tok, s, dict(KW))
    s2 = _conversation(n_turns=6, seed=1)
    got = it.maybe_incremental_encode(tok, s2, dict(KW))
    assert got == _full(tok, s2)
    assert it.get_stats()["verify_checks"] >= 1


# ---------------------------------------------------------------------------
# Eligibility / fallthrough
# ---------------------------------------------------------------------------
def test_disabled_returns_none(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE", "0")
    tok = FakeTokenizer()
    assert it.maybe_incremental_encode(tok, "hello", dict(KW)) is None


def test_offsets_requested_falls_through():
    tok = FakeTokenizer()
    kw = {**KW, "return_offsets_mapping": True}
    assert it.maybe_incremental_encode(tok, "hello", kw) is None
    assert it.get_stats()["ineligible"] >= 1


def test_max_length_ceiling_engages_but_over_limit_falls_back():
    """vLLM passes truncation=True + a large max_length ceiling on EVERY
    request; that must NOT disable the incremental path (the M2 bug). Only a
    result that actually exceeds max_length falls back to the full encode."""
    tok = FakeTokenizer()
    s = _conversation(n_turns=6, seed=2)
    ref = _full(tok, s)
    big_ceiling = {"truncation": True, "max_length": 10 ** 9,
                   "add_special_tokens": True}
    got = it.maybe_incremental_encode(tok, s, big_ceiling)
    assert got == ref  # engaged, identical
    # small ceiling below the true length -> fall back (None) so the caller
    # applies the tokenizer's exact truncation.
    small = {"truncation": True, "max_length": 3, "add_special_tokens": True}
    assert it.maybe_incremental_encode(tok, s, small) is None


def test_non_str_falls_through():
    tok = FakeTokenizer()
    assert it.maybe_incremental_encode(tok, [1, 2, 3], dict(KW)) is None


def test_miss_then_hit_counters():
    tok = FakeTokenizer()
    s = _conversation(4, seed=9)
    it.maybe_incremental_encode(tok, s, dict(KW))
    assert it.get_stats()["misses"] == 1
    it.maybe_incremental_encode(tok, s + _turn("user", "more"), dict(KW))
    assert it.get_stats()["hits"] == 1


# ---------------------------------------------------------------------------
# LRU bounds
# ---------------------------------------------------------------------------
def test_lru_entry_bound(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", "4")
    tok = FakeTokenizer()
    for i in range(20):
        it.maybe_incremental_encode(tok, f"<bos>unique-prompt-{i}-body", dict(KW))
    cache = it._get_cache(tok)
    total = sum(len(b) for b in cache._buckets.values())
    assert total <= 4


def test_lru_char_bound(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_CHARS", "500")
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", "10000")
    tok = FakeTokenizer()
    for i in range(50):
        it.maybe_incremental_encode(tok, f"<bos>{'x' * 100}-{i}", dict(KW))
    cache = it._get_cache(tok)
    assert cache._chars <= 500


# ---------------------------------------------------------------------------
# Real Gemma tokenizer identity (on-box; Hebrew + tool JSON)
# ---------------------------------------------------------------------------
_GEMMA_PATH = os.getenv("GEMMA_TOKENIZER_PATH")


@pytest.mark.skipif(not _GEMMA_PATH, reason="GEMMA_TOKENIZER_PATH not set")
def test_identity_real_gemma_hebrew_and_tools():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_GEMMA_PATH)
    assert tok.is_fast

    sys_prompt = ("You are Ofir, a helpful Hebrew-speaking medical assistant. "
                  "אתה עוזר רפואי. " * 200)
    tool_json = ('{"name":"get_weather","arguments":{"city":"תל אביב",'
                 '"units":"metric","days":7}}')
    heb = "שלום, מה שלומך היום? אני צריך עזרה עם התור שלי לרופא."

    def render(n_turns):
        s = "<bos><start_of_turn>user\n" + sys_prompt + "<end_of_turn>\n"
        for t in range(n_turns):
            s += f"<start_of_turn>user\n{heb} {t}<end_of_turn>\n"
            s += (f"<start_of_turn>model\n{tool_json}<end_of_turn>\n")
        s += "<start_of_turn>model\n"
        return s

    KWG = {"truncation": False, "max_length": None, "add_special_tokens": True}

    def full(text):
        return list(tok(text, **KWG)["input_ids"])

    # growing conversation: every turn must be byte-identical
    for n in range(1, 10):
        s = render(n)
        got = it.maybe_incremental_encode(tok, s, dict(KWG))
        assert got == full(s), f"n_turns={n}"

    # random splits (incl. mid-token) of a big prompt
    rng = random.Random(0)
    big = render(9)
    ref = full(big)
    for _ in range(60):
        cut = rng.randint(1, len(big) - 1)
        it.maybe_incremental_encode(tok, big[:cut], dict(KWG))
    assert it.maybe_incremental_encode(tok, big, dict(KWG)) == ref

    assert it.get_stats()["hits"] >= 1
