# SPDX-License-Identifier: Apache-2.0
"""Unit + identity property tests for incremental/session-cached tokenization.

Two fake tokenizers model the real contract:
- FakeTokenizer: whitespace is a HARD token split (metaspace-like); a boundary
  right after whitespace is safe, mid-word pair-merges are hazardous.
- AdversarialWSTokenizer: NO usable special tokens except <bos>, and merges span
  every non-whitespace boundary — so the ONLY safe seams are whitespace-preceded.
  This is the load-bearing WHITESPACE-seam adversary the review asked for.

A real-Gemma identity test runs on-box when GEMMA_TOKENIZER_PATH is set.
"""

from __future__ import annotations

import os
import random

import pytest

from vllm.renderers import incr_tokenize as it

_SPECIALS = {"<bos>": 1, "<s>": 2, "<e>": 3}


class FakeTokenizer:
    is_fast = True
    all_special_ids = list(_SPECIALS.values())
    added_tokens_decoder: dict = {}

    def _piece_id(self, piece: str) -> int:
        return 1000 + (hash(piece) % 100000)

    def _encode_segment(self, seg: str, start: int):
        # whitespace = hard 1-char token; non-ws run pair-merged.
        ids, offs, i, n = [], [], 0, len(seg)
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
                    piece = seg[k : min(k + 2, j)]  # never cross the run end
                    ids.append(self._piece_id(piece))
                    offs.append((start + k, start + k + len(piece)))
                    k += 2
                i = j
        return ids, offs

    def __call__(self, text, add_special_tokens=True,
                 return_offsets_mapping=False, truncation=False,
                 max_length=None, **kw):
        # add_special_tokens no-op for the base fake (matches Gemma plain encode)
        ids, offs, i, n = [], [], 0, len(text)
        while i < n:
            m = None
            for surf, sid in _SPECIALS.items():
                if text.startswith(surf, i):
                    m = (surf, sid)
                    break
            if m is not None:
                ids.append(m[1])
                offs.append((i, i + len(m[0])))
                i += len(m[0])
            else:
                j = i
                while j < n and not any(text.startswith(s, j) for s in _SPECIALS):
                    j += 1
                a, b = self._encode_segment(text[i:j], i)
                ids += a
                offs += b
                i = j
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


class AdversarialWSTokenizer:
    """Only <bos> is special. Non-<bos> text is pair-merged and a boundary is
    safe ONLY immediately after a whitespace char (which resets pairing); a
    mid-run cut changes tokens. add_special_tokens=True prepends a BOS id to
    exercise the cache-identity contract."""
    is_fast = True
    all_special_ids = [1]
    added_tokens_decoder: dict = {}
    BOS = 9

    def _pid(self, piece):
        return 2000 + (hash(piece) % 100000)

    def __call__(self, text, add_special_tokens=True,
                 return_offsets_mapping=False, truncation=False,
                 max_length=None, **kw):
        ids, offs = [], []
        if add_special_tokens:
            ids.append(self.BOS)
            offs.append((0, 0))
        i, n = 0, len(text)
        while i < n:
            if text.startswith("<bos>", i):
                ids.append(1)
                offs.append((i, i + 5))
                i += 5
            else:
                j = i
                while j < n and not text.startswith("<bos>", j):
                    j += 1
                seg = text[i:j]
                k = 0
                while k < len(seg):
                    if seg[k].isspace():
                        ids.append(self._pid(seg[k]))
                        offs.append((i + k, i + k + 1))
                        k += 1
                    else:
                        run_end = k
                        while run_end < len(seg) and not seg[run_end].isspace():
                            run_end += 1
                        p = k
                        while p < run_end:
                            piece = seg[p:min(p + 2, run_end)]  # cap at run end
                            ids.append(self._pid(piece))
                            offs.append((i + p, i + p + len(piece)))
                            p += 2
                        k = run_end
                i = j
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


def _turn(role, body):
    return f"<s>{role}\n{body}<e>\n"


def _conversation(n_turns, seed=0):
    rng = random.Random(seed)
    words = ["shalom", "abcdef", "xy", "hello world", "12345", "tool_call{}"]
    s = "<bos>" + _turn("system", "you are a helpful agent " * 30)
    for _ in range(n_turns):
        s += _turn("user", rng.choice(words) * rng.randint(1, 5))
        s += _turn("model", rng.choice(words) * rng.randint(1, 4))
    return s + "<s>model\n"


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


# --------------------------- identity ---------------------------
def test_fake_naive_concat_would_be_wrong():
    tok = FakeTokenizer()
    seg = "abcdefg"
    assert _full(tok, seg) != (
        _full(tok, "abc") + list(tok("defg", add_special_tokens=False)["input_ids"])
    )


def test_identity_all_random_splits_fake():
    tok = FakeTokenizer()
    for seed in range(40):
        it.reset_for_test()
        full_str = _conversation(6, seed)
        ref = _full(tok, full_str)
        rng = random.Random(seed + 100)
        for _ in range(4):
            cut = rng.randint(1, len(full_str) - 1)
            it.maybe_incremental_encode(tok, full_str[:cut], dict(KW))
        assert it.maybe_incremental_encode(tok, full_str, dict(KW)) == ref


def test_identity_growing_conversation_fake():
    tok = FakeTokenizer()
    for n in range(1, 12):
        s = _conversation(n, 7)
        assert it.maybe_incremental_encode(tok, s, dict(KW)) == _full(tok, s)
    assert it.get_stats()["hits"] >= 1


def test_high_reuse_on_append_fake():
    tok = FakeTokenizer()
    base = _conversation(8, 5)
    it.maybe_incremental_encode(tok, base, dict(KW))
    it.reset_stats_for_test()
    nxt = base + _turn("user", "one more short question here") + "<s>model\n"
    ids = it.maybe_incremental_encode(tok, nxt, dict(KW))
    assert ids == _full(tok, nxt)
    st = it.get_stats()
    assert st["tokens_reused"] >= 0.8 * len(ids), st


def test_identity_edited_history_fake():
    tok = FakeTokenizer()
    base = _conversation(8, 3)
    it.maybe_incremental_encode(tok, base, dict(KW))
    edited = base.replace("shalom", "SHALOM_EDITED", 1)
    assert it.maybe_incremental_encode(tok, edited, dict(KW)) == _full(tok, edited)


# --------------- ADVERSARIAL whitespace-seam (load-bearing) -------------
def _ws_convo(n, seed=0):
    rng = random.Random(seed)
    frags = ["quickbrownfox", "hello there friend", "abcdefghijk",
             "shalom olam", "tool args here", "1234567890"]
    s = "<bos>system preamble that is reasonably long and shared across turns\n"
    s += "more shared system context line two here\n"
    for _ in range(n):
        s += "user " + rng.choice(frags) * rng.randint(1, 4) + "\n"
        s += "model " + rng.choice(frags) * rng.randint(1, 3) + "\n"
    return s + "model\n"


def test_adversarial_whitespace_seam_identity():
    tok = AdversarialWSTokenizer()
    kw = {"truncation": False, "max_length": None, "add_special_tokens": True}
    # sanity: merges across non-ws boundaries (naive concat wrong)
    assert list(tok("abcdefg", add_special_tokens=False)["input_ids"]) != (
        list(tok("abc", add_special_tokens=False)["input_ids"])
        + list(tok("defg", add_special_tokens=False)["input_ids"])
    )
    for n in range(1, 12):
        s = _ws_convo(n, 11)
        assert it.maybe_incremental_encode(tok, s, dict(kw)) == list(
            tok(s, **kw)["input_ids"]), f"n={n}"
    for seed in range(20):
        it.reset_for_test()
        s = _ws_convo(7, seed)
        ref = list(tok(s, **kw)["input_ids"])
        rng = random.Random(seed + 1)
        for _ in range(3):
            it.maybe_incremental_encode(tok, s[: rng.randint(1, len(s) - 1)], dict(kw))
        assert it.maybe_incremental_encode(tok, s, dict(kw)) == ref
    assert it.get_stats()["hits"] >= 1


# --------------------------- cache identity (contract) ---------------------------
def test_cache_identity_add_special_tokens_namespaced():
    """An entry made with add_special_tokens=True must NOT be reused for a
    request with add_special_tokens=False (different token stream)."""
    tok = AdversarialWSTokenizer()
    s = _ws_convo(5, 2)
    kw_true = {"add_special_tokens": True, "truncation": False, "max_length": None}
    kw_false = {"add_special_tokens": False, "truncation": False, "max_length": None}
    it.maybe_incremental_encode(tok, s, dict(kw_true))
    got_false = it.maybe_incremental_encode(tok, s, dict(kw_false))
    assert got_false == list(tok(s, **kw_false)["input_ids"])  # no BOS
    assert it.maybe_incremental_encode(tok, s, dict(kw_true)) == list(
        tok(s, **kw_true)["input_ids"])  # BOS present


# --------------------------- verify mode ---------------------------
def test_verify_mode_matches(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_VERIFY", "1")
    tok = FakeTokenizer()
    it.maybe_incremental_encode(tok, _conversation(5, 1), dict(KW))
    s2 = _conversation(6, 1)
    assert it.maybe_incremental_encode(tok, s2, dict(KW)) == _full(tok, s2)
    assert it.get_stats()["verify_checks"] >= 1
    assert it.get_stats()["verify_mismatches"] == 0


def test_verify_mismatch_not_cached(monkeypatch):
    """A deliberately buggy encoder whose incremental result differs must NOT
    poison the cache under VERIFY: returns the correct ref, inserts nothing."""
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_VERIFY", "1")

    class Poison(FakeTokenizer):
        """Corrupts ONLY the incremental suffix path (add_special_tokens=False)
        with a bogus extra token, so incremental != full and verify must catch
        it and refuse to cache."""
        def __call__(self, text, add_special_tokens=True,
                     return_offsets_mapping=False, **kw):
            out = super().__call__(
                text, add_special_tokens=add_special_tokens,
                return_offsets_mapping=return_offsets_mapping, **kw)
            if not add_special_tokens:
                out = dict(out)
                out["input_ids"] = list(out["input_ids"]) + [999999]
                if return_offsets_mapping:
                    out["offset_mapping"] = list(out["offset_mapping"]) + [
                        (len(text), len(text))]
            return out

    ptok = Poison()
    base = _conversation(4, 1)
    it.maybe_incremental_encode(ptok, base, dict(KW))  # MISS: clean (True path)
    nxt = base + _turn("user", "another") + "<s>model\n"
    got = it.maybe_incremental_encode(ptok, nxt, dict(KW))  # HIT: suffix corrupted
    ref = list(ptok(nxt, **KW)["input_ids"])  # full clean (True path)
    assert got == ref  # correct result returned despite internal mismatch
    assert it.get_stats()["verify_mismatches"] >= 1  # mismatch was caught
    got2 = it.maybe_incremental_encode(ptok, nxt, dict(KW))
    assert got2 == ref  # still correct; bad entry never cached


# --------------------------- LRU + bounds ---------------------------
def test_true_lru_refresh_on_lookup(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", "3")
    tok = FakeTokenizer()
    convs = [_conversation(4, s) for s in range(3)]
    for c in convs:
        it.maybe_incremental_encode(tok, c, dict(KW))
    it.maybe_incremental_encode(tok, convs[0], dict(KW))  # refresh conv0
    it.maybe_incremental_encode(tok, _conversation(4, 99), dict(KW))  # evict oldest
    assert it.debug_cache_state(tok)["entries"] <= 3
    it.reset_stats_for_test()
    it.maybe_incremental_encode(
        tok, convs[0] + _turn("user", "q") + "<s>model\n", dict(KW))
    assert it.get_stats()["hits"] >= 1  # conv0 survived (was refreshed)


def test_entry_bound(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", "4")
    tok = FakeTokenizer()
    for i in range(30):
        it.maybe_incremental_encode(tok, f"<bos>unique-{i}-body text\n", dict(KW))
    assert it.debug_cache_state(tok)["entries"] <= 4


def test_byte_bound(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_BYTES", "3000")
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", "100000")
    tok = FakeTokenizer()
    for i in range(60):
        it.maybe_incremental_encode(tok, f"<bos>{'x' * 200} pad {i}\n", dict(KW))
    assert it.debug_cache_state(tok)["bytes"] <= 3000


def test_index_shrinks_on_eviction(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE_MAX_ENTRIES", "5")
    tok = FakeTokenizer()
    for i in range(50):
        it.maybe_incremental_encode(tok, _conversation(3, i), dict(KW))
    st = it.debug_cache_state(tok)
    assert st["entries"] <= 5
    assert st["index"] <= 5 * 64 + 10  # evicted checkpoints removed


# --------------------------- eligibility ---------------------------
def test_disabled_returns_none(monkeypatch):
    monkeypatch.setenv("VLLM_WONDERFUL_INCR_TOKENIZE", "0")
    assert it.maybe_incremental_encode(FakeTokenizer(), "hello", dict(KW)) is None


def test_offsets_requested_falls_through():
    assert it.maybe_incremental_encode(
        FakeTokenizer(), "hi", {**KW, "return_offsets_mapping": True}) is None


def test_max_length_ceiling_engages_but_over_limit_falls_back():
    tok = FakeTokenizer()
    s = _conversation(6, 2)
    ref = _full(tok, s)
    big = {"truncation": True, "max_length": 10 ** 9, "add_special_tokens": True}
    assert it.maybe_incremental_encode(tok, s, big) == ref
    small = {"truncation": True, "max_length": 3, "add_special_tokens": True}
    assert it.maybe_incremental_encode(tok, s, small) is None


def test_non_str_falls_through():
    assert it.maybe_incremental_encode(FakeTokenizer(), [1, 2, 3], dict(KW)) is None


def test_miss_then_hit_counters():
    tok = FakeTokenizer()
    s = _conversation(4, 9)
    it.maybe_incremental_encode(tok, s, dict(KW))
    assert it.get_stats()["misses"] == 1
    it.maybe_incremental_encode(tok, s + _turn("user", "more") + "<s>model\n", dict(KW))
    assert it.get_stats()["hits"] == 1


# --------------------------- real Gemma (on-box) ---------------------------
_GEMMA_PATH = os.getenv("GEMMA_TOKENIZER_PATH")


@pytest.mark.skipif(not _GEMMA_PATH, reason="GEMMA_TOKENIZER_PATH not set")
def test_identity_real_gemma_hebrew_and_tools():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(_GEMMA_PATH)
    assert tok.is_fast
    sysp = ("You are Ofir, a helpful Hebrew-speaking medical assistant. "
            "אתה עוזר רפואי. " * 200)
    tj = ('{"name":"get_weather","arguments":{"city":"תל אביב","units":"metric"}}')
    heb = "שלום, מה שלומך היום? אני צריך עזרה עם התור שלי לרופא."

    def render(n):
        s = "<bos><start_of_turn>user\n" + sysp + "<end_of_turn>\n"
        for t in range(n):
            s += f"<start_of_turn>user\n{heb} {t}<end_of_turn>\n"
            s += f"<start_of_turn>model\n{tj}<end_of_turn>\n"
        return s + "<start_of_turn>model\n"

    KWG = {"truncation": False, "max_length": None, "add_special_tokens": True}

    def full(text):
        return list(tok(text, **KWG)["input_ids"])

    for n in range(1, 10):
        s = render(n)
        assert it.maybe_incremental_encode(tok, s, dict(KWG)) == full(s), n
    rng = random.Random(0)
    big = render(9)
    ref = full(big)
    for _ in range(60):
        it.maybe_incremental_encode(tok, big[: rng.randint(1, len(big) - 1)], dict(KWG))
    assert it.maybe_incremental_encode(tok, big, dict(KWG)) == ref
    assert it.get_stats()["hits"] >= 1
