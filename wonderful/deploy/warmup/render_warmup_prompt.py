#!/usr/bin/env python
"""Render the production-shaped warmup prefix for the image bake.

Why this exists (itzik-calls diagnostic, 2026-07-13): the baked warmup prefix
only helps if its token prefix matches what production requests ACTUALLY carry
from position 0. Two production realities the v5.2/v5.3 bakes missed:

  1. The app renders per-agent system prompts from DB blocks (prompt_manager
     BuildPrompt) — there is no canonical prompt in the app; the bake must be
     produced from the agent's REAL rendered prompt.
  2. The controller transport APPENDS a languageStickinessDirective to every
     custom-provider system prompt (wonderful-controller
     common/llmflow/realtime/providers/custom/internal/provider.go,
     injectLanguageStickiness: `systemPrompt + "\n\n" + directive`).
     A bake without the directive diverges before the template's
     end-of-turn suffix. (If the tenant sets prompt_based_tools, the tool
     header/specs are appended AFTER the directive — also end-appended, so
     the position-0 prefix up to the directive still matches.)

Input : raw system prompt AS THE MODEL SEES IT — i.e. BuildPrompt output +
        "\n\n" + languageStickinessDirective (clalit-ofir-agent-raw.txt here
        already has the directive appended, byte-verified against the Go
        constant).
Output: chat-template-rendered system portion (literal <bos> kept — this
        tokenizer adds NO bos on plain encode, so the completions path gets
        token 2 from the literal marker), for /opt/wonderful/warmup-prompt.txt.

Also prints the measured common-token-prefix fraction against a production-
shaped chat request (system + user turn, add_generation_prompt=True) so the
bake is adopted on evidence, not hope. Run inside the image (CPU is fine):

  python render_warmup_prompt.py /models/gemma4-fp8 \
      clalit-ofir-agent-raw.txt warmup-prompt.txt
"""
import json
import sys

from transformers import AutoTokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/models/gemma4-fp8"
SP_FILE = sys.argv[2] if len(sys.argv) > 2 else "clalit-ofir-agent-raw.txt"
OUT = sys.argv[3] if len(sys.argv) > 3 else "warmup-prompt.txt"

tok = AutoTokenizer.from_pretrained(MODEL)
sp = open(SP_FILE, encoding="utf-8").read()


def to_ids(x):
    if hasattr(x, "input_ids") or isinstance(x, dict):
        x = x["input_ids"] if isinstance(x, dict) else x.input_ids
    if x and isinstance(x[0], (list, tuple)):
        x = x[0]
    return list(x)


def common_prefix(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# Production-shaped request: system (incl. directive) + a user turn.
ids_chat = to_ids(tok.apply_chat_template(
    [{"role": "system", "content": sp},
     {"role": "user", "content": "sample user turn"}],
    tokenize=True, add_generation_prompt=True))

rendered = tok.apply_chat_template([{"role": "system", "content": sp}],
                                   tokenize=False, add_generation_prompt=False)
ids_bake = to_ids(tok(rendered, add_special_tokens=True).input_ids)

n = common_prefix(ids_bake, ids_chat)
report = {
    "chat_prefix_tokens": len(ids_chat),
    "bake_tokens": len(ids_bake),
    "common_prefix_tokens": n,
    "common_prefix_pct": round(100.0 * n / len(ids_chat), 2),
}
print(json.dumps(report))
assert n >= 0.99 * len(ids_bake), (
    "bake diverges from the production-shaped request before its own end — "
    "the rendered form is wrong for this tokenizer/template: %r" % report)
with open(OUT, "w", encoding="utf-8") as f:
    f.write(rendered)
print("WROTE", OUT)
