#!/usr/bin/env python3
"""Additively patch the v5.3.1 image's triton_attn.py + envs.py with the
SMALLQ_GLOBAL route (never overwrite — the image files carry split-1/FLASHHIST).
Usage: python3 m3_patch.py <src_dir> <dst_dir>
  src_dir must contain triton_attn.py and envs.py extracted from the image;
  dispatch_block.py.txt (the exact block from branch commit 2e69f35ab) alongside.
"""
import sys, os

src, dst = sys.argv[1], sys.argv[2]
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(dst, exist_ok=True)

block = open(os.path.join(here, "dispatch_block.py.txt")).read()
ANCHOR = ("        # Flash-fp8 for GLOBAL head-512 prefill+verify (q>1), "
          "gated (default off).")
# The block from the git diff includes the anchor comment + the old first
# gate line at its tail (context reconstruction): the diff's added lines end
# right before the anchor, so block + anchor is the correct order.
ta = open(os.path.join(src, "triton_attn.py")).read()
assert ANCHOR in ta, "anchor comment missing in image triton_attn.py"
assert "SMALLQ_GLOBAL" not in ta, "already patched"
# The diff block itself contains the re-added anchor lines; strip any trailing
# copy of the anchor region from the block to avoid duplication.
if ANCHOR in block:
    block = block[: block.index(ANCHOR)]
if not block.endswith("\n"):
    block += "\n"
ta = ta.replace(ANCHOR, block + "\n" + ANCHOR, 1)
assert ta.count("VLLM_WONDERFUL_SMALLQ_GLOBAL") >= 3
open(os.path.join(dst, "triton_attn.py"), "w").write(ta)

ev = open(os.path.join(src, "envs.py")).read()
assert "SMALLQ_GLOBAL" not in ev, "envs already patched"
a1 = "    VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q: int = 32\n"
assert a1 in ev
ev = ev.replace(a1, a1 + (
    "    VLLM_WONDERFUL_SMALLQ_GLOBAL: bool = False\n"
    "    VLLM_WONDERFUL_SMALLQ_GLOBAL_MIN_Q: int = 32\n"
    "    VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_Q: int = 256\n"
    "    VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL: int = 65536\n"), 1)
a2 = ('    "VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q": lambda: int(\n'
      '        os.getenv("VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q", "32")\n'
      '    ),\n')
assert a2 in ev
ev = ev.replace(a2, a2 + (
    '    "VLLM_WONDERFUL_SMALLQ_GLOBAL": lambda: bool(\n'
    '        int(os.getenv("VLLM_WONDERFUL_SMALLQ_GLOBAL", "0"))\n'
    '    ),\n'
    '    "VLLM_WONDERFUL_SMALLQ_GLOBAL_MIN_Q": lambda: int(\n'
    '        os.getenv("VLLM_WONDERFUL_SMALLQ_GLOBAL_MIN_Q", "32")\n'
    '    ),\n'
    '    "VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_Q": lambda: int(\n'
    '        os.getenv("VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_Q", "256")\n'
    '    ),\n'
    '    "VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL": lambda: int(\n'
    '        os.getenv("VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL", "65536")\n'
    '    ),\n'), 1)
open(os.path.join(dst, "envs.py"), "w").write(ev)

import ast
ast.parse(ta); ast.parse(ev)
print("PATCH OK:", dst)
