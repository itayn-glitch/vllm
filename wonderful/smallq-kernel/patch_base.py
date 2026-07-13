#!/usr/bin/env python3
"""M10b patch 1/3: base ctor (flash_fwd.py) — allow bf16 QK-compute with fp8-stored
K/V (the hybrid "Arm D": bf16 QK + convert-on-load K and V). Relaxes the non-fp8
branch that currently asserts dtype_v==dtype, and derives k_convert."""
import re
F = "/opt/dlami/nvme/smallq/fa4k2/flash_attn/cute/flash_fwd.py"
s = open(F).read()

old = '''        else:
            assert self.dtype_v == dtype, "non-fp8 kernels require V dtype == Q/K dtype"
            self.dtype_pv = dtype
        # Arm C: V stored fp8 in HBM, computed in fp16 -> convert-on-load in the consumer
        self.v_convert = self.dtype_pv != self.dtype_v'''
new = '''        else:
            # fa4hybrid Arm D (M10 fused): bf16 QK-compute with fp8-stored K/V.
            # V (and K, see dtype_k below) may be fp8 in HBM but computed in dtype (bf16).
            if self.dtype_v == cutlass.Float8E4M3FN:
                self.dtype_pv = dtype
            else:
                assert self.dtype_v == dtype, "non-fp8 kernels require V dtype == Q/K dtype"
                self.dtype_pv = dtype
        # Arm C: V stored fp8 in HBM, computed in fp16/bf16 -> convert-on-load in the consumer
        self.v_convert = self.dtype_pv != self.dtype_v
        # Arm D (M10): K stored fp8 in HBM, computed in dtype (bf16) -> convert-on-load
        # before the QK gemm. dtype_k defaults to dtype (no convert) unless the subclass
        # sets it (SM90 fused path sets self.dtype_k = Float8E4M3FN + self.k_convert).
        if not hasattr(self, "dtype_k"):
            self.dtype_k = self.dtype
        self.k_convert = self.dtype_k != self.dtype'''
assert s.count(old) == 1, "base anchor not unique/found"
s = s.replace(old, new)
open(F, "w").write(s)
import ast; ast.parse(s)
print("patch_base OK")
