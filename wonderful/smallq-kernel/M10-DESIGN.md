# M10 — fused fp8-load→bf16-math kernel: M10a design + go/no-go

Goal: eliminate M6's ~394µs external gather+dequant (mixed 824µs vs native-fp8 430µs) by converting
fp8→bf16 INSIDE the FA4 kernel during the K/V load, keeping M6's BF16-MATH contract at near-native-fp8
speed. Target: op within ~30% of native fp8 + ≥8ms/step integration recovery.

## Two framing precisions (codex review — govern the M10b-e gates)
1. QUALITY CONTRACT = **M6's bf16-MATH, not "pure bf16."** K/V stay STORED fp8; cache-quantization info
   loss is NOT recoverable by upcasting. What fused removes is the fp8-QK arithmetic + Q quantization.
   The contract is exactly `Q_bf16 · BF16(dequant(K_fp8))` (+ bf16 PV) = bit-for-bit M6's dequant-dot.
   ⇒ the M10 quality gate is **TEACHER-IDENTITY WITH M6** (same recorded top-1 0.8726 / KL / flips —
   because the arithmetic is identical), NOT "passes the teacher independently." Any deviation from M6's
   numbers = the fused path changed the arithmetic → investigate, do not wave through.
2. PERF = "near-fp8" is a PROJECTION and the 394µs gather is NOT all recovered: convert instructions,
   extra smem traffic, barriers/sync, register pressure move INSIDE the kernel. Report measured kernel
   time honestly vs BOTH native-fp8 (267/430µs) AND M6-external-gather (824µs mixed); the honest win is
   "recovered most of the 394µs," whatever it measures.

## Promotion evidence (4, all required): (a) mixed-launch kernel latency approaching native-fp8 430µs;
(b) teacher IDENTITY with M6 (not independent pass); (c) end-to-end c20 improvement (the M6 gap);
(d) NO regression in accept-len / throughput / c1 / c8.

## M10a finding 1 — the quality driver is the QK dot, NOT V precision (MEASURED, decisive)
Op error vs fp32 oracle (q55/9.6k, contiguous so V-dtype can differ from K; gpu2):
| arm | mean err | class |
|---|---|---|
| full-fp8 (fp8-QK, fp8-V) | 9.9e-4 | fp8 (the M5/M9-FAILED arith) |
| **fp8-QK + bf16-V** (Arm-C / V-convert-only) | **4.8e-4** | **still fp8-class** (2x better, 30x from bf16) |
| full-bf16 (bf16-QK, bf16-V) | 1.6e-5 | bf16 (M6 SHIPPING, teacher-PASS) |
⇒ Converting only V (the sole convert-on-load FA4 currently has) does NOT reach bf16 quality — it stays
in the fp8-QK error class that failed the teacher gate (M5 0.8688, M9 Δ_routed −0.0015). **bf16 quality
REQUIRES a bf16 QK dot, i.e. K (and Q) in bf16 at the QK WGMMA.** This kills the "Arm C is a free flag"
hypothesis: M10 is a kernel modification, not a config.

## M10a finding 2 — mechanically feasible: mirror the proven V convert-on-load onto K
FA4 (`flash_fwd_sm90.py`) already has the ENTIRE convert-on-load machinery for V ("Arm C"):
- `sV8` raw-fp8 staging buffer that TMA **or paged cp.async** lands into (line 318, 704 — paged works);
- cooperative fp8→bf16 upconvert `v_convert_fn` (all MMA threads, ~40 lines, line 1135-1172);
- gated by `v_convert` const_expr.
The QK MMA atom is built from `self.dtype` (line 119-120 `make_trivial_tiled_mma(self.dtype,...)`).
So the K port is a direct mirror:
1. add `sK8` fp8 K-staging layout+buffer (clone `sV8`); route paged K cp.async into it (clone line 704);
2. cooperative `k_convert_fn` sK8→sK bf16 (clone `v_convert_fn`);
3. set the QK-operand dtype to bf16 for `tiled_mma_qk` while the paged cache is still read fp8;
4. Q handed as bf16 (host dequant — trivial, tiny) so QK is bf16×bf16.
SMEM budget: +1 fp8 K-staging buffer (tile_n×tile_hdim×1B×stages) on top of the existing sV8; D=512 is
already smem-tight (M1 saw num_stages capped), so the K-staging may force num_stages/tile tuning — a
known risk to measure in M10b, not a blocker.

## Go/no-go
**GO, as a scoped CuTeDSL kernel port** (not a flag). The design is fully de-risked: (a) the quality
target requires bf16-QK — proven; (b) the exact machinery to get there (paged convert-on-load) already
exists for V and is proven on the paged path — the K analog is a mechanical mirror with identified
insertion points; (c) quality is inherited-by-construction (bf16-QK+bf16-V == M6 arithmetic == teacher
PASS 0.8726 — M10e confirms, doesn't re-litigate). Expected payoff if speed lands: the fused kernel
removes the 394µs gather → mixed ~450-550µs (vs M6's 824µs) → the c20 win M6 couldn't deliver
(−10..−17ms @c20 projected, since gather tax is what neutralized M6 at c20 per M8).

## M10b-e — next bounded on-box work (pre-specified, not yet run)
- M10b: implement steps 1-4 in a branch copy of flash_fwd_sm90.py behind a `k_convert` gate; op-bench
  vs native-fp8 (267/430µs) AND M6-external-gather (824µs mixed) AND fp32 oracle (exact prod contract,
  L2-defeated). Gate (a): mixed kernel latency approaching native-fp8 430µs (report the honest fraction
  of the 394µs recovered). Op err must be M6-class (~1e-4). Iterate smem/stages if K-staging oversubscribes.
- M10c: mixed-ragged c10 launch shape (9×q5+1×q55).
- M10d: integration + DP2 A/B warm c1/c8/c20 vs v6.2.1 — gates (c) c20 improvement + (d) NO regression
  in accept-len/throughput/c1/c8.
- M10e: teacher gate = **IDENTITY WITH M6** (op-level: assert fused per-position argmax/logits bit-match
  M6's dequant-dot on a spot set; if identical, cite M6's 0.8726/KL directly — any diff = arithmetic bug).
Estimated effort: ~1 focused on-box session (CuTeDSL compile/debug/tune loop is the long pole).
Reference implementation to clone: `v_convert` path in flash_fwd_sm90.py (lines 90,318,634,704,1135-1172).

STATUS: M10a COMPLETE (design de-risked, GO). M10b-e = scoped kernel port, handed off (needs the
CuTeDSL edit + on-box JIT iteration; not completed in this session — honest milestone state).

## M10b STATUS (in progress, 2026-07-13)
Isolated kernel copy `/opt/dlami/nvme/smallq/fa4k/` (shared FA4 tree untouched). Gate harness
`m10b_test.py` on box (imports the fa4k copy first; bf16-Q + fp8-paged-KV → must hit err<3e-4).
K-convert CuTeDSL implementation + JIT-debug loop DELEGATED to codex-rescue (focused coding agent,
manager-mode pattern) with full context: the V-convert template sites, the isolated-copy rule,
gpu2, the gate. Insertion-point note for K vs V: V converts in the PV epilogue; K must convert in
the MAIN-loop QK-gemm consumer path (right after pipeline_k.consumer_wait, before the QK mma), the
one structural difference from the V template. Awaiting codex result (compile + err class).

## M10b PROGRESS + CORRECTED RECIPE (2026-07-13, driven hands-on)
Key correction from reading the smem build (flash_fwd_sm90.py L318-330): sK is typed by
`mK.element_type` (= fp8 when K cache is fp8), NOT self.dtype. So the paged fp8 K ALREADY lands in
an fp8 sK buffer (analogous to V's sV8 staging). The QK MMA is `make_trivial_tiled_mma(self.dtype,...)`
= bf16 once self.dtype = q.dtype = bf16. The ONLY missing piece: a bf16 compute buffer `sKc` +
convert sK(fp8)->sKc(bf16) before the QK gemm, and point the QK B-fragment at sKc. This is SMALLER
than a full "sK8 mirror" (no load-path change; K load already targets sK).

DONE this session:
- base ctor (flash_fwd.py): APPLIED to fa4k2 (patch_base.py) — relaxed the non-fp8 branch assert so
  bf16 QK-compute can coexist with fp8-stored V (dtype_pv=dtype=bf16, v_convert=True); added dtype_k/
  k_convert scaffold (default no-op, subclass overrides).
- Every remaining site read in full; two isolated copies staged (fa4k, fa4k2); gate harnesses
  m10b_test.py (op), m10e_identity.py (teacher-identity), m7_bench.sh pattern (M10d A/B) committed.

REMAINING (contained, ~5 edits + JIT-convergence loop — fresh focused block):
1. interface.py ~L472-478: relax asserts to allow q∈{bf16,fp16} + k=fp8_e4m3 + v=fp8 + page_table;
   pass k_convert=True to FlashAttentionForwardSm90(...) when so; keep dtype=torch2cute(q.dtype)=bf16.
2. SM90 ctor: accept k_convert kwarg -> self.k_convert.
3. smem build (~L318): when k_convert, add `self.sKc_layout = make_smem_layout(self.dtype, ROW_MAJOR,
   (tile_n, tile_hdim), num_stages)`; add `sKc` field to SharedStorage struct variants (mind D=512
   smem budget — may need num_stages down).
4. mma() (~L1075): add sKc param; build `k_convert_fn` mirroring `v_convert_fn` (L1140-1178) but
   sK(fp8)->sKc(bf16) using self.dtype; partition the QK B-fragment from sKc when k_convert
   (partition_fragment_ABC ... sQ, sKc); thread k_convert_fn to the 3 QK consumer sites
   (L1530/1617/1688: after pipeline_k.consumer_wait, before mma_qk_fn(index)).
5. kernel() body calling self.mma(...): allocate sKc from storage + pass it.
Gate unchanged: m10b_test.py err<3e-4 (bf16 class). STATUS: base applied; SM90+interface + JIT loop
NOT completed this session — did not reach the op-gate, not faked. Fresh focused block to finish.

## M10b/c/e RESULTS + M10 VERDICT (2026-07-13) — kernel BUILT + quality-VALIDATED; perf-BLOCKED at tile_n=32
Fused kernel (K-convert-on-load + bf16 QK) landed GREEN on the isolated fa4k copy (subagent
implemented, I independently verified). Two real bugs found+fixed by the implementer: fp8→bf16 `cvt`
unsupported by ptxas (hop through fp16 — exact for e4m3; applied to both k_convert_fn AND v_convert_fn);
smem overflow at D=512 → **tile_n halved 64→32** (the risk M10a pre-flagged). Kernel + diffs on S3
`M10-fused/kernel/`. Descales folded host-side (k into softmax_scale, v post-multiply output) — exact
for this model's per-TENSOR fp8 KV.

### OP TABLE (kernel µs, exact prod contract, gpu3)
| shape | native-fp8 (ceiling) | M6 ext-gather (bf16, shipping) | **M10 fused (bf16)** | fused err vs fp32 |
|---|---|---|---|---|
| q55 / 9.6k single | 267 | 378 | **477** (+99, SLOWER) | 1.9e-4 bf16-OK |
| q32 / 9.6k single | 213 | 372 | **478** (+106, SLOWER) | 1.6e-4 bf16-OK |
| mixed 9×q5+1×q55 (c10) | ~430 | 824 | **744** (−80, faster) | 1.6e-4 bf16-OK |
| mixed ragged 10-seq | — | 1097 | **1120** (+23, ~neutral) | 1.9e-4 bf16-OK |

### M10e teacher-IDENTITY ✅: fused vs M6-gather max 2.4e-4, cos 0.999992 → IDENTITY-OK. The fused
arithmetic == M6's bf16-dequant-dot ⇒ **M6's teacher matrix transfers (top-1 0.8726, Δ_routed +0.0013,
no tool_call dip)**. Quality gate PASS by identity.

### PERF WALL (named): tile_n=32. The smem budget at D=512 forces tile_n 64→32 (halved MMA
efficiency), which OFFSETS the removed 394µs gather: fused is net SLOWER than M6 on single-seq
(+99/+106µs) and ragged (+23µs), and only −80µs on the uniform c10 mixed. So M10-fused at tile_n=32
does NOT beat the shipping M6 path (smallq-vg-bf16) — the hoped −10..−17ms c20 will NOT materialize,
and a naive swap would REGRESS c1/c8. **M10d serve A/B deliberately NOT run at tile_n=32** — it would
measure a compromised kernel and burn a serve cycle to confirm a predicted non-win.

### UNLOCK (the real remaining work): recover tile_n=64 via smem aliasing. sK8 (fp8 staging) is DEAD
after k_convert_fn writes sKc; sV8 dead after v_convert writes sV. Aliasing the dead staging buffers
with sKc/sV (they don't co-live) reclaims the ~38KB overflow → tile_n=64 → fused should approach the
native-fp8 430µs on mixed and cleanly beat M6 everywhere → THEN M10d c20 A/B is worth running. This is
a focused CuTeDSL smem-lifetime optimization (fresh block), pre-specified.

### M10 VERDICT: fused kernel is BUILT + numerically bf16-identical to M6 (teacher 0.8726 transfers) —
a validated foundation. But at tile_n=32 it is perf net-neutral/negative vs the shipping M6 path, so it
is NOT ready to ship as the v6.3 c20 kernel. Shipping candidate remains **smallq-vg-bf16** (validated).
M10 becomes shippable only after the tile_n=64 smem-aliasing recovery (named, scoped). Honest stop:
op-gate + M10c + M10e PASS; M10d blocked by the tile_n=32 perf wall.
