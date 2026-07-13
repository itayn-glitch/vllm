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
