# smallq-flash-global lane — RESULTS

Lane: dedicated small-q (q∈[32,256)) global-attention prefill kernel for the M7 head-512 shape.
Box i-0bbef6150843abae0, gpu4+gpu5 (owner=smallq). Branch `opt/smallq-flash-global` (base act2m7-promoted d0efef9).
Target (DECOMP): replace the incumbent M7 flash-global fire (~1113µs @ q≈55 / 9.6k fp8 paged KV, head-512)
with a 100-200µs/fire small-q kernel → ~10-12ms/mixed-step → ~20-28ms warm TTFS p50 @c20.

## M0 — baseline microbench repro ✅ DONE (2026-07-13)
Exact production contract (m7bench harness, py-baseline = bitwise-validated-vs-deployed M7 .so),
gpu4, torch 2.11.0+cu130, H100. Confirms the DECOMP target within noise and establishes the op-level baseline my kernel must beat.

| shape (q/ctx/b/splits) | p50 µs | min µs | eff KV BW | DECOMP target | match |
|---|---|---|---|---|---|
| **q55 / 9600 / 1 / sp1** | **1111.9** | 1109.8 | 35 GB/s | ~1113 | ✅ |
| q55 / 9600 / 1 / sp2 | 1426.4 | 1344 | 28 | 1.35-1.45ms | ✅ (split path WORSE) |
| q55 / 9600 / 1 / sp4 | 1422.8 | 1352 | 28 | " | ✅ |
| q55 / 9600 / 1 / sp8 | 1430.6 | 1343 | 27 | " | ✅ |
| q55 / 9600 / 1 / sp16 | 1421.2 | 1347 | 28 | " | ✅ |
| q55 / 9600 / 1 / sp32 | 1424.4 | 1346 | 28 | " | ✅ |
| q32 / 9600 / 1 / sp1 | 1122.4 | 1116 | 35 | flat in q | ✅ |
| q64 / 9600 / 1 / sp1 | 1113.7 | 1112 | 35 | " | ✅ |
| q96 / 9600 / 1 / sp1 | 1117.9 | 1116 | 35 | " | ✅ |
| q160 / 9600 / 1 / sp1 | 1109.9 | 1108 | 35 | " | ✅ |
| q256 / 9600 / 1 / sp1 | 1108.2 | 1106 | 35 | " | ✅ |
| q55 / 4096 / 1 / sp1 | 497.7 | 493 | 34 | linear in ctx | ✅ |
| q55 / 16384 / 1 / sp1 | 1875.6 | 1872 | 36 | linear | ✅ |
| q55 / 24576 / 1 / sp1 | 2792.2 | 2789 | 36 | linear | ✅ |
| **q55 / 9600 / 4 / sp1** | **1115.0** | 1113 | **141 GB/s** | — (NEW) | — |

### Findings
- **Baseline confirmed:** incumbent M7 flash-global is 1111.9µs at the exact production shape
  (q55/9.6k/split1/head-512/fp8-per-tensor-KV/page-16). This is the number to beat; the lane
  goal of 100-200µs/fire = **5.6-11x op-level speedup**.
- **Latency-bound, not BW-bound (re-confirmed):** 35 GB/s effective = ~1% of H100 HBM peak
  (~3.35 TB/s). Runtime flat in q (32→256 identical), linear in ctx (per-page K-loop cost).
  Incumbent's own split path is a dead end (all of sp2-32 = +28% flat tax, confirming M2/DECOMP).
- **NEW — the occupancy hole is quantified: b4 (4 seqs × q55) = 1115µs, IDENTICAL wallclock to b1
  (1 seq × q55).** 4× the KV bytes (39→157 MB) at 4× effective BW (35→141 GB/s) in the SAME time.
  ⇒ at b1 (the c1/warm suffix-prefill case) the machine is grossly under-occupied: the persistent
  scheduler has only ~16 work-tiles (q_tiles × 4 kv-heads, PackGQA), leaving ~116/132 SMs idle,
  each busy CTA grinding the full ~600-page sequential K-loop. The design lever is now measured, not
  just argued: **split a single seq's KV range across CTAs** (candidate a) to fill the idle SMs.
  This is why the incumbent's split path DOESN'T help (its combine adds flat tax that swamps the
  occupancy win) and why a purpose-built lean-combine split-KV kernel should.

## M1 — split-KV Triton prototype (candidate a) ⚠️ PARTIAL: correct + 2.8x, below the 5x op-level gate (2026-07-13)
Purpose-built persistent split-KV bf16-dequant kernel with a real 2-pass LSE combine (NOT the M7
split path). Pass1 grid=(b,H,n_qtiles·n_splits): each CTA flashes its KV slice for one (head,q-tile),
bf16 tensor-core QK/PV dots (fp8→bf16 in-register dequant, per-tensor descales folded), writes
unnormalized bf16 O partials + fp32 m/l to scratch. Pass2 LSE-merges the splits. Adaptive n_splits
by occupancy. `smallq_triton.py` (committed to branch). Baseline = DEPLOYED split-1 (v5.3.1 default).

| shape (q/ctx/b) | incumbent split1 µs | mine µs | speedup | mine err_max vs fp32 | inc err_max |
|---|---|---|---|---|---|
| **q55 / 9600 / 1 (money shape)** | 1109.4 | **416.6** | **2.66x** | 4.6e-4 | 1.2e-4 |
| q32 / 9600 / 1 | 1118.8 | 410.4 | 2.73x | 3.5e-4 | 0.95e-4 |
| q96 / 9600 / 1 | 1124.0 | 719.7 | 1.56x | 3.5e-4 | — |
| q160 / 9600 / 1 | 1113.9 | 1311.9 | 0.85x | 1.5e-4 | — |
| q256 / 9600 / 1 | 1111.2 | 1309.7 | 0.85x | 1.4e-4 | — |
| q55 / 9600 / 4 | 1114.3 | 1308.9 | 0.85x | 1.5e-4 | — |
| q55 / 4096 / 1 | 528.4 | 232.2 | 2.28x | 2.0e-4 | — |
| q55 / 16384 / 1 | 1870.7 | 634.3 | 2.95x | 0.96e-4 | — |

### Findings (all on-box, gpu4, exact prod contract)
- **Design VALIDATED, numerics clean:** split-KV + LSE combine is bitwise-correct-class — mine
  err_max 1-5e-4 vs the SAME fp32 oracle the incumbent scores 1-1.2e-4 against (bf16-flash class;
  the q55 4.6e-4 is 8-way bf16-partial-combine accumulation, tightens to 1.4e-4 at fewer splits).
  0 NaN/Inf everywhere. The occupancy disease is partially collected: effective KV BW 35→107 GB/s (3x).
- **Config sweep (splits×BN×stages×warps on q55/b1): plateau at 2.77-2.80x** (best sp4/bn64/st1/w8 =
  401µs). Beyond ~128 CTAs (sp4 already fills SMs) more splits HURT (combine+scratch grow); BN=64
  optimal; **num_stages>1 never helps** (smem-bound at D=512 — K+V tiles are 128KB/stage, no room to
  pipeline). So occupancy is no longer the limiter at the money shape.
- **pass1/pass2 decomposition: pass1=365µs (91%), pass2 combine=36µs (9%).** The scratch roundtrip /
  combine is CHEAP and not worth fusing — the wall is pass1 (the attention compute itself): 107 GB/s
  = 3% of peak → D=512 Triton QK/PV MMA + softmax throughput, not memory/occupancy/combine.
- **q≥96 and b>1 regress** — two structural reasons, both understood: (1) q-tiling: each q-tile
  independently re-sweeps its split's full KV range, so q96/q160/q256 (2/3/4 tiles) pay 2-4x KV reads;
  (2) b>1: 4 seqs × 32 heads already saturate the SMs, so the occupancy win vanishes and Triton's
  per-key inefficiency vs FA3 shows (incumbent's b4==b1 strength). The production per-fire shape is
  q≈55 at ~1 prefill seq, so the money shape (2.66x) is the operative one, but a shippable kernel must
  not regress q up to 256 → per-row dispatch must keep q≥~96 (and b>1 full-machine) on the incumbent,
  OR fix the q-tiling redundancy.

### Verdict — Triton candidate (a) reaches 2.8x, leaves >2x on the table vs the 5x gate → escalate to (b)
Per the lane brief's rule ("CUTLASS/CuTeDSL only if Triton leaves >2x on the table"), this is met:
Triton tops out at 2.8x; the 5x op-level gate needs ~1.8x more.
- **PackGQA / KV-read-reduction REJECTED as a lever by measurement.** The current grid is per-q-head
  (H=32) so the 8 q-heads of each GQA group each re-read their kv-head's K/V (8x redundant traffic).
  BUT pass1 at 400µs is **4.3x off even the 8x-redundant-DRAM bound (93µs @ 3.35TB/s)** → pass1 is
  compute/latency-bound, not load-bound. Cutting reads 8x cannot help while we're 4.3x off the
  redundant-load floor. (Also, D=512 caps the accumulator at M≈64, so packing GQA would force ~7 q-tiles
  for q55 → 7x q-tile redundancy replaces 8x head redundancy = net-neutral reads anyway.) Two probes,
  one conclusion: the wall is per-CTA D=512 compute throughput, not memory.
- **The remaining ~1.8x is a warp-specialized wgmma problem = candidate (b) CuTeDSL/FA4-class.** D=512
  QK/PV MMA efficiency + producer/consumer pipelining (which Triton can't reach here: num_stages>1
  doesn't fit in smem at D=512, so loads never overlap compute) is exactly what the FA4-SWA lane's
  CuTeDSL infra provides. Heed the house lesson (M7 TMA reject): the producer-WG convert was M7's
  critical path — the CuTeDSL microbench must reproduce the real warp topology.
- **M2 direction:** adapt the FA4-SWA CuTeDSL kernel (results/fa4-integ, branch fix/fa4-swa-prefill)
  to this global small-q head-512 split-KV shape, reuse this lane's m1_test.py harness (exact prod
  contract + fp32 oracle) as the op-gate. The split-KV+LSE-combine scaffolding and the adaptive-splits
  occupancy model from candidate (a) transfer directly; only pass1's inner attention needs the wgmma
  rewrite. Keep this Triton kernel as the correctness reference + fallback.

## M2 — FA4 (CuTeDSL SM90) direct-paged split-KV route ✅ OP-GATE (2026-07-13)
**Discovery that killed the gather design: the fa4hybrid tree's `_flash_attn_fwd` already supports
head_dim 512 on SM90, fp8 Q/K/V with (b,HK) descales, page-16 paged KV via `paged_kv_non_tma`
(cp.async-class — house microbench said that beats TMA at page-16 anyway), `num_splits` with a REAL
fp32-partials LSE combine (`flash_fwd_combine`), and an occupancy auto-heuristic (`num_splits=0`).**
So the candidate is a DIRECT paged call — no gather, no scratch, ~40 lines of integration.

Contract chosen (of 3 probed): **B1 = q fp8 passthrough + fp8 paged KV + q/k/v_descale** (Arm-B
production-arithmetic class). Probed alternatives: A1 all-bf16 (kernel 269µs but pays a 120-200µs
gather/dequant in prod → net ~2.9x, dominated); B2 fp8-QK + paged bf16 V (unsupported copy path).

Prod-faithful A/B (same fp8 query into both; incumbent dequantizes as the M7 route does; oracle =
fp32 attention on the dequantized q; **L2-defeated: 8 rotating cases = 312MB working set**):

| shape | incumbent split-1 | FA4 best | speedup | vs ladder |
|---|---|---|---|---|
| **q55 / 9600 / b1 (money)** | 1167µs | **267µs (sp auto)** | **4.37x** | > 3.5-4x material band |
| q32 / 9600 / b1 | 1169µs | **213µs (sp8/auto)** | **5.49x** | ≥ 5x target |

Full grid (L2-resident, 23 shapes, `m2_gate.json`): monotone in ctx (q32/c24576 = 9.5x,
q55/c24576 = 6.3x); **no regression anywhere in q∈[32,256)** — worst cell 1.79x (q256/c4096),
b4/b8 ≈ 2x. Auto-splits ≈ best at every shape → integration uses `num_splits=0`, no tuning table.
- Numerics: err 3-8e-3 vs fp32 oracle (fp8-QK-dot class, matches the FA4 Arm-B SWA verdict
  "numerical peer of prod Triton") vs incumbent bf16-dequant-dot 1e-4. 0 NaN/Inf on all 23 shapes ×
  5 split settings. **Quality arbiter = teacher-referenced matrix (M5)** — op parity cannot
  discriminate (house lesson from the FA4 adjudication); risk noted: M7-audit showed bf16-dequant
  tracks the teacher better, gate is ≥ incumbent 0.8704.
- Step economics at the measured point: 11 fires × (1113−267)µs ≈ **9.3ms/mixed-step recovered**
  (≥8ms integration gate is plausible); projected ~17-22ms warm TTFS p50 @c20.

## M3 — integration (branch 64a9e5de1) — mixed-ragged op tests + serve smoke
**Mixed-ragged prod launch shape covered (gap in the M2 grid):** in prod the gate captures the WHOLE
mixed varlen launch (MTP-verify q=5 rows co-batched with the q≈55 suffix; max_seqlen_q=55). Measured
(gpu5, exact contract, m3_mixed.py):
| launch shape | incumbent split-1 | FA4 sp0(auto) | FA4 sp4 | FA4 best |
|---|---|---|---|---|
| **9×q5 + 1×q55, 9.6k (THE c10 step)** | 1166µs | 616 (1.89x) | **430 (2.71x)** | sp4 |
| ragged 10-seq (ctx 4.3-24.5k) | 2892µs | 1382 (2.09x) | 628 (4.61x) | sp8/12 570 (5.07x) |
| 8×q5 + q55 + q120 (2 prefills) | 1258µs | **624 (2.01x)** | 706 (1.78x) | sp0 |
- Correctness clean on all mixed shapes (5.6-7.0e-3 fp8-QK class, 0 NaN) — ragged varlen paged works.
- **FA4's own split heuristic under-splits the co-batched launch** → shipped split policy:
  `num_splits = 4 if total_q ≤ 128 else 0` — picks best/near-best on every measured shape
  (single q55 4.37x, c10 mixed 2.71x, ragged 4.61x, 2-prefill 2.01x, q≥160 auto).
- Revised c10 step economics with the TRUE launch shape: (1166−430)µs × 11 fires ≈ **8.1ms/mixed-step**
  (right at the ≥8ms gate; single-prefill-seq steps save more, 2-prefill steps less).

### M3 serve smoke ✅ PASS (v5.3.1 image + additive patch + /opt/fa4 bind-mount, single engine gpu4)
| check | ON arm (SMALLQ_GLOBAL=1) | OFF arm (=0) |
|---|---|---|
| boot (prewarm-gated) | 200 in 321s | 200 in 312s |
| SMALLQ fires | 100+ @ `max_seqlen_q=41 max_seqlen_k=11049` (exactly the warm-suffix bucket) | **0** (gate-off clean) |
| c1 warm TTFS p50 (c20probe) | **90.1ms** | 102.0ms → **−11.9ms (−11.7%)** |
| temp-0 sample | correct primes | **byte-IDENTICAL to ON arm** |
| errors | none | none |
- Image files patched ADDITIVELY (m3_patch.py extracts /opt/build/gemma-vllm files from the image —
  editable install, that tree is live — inserts the exact branch block anchored on the M7 comment;
  split-1/FLASHHIST/v531 content untouched, asserts fail if already-patched/anchor missing).
- CuTeDSL JIT: compile absorbed on first fires post-health (cache bind-mounted + persisted for M4).
- New `vllm/v1/attention/ops/smallq_global_prefill.py` (FA4 paged call, page-table slice to
  ceil(max_k/page), out.copy_ epilogue). Additive dispatch branch in `triton_attn.py` BEFORE the M7
  flash-global block: gates on env SMALLQ_GLOBAL + q∈[MIN_Q=32, MAX_Q=256) + fp8 query + head-512 +
  global window + causal + FP8_PER_TENSOR; **fail-closed extras: bf16 query / softcap / sinks /
  output_scale / per-token quant all fall through to the untouched M7 route**. q≥256 & q<32 stay
  on M7 / 3D-split-KV verify exactly as before. Envs default OFF.
- ⚠️ A/B protocol note: branch base is act2m7; the v5.3.1 BASELINE image has split-1 + FLASHHIST
  baked in ITS triton_attn.py — for on-box serve the image's own file is patched ADDITIVELY
  (never overwritten) + /opt/fa4 bind-mounted + CuTeDSL cache env, exactly the fa4-integ pattern.

## M4 — version-bench A/B ✅ ALL GATES PASS (2026-07-13; DP2 gpu4/5, image dp-router-v531, ZERO-CONFOUND: both arms bind-mount the IDENTICAL patched triton_attn/envs/ops + /opt/fa4, ONLY `VLLM_WONDERFUL_SMALLQ_GLOBAL` differs; 3 seeds × c1/c8/c20 × 100 req, warm+cold+tool; settle pass absorbs CuTeDSL JIT)
| gate | requirement | measured | verdict |
|---|---|---|---|
| warm TTFS p50 @c20 | ≥ −15ms vs v5.3.1 | **−17.4ms (180.4 vs 197.8, −8.8%)**, seeds −6.5/−9.5/−10.7% | ✅ |
| warm TTFS p50 @c8 | — | **−21.5ms (133.6 vs 155.1, −13.9%)** | ✅ |
| warm TTFS p50 @c1 | — | **−10.8ms (90.4 vs 101.2, −10.7%)** | ✅ |
| warm TTFS p95 | not worse | −6.0/−10.4/−5.3% @c1/c8/c20 | ✅ |
| warm TTFT p50 | — | −8.8/−9.0/−10.5% | ✅ |
| cold TTFS p50 | not worse | +0.1/−0.8/+0.5% @c1/c8/c20 (noise) | ✅ |
| tools | 0 non-200, deltas present | 0 non-200; 12/12 + 60/60 deltas BOTH arms; tool-TTFT c8 tie (157.3 vs 158.5); ⚠️ c1 140.1 vs 120.0 (+20ms, n=12 — small-n flag, c8 n=60 is a tie) | ✅ (flag noted) |
| MTP accept-len | flat | spec-decode accepted/draft counters IDENTICAL across arms | ✅ |
| errors | 0 | 0 fails / 3600 warm+cold reqs | ✅ |
| fires | dispatch sanity | smallq arm 165 fire-log lines (all q∈[32,64) warm suffix); base arm 0 | ✅ |
- Warm win is seed-separated at every rung and lands in TTFT/first-chunk exactly as the DECOMP predicted.
- vs the coordinator ladder: **−17.4ms @c20 clears the program's explicit −15ms gate**; below the decomposition's
  20-28ms upper projection because the c10/engine mixed-launch fire is 430µs (2.7x), not 267µs (money-shape 4.4x).

## M5 — teacher-set-v1 decision matrix ⚠️ FAIL-AT-FULL-EXPOSURE (2026-07-13; gpu5; exposure = ALL global prefill via FA4 fp8-QK, `MAX_Q=1e6` — deliberately harsher than the shipped q<256 bucket, chosen because the fixture teacher-forces whole-prompt prefills and the shipped bucket alone barely fires there; FA4-adjudication precedent)
- Protocol integrity: in-process instrument (enforce_eager, deterministic fp32 lm_head), collection
  **bitwise-deterministic across a full double pass (46/46)**; the matrix's `triton` and `armB` rows
  reproduce the recorded fixture numbers EXACTLY (0.8704/0.2234/368 and 0.8700) → apples-to-apples.
- **Result: smallq-full top-1 vs teacher = 0.8688 < incumbent 0.8704 (−0.16pt = 18/11,257 positions);
  KL mean 0.2761 vs 0.2234; hi-margin flips 426/156 vs 368/109. Tools 6/8, Hebrew 10/10 (equal);
  exact-gen 7/22 vs 9/22.** Per-category: WINS format +2.1, multilingual +2.1, hebrew +0.3,
  instruction +0.2; LOSES long_context −0.16 and **tool_call −1.45** — the program's two most
  important categories. Layerwise drift profile ≈ recorded armB (diffuse accumulation to 0.10@L59).
- **Verdict: the standing gate (top-1 ≥ 0.8704) is NOT passed at this exposure → do NOT promote as-is;
  env stays default OFF.** Context for the decision (not a substitute for the gate): the shipped
  exposure is a small subset (warm ~55-tok suffix rows only, ~11 fires/turn vs 100% of positions in
  this test), and at shipped exposure temp-0 outputs were byte-identical across arms (M3: 1 prompt;
  M4: 5-prompt corpus). This mirrors the FA4 Arm-B story: fp8-QK-dot is a numerical peer at op level
  but tracks the bf16 teacher slightly worse than the bf16-dequant incumbent on global layers.
- **Paths forward (priced, for the coordinator):**
  1. **bf16-dequant variant (Arm-A-class arithmetic — the quality-proven contract):** FA4 requires
     uniform dtype → gather+dequant KV to bf16 scratch + bf16 q. Measured: kernel 269µs + dequant
     ~120-200µs ≈ 390-470µs = **2.4-2.9x** (vs 4.4x fp8) → ~6-8ms/step, still ≥ the lane's material
     bar; quality should match M7's class (same dequant-dot). One more M2-style pass + rerun M5.
  2. Shrink the bucket to q∈[32,64) (92% of warm fires; FLASHHIST) → smaller exposure, nearly all of
     the warm win kept; teacher matrix still can't measure that exposure directly (needs a
     production-shaped quality probe instead).
  3. Accept-with-argument (full-exposure delta bounds the shipped-exposure delta; temp-0 identity as
     supporting evidence) — NOT recommended without a decision-matrix-grade production-shaped probe.

## FINAL LANE VERDICT (2026-07-13)
**Perf: proven and gated-in.** FA4 direct-paged split-KV route = q55 4.37x / q32 5.49x op-level
(L2-defeated), c10 mixed-launch 2.71x, and the full version-bench A/B passes every perf gate
(warm TTFS −17.4ms @c20 p50 vs the −15ms gate, −21.5ms @c8, −10.8ms @c1; p95 better; cold neutral;
tools 0 non-200; accept-len flat; 0/3600 fails).
**Quality: the fp8-QK contract fails the strict teacher gate at full exposure (0.8688 < 0.8704,
−0.16pt), driven by long_context/tool_call.** Shipped-bucket exposure is far smaller and end-to-end
temp-0 was byte-identical, but per the house rule the arm is NOT promotable as-is.
**Status: HOLD (env default OFF, code merged on branch, all gates documented). Recommended next
step = bf16-dequant variant (option 1 above): expected ~2.4-2.9x op / ~6-8ms/step — still above the
material bar — with M7-class arithmetic that the teacher gate has twice blessed.**

## M6 — bf16-dequant variant (2026-07-13; S3 results/smallq-kernel/M6-bf16/) — **TEACHER GATE PASS (0.8726 > 0.8704, no tool_call dip — arithmetic-contract theory CONFIRMED); perf strong @c1/c8 but the ≥5ms c20 variant gate FAILS (−3.3ms, gather tax)**
Implementation (branch 9b692d343): `VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE=bf16` (default) — one fused
Triton gather/dequant kernel (fp8→bf16, k/v_scale baked, PADDED layout: seq i at offset i*max_k so
cu_seqlens_k is host-computable with ZERO device syncs) + FA4 uniform-bf16 varlen split-KV; q
dequantized exactly as M7 does. fp8 mode kept env-gated as the 4.37x speed ceiling.

**Op-gate (exact prod contract, fp32 oracle):** err 1.1-1.7e-4 = INCUMBENT'S CLASS (fp8 was 3-8e-3).
| shape | incumbent | bf16 | speedup | (fp8 ref) |
|---|---|---|---|---|
| q55/9.6k/b1 | 1161µs | 378µs | **3.07x** | 4.37x |
| q32/9.6k/b1 | 1167µs | 372µs | 3.14x | 5.49x |
| mixed 9×q5+1×q55 | 1165µs | 824µs | **1.41x** | 2.71x |
| mixed ragged | 2876µs | 1097µs | 2.62x | 5.05x |
Gather tax ~394µs on the 10-seq mixed launch at ~3TB/s — hardware-limited; no crop is possible for
global attention, so the tax is ineliminable at big co-batched launches.

**A/B (2 seeds, zero-confound, dp-router-v531 DP2, 132 fires, 0/2400 fails):**
| rung | warm TTFS p50 | p95 | variant gate |
|---|---|---|---|
| c1 | **−11.8ms (−11.6%)**, seeds −12.0/−11.2% | −8.1% | — |
| c8 | **−11.0ms (−7.3%)**, seeds −8.4/−6.1% | −10.8% | — |
| c20 | **−3.3ms (−1.6%)**, seeds +1.0/−4.2% (NOT separated) | −1.5% (not worse) | **✗ FAIL vs ≥5ms** |
Cold neutral (±2%); tools 0 non-200, c1 tool-TTFT 123.5 vs 121.6 = TIE (the M4 +20ms flag was
small-n noise, resolved); accept-len counters identical.

**Teacher matrix (same protocol/exposure as M5, MAX_Q=1e6, double-pass bitwise 46/46):**
| arm | top1 | KLmean | fl>0.5/fl>2 | tool_call | long_ctx | verdict |
|---|---|---|---|---|---|---|
| incumbent | 0.8704 | 0.2234 | 368/109 | 0.8220 | 0.8677 | — |
| **bf16 (M6)** | **0.8726** | **0.1975** | **363/107** | **0.8226** | **0.8732** | **✅ PASS — ≥ incumbent on every aggregate, no tool_call dip** |
| fp8 (M5) | 0.8688 | 0.2761 | 426/156 | −1.45pt dip | 0.8661 | ✗ |
⇒ **The arithmetic contract was the whole quality story**: identical route/kernel/split policy, only
dequant-then-dot vs fp8-dot differs, and the matrix flips from FAIL to better-than-incumbent on
every aggregate (mirrors M7-audit + FA4 Arm-A exactly).

**M6 verdict: quality-clean, c1/c8-strong, c20-blocked by the gather tax.** Promotion options:
(a) **volume-gated dispatch** (fire bf16 route only when total gather volume is small — e.g.
b·max_k ≤ ~16k tokens ⇒ single/dual-seq launches): keeps the −11.8/−11.0ms c1/c8 wins, leaves big
mixed launches on M7 (c20 → exactly baseline). One confirm A/B needed; no new kernel work.
(b) ship as-is accepting c20 ≈ tie (all rungs not-worse, two clearly better); the ORIGINAL program
gate (−15ms @c20) is only met by the quality-failed fp8 mode.
(c) hybrid fp8-for-verify-rows is quality-blocked (verify logits feed MTP acceptance).

### Ops
- gpu4+gpu5 claimed owner=smallq (atomic mkdir locks, OWNER stamped). Box lane dir
  /opt/dlami/nvme/smallq/ (nvme ephemeral; S3 is the record). Harness = m7bench.py exact prod
  contract (from results/m7-head512-exp/raw/). No shared-tree edits; no pushes.
- Artifacts: results/smallq-kernel/M0/{...}; M1/{smallq_triton.py,m1_test.py,m1_sweep.py,
  m1_test.json,RESULTS.md}; M2/{m2_probe.py,m2_probe2.py,m2_gate.py,m2_l2check.py,m2_gate.json,
  m2_probe2.json}. Branch opt/smallq-flash-global (base act2m7-promoted d0efef9).

## M7-confirm — volume-gated bf16 (config `smallq-vg-bf16`) ✅ PROMOTE-CANDIDATE (2026-07-13; S3 results/smallq-kernel/M7-confirm/)
Config = M6 bf16 route + ONE added dispatch condition: `b · max_seqlen_k ≤ VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL`
(default 65536). Threshold reasoning: the c8 win comes from b≈4 mixed launches (~44k tok); the c20/c10
launch is b≈10 (~96k+); 64k admits b≤5 @ ~11k ctx and blocks b≥6. Coordinator's ~16k suggestion was
retuned upward from the M6 op-table — 16k would have blocked the b≈4 launches that carry the c8 win.

A/B (2 seeds, zero-confound, dp-router-v531 DP2, 0/2400 fails):
| gate | requirement | measured | verdict |
|---|---|---|---|
| warm c1 p50 | ≈−10ms class | **−11.4ms (−11.0%)**, seeds −10.8/−11.2% | ✅ |
| warm c8 p50 | ≈−10ms class | **−13.7ms (−8.8%)**, seeds −7.2/−10.5% | ✅ |
| warm c20 p50 | within ±2ms of baseline | **+1.2ms (+0.6%)**, seeds +2.3/−1.1% | ✅ |
| p95 | not worse | c1 −8.0% / c8 −4.1% / c20 −0.7% (ttft p95 all better) | ✅ |
| cold | sanity | −0.1/−1.4/−0.4% (noise) | ✅ |
| tools | clean | 0 non-200, deltas 12/12+60/60; c8 tool-TTFT 163.8 vs 160.9 ≈ tie (c1 n=12 cell swings ±20-37ms across ALL rounds incl. base-vs-base — documented small-n noise cell) | ✅ |
| accept-len | identical | spec-decode counters bit-equal | ✅ |
| **gate-leak check** | fires>0 small launches, 0 big | **dev-log probe (every fire logged w/ nseqs+vol): c1 probe 792 fires; c10 probe 22 fires, max fired vol=33,891 ≤ 65,536, nseqs≤3 — EVERY fired launch respected the volume gate; b≈10 launches never fired.** The bench fireprobe's c1 delta=0 was a ×100 log-granularity artifact, resolved by this probe. | ✅ |

**Teacher matrix: cited from M6 (PASS 0.8726 ≥ 0.8704, no tool_call dip) — no rerun needed.** Reasoning:
the volume predicate only SHRINKS the set of launches that use the bf16 kernel (a subset of M6's
100%-exposure run: same arithmetic, same kernel, same split policy; the fired shapes b≤5/q∈[32,256)
are contained in M6's exposure which covered all shapes at every position). Every position not routed
to the kernel is computed by the incumbent path itself. No new kernel/position combination exists, so
M6's adjudication transfers.

### 🚢 PROMOTION CANDIDATE `smallq-vg-bf16` — env config for the next image bake
| env | value | note |
|---|---|---|
| `VLLM_WONDERFUL_SMALLQ_GLOBAL` | `1` | master gate; **rollback knob: set `0` = instant runtime revert to M7 route, no image change** |
| `VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE` | `bf16` (default) | `fp8` = experiment-only speed ceiling (teacher-FAILED, never ship) |
| `VLLM_WONDERFUL_SMALLQ_GLOBAL_MIN_Q` | `32` (default) | bucket lower bound |
| `VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_Q` | `256` (default) | bucket upper bound; ≥256 stays on M7 |
| `VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL` | `65536` (default) | volume gate (tokens = b·max_seqlen_k); second rollback knob: `0` disables route entirely |
| `PYTHONPATH` | must include `/opt/fa4` | FA4 CuTeDSL tree (already baked in v6-lineage images) |
| `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLE=1` + `_DIR` | as v6 | JIT prewarm absorption (first fire compiles; prewarm/settle absorbs) |
Code: branch `opt/smallq-flash-global` — 2 files changed vs v5.3.1 (`triton_attn.py` additive dispatch
block + `envs.py` 5 entries) + 1 new file (`vllm/v1/attention/ops/smallq_global_prefill.py`). The
box-side additive patcher (`m3_patch.py` + `dispatch_block.py.txt`) reproduces the exact overlay onto
the baked v5.3.1 files. Image prerequisite: fa4 tree at /opt/fa4 (as in dp-router-v6's bake).

## M8 — external-review gap closure (SHIP-READINESS) (2026-07-13; S3 results/smallq-kernel/M8-review/)
Review (.cache/m7-confirm-review.md) downgraded smallq-vg-bf16 to CONDITIONAL. Item-by-item:

### [1] Route-filtered teacher re-score ✅ CLOSED — Δ_routed = +0.0013 (≥0), tool_call clean
Predicate mapping onto the M6 collection (verified from prompts.jsonl lengths + the fork's
chunked-prefill default ≥2048): the 36 short prompts (63-245 tok) are each ONE b=1 launch with
q=L ∈ [32,256), vol=L ≤ 65536 → fully ROUTED; the 4 long-context prompts (7912-7950 tok) chunk at
≥2048 → every chunk >256 → fully EXCLUDED. Re-score of the SAVED per-position M6 outputs (no GPU):
| subset | positions | triton top1 | bf16 top1 | Δ_top1 | KL (t/bf16) | fl>0.5 | fl>2 |
|---|---|---|---|---|---|---|---|
| **ROUTED** | 4,639 | 0.8711 | **0.8724** | **+0.0013** | 0.2714 / **0.2405** | 355/352 | 101/102 |
| excluded (long_ctx) | 1,270 | 0.8677 | 0.8732 | +0.0055 | 0.0481 / 0.0407 | 13/11 | 8/5 |
Routed per-category: format +0.0088, multilingual +0.0077, **tool_call +0.0005 (no dip)**,
instruction +0.0000, hebrew −0.0008 (<1 flip/1000, noise-band). **The excluded long-context gains
were NOT carrying the pass — the routed subset stands on its own (better top1 AND better KL).**
Caveat (pre-existing, teacher-set-v2 item): ts1 has no short-suffix-over-long-cached-prefix case;
the closest evidence is M6 full-exposure long_context (+0.0055 when the kernel computed those
positions) — directionally supportive. Artifacts: M8-review/{rescore.py,rescore_routed.txt}.

### [2] c20 throughput — diagnosis + noise-floor experiment (M8, gpu6/7)
Cross-round evidence AGAINST a causal mechanism (M8-review/throughput_rounds.txt): rounds where the
route fired on ALL c20 launches show c20 tok/s +5.7% (M6 bf16) and +8.1% (M4 fp8); the M7 round —
where the route is ~inactive at c20 (22 fires total, proven by the dev-log probe) — shows −3.1%.
A config that does ~nothing at c20 cannot cause −3-5%; base-vs-base tok/s across rounds spans ±2.2%
with identical config. Decisive experiment (bench8): 3 arms × 2 boots (ABC-CBA) × 3 warm-c20 cells —
base / vg(65536) / **aa = SMALLQ=1+MAX_VOL=0 (A/A control: identical behavior by construction; its
delta vs base IS the noise floor)**. Gates: vg c20 RPS & tok/s within −1% OF THE NOISE FLOOR,
total_p50 +5ms. **RESULT (bench8, 18 cells, 0 fails), with contamination annotation (see ⚠️ below):
clean-only computation (base/1 n=3 vs aa,vg n=6): vg tok/s +0.36% / RPS −0.71% (inside the −1% gate)
/ total_p50 +7.2ms / TTFS +2.0% — while the A/A control on the SAME clean base shows +0.42% / −1.30%
/ +15.1ms / +2.2%: the A/A itself exceeds the nominal RPS/total thresholds, i.e. those thresholds sit
BELOW the method's noise floor at this sample size, and vg is within-or-better-than the A/A on every
metric ⇒ vg ≡ A/A ≡ noise. The M7-round −3.1% was run-to-run noise. ✅ CLOSED.**
⚠️ PROVENANCE / CONTAMINATION NOTE (2026-07-13): the host-overhead lane accidentally sent ~190
foreign requests to this experiment's port 18600 during 09:28–09:32 UTC. Cross-check of cell
timestamps: **only base/0 (cells written 09:31:37/09:31:48/09:31:58) overlaps** — and its three
cells are the three lowest tok/s of the whole experiment (1620.5/1558.1/1595.6, incl. the global
min), consistent with foreign load depressing them. All other windows clean (vg/0 09:37+, aa/0
09:43+, aa/1 09:49+, vg/1 09:55+, base/1 10:01+). The originally reported all-cells deltas
(vg tok/s +2.7% etc.) were INFLATED by the down-biased base median; the clean-only numbers above
replace them as the quoted result — the interleaved A/A design absorbs the loss of base/0 (verdict
unchanged, margins honest). The mechanism rounds in throughput_rounds.txt (bench 23:31–00:20,
bench6 00:45–01:22, bench7 01:43–02:20 UTC) and the dev-log fireprobe (02:2x) predate the window —
no overlap. Artifacts: M8-review/{m8_analysis.txt (all-cells, superseded), m8_analysis_clean.txt}. MAX_VOL Pareto: flat by
mechanism — no c20 fires for any value ≤65k (dev-log-proven), c1/c8 wins need ≥~44k (b≈4 launches);
the A/A arm IS the 0-endpoint and shows no benefit from disabling; 65536 sits centered in the flat
region and stands. Artifacts: M8-review/bench8/ + m8_analyze.

### [3] MODE env registration ✅ CLOSED
`VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE: str = "bf16"` registered in envs.py (declaration + lambda);
ops module consumes via `vllm.envs` with an os.getenv fallback for standalone harness use; the
box additive patcher updated to bake it. No more "Unknown vLLM environment variable" warnings.

### [4] Durable regression tests ✅ CLOSED — 17/17 pass on the lever image (v531 container, gpu6; incl. GPU parity + scratch tests)
`tests/wonderful/test_smallq_global_prefill.py`: predicate boundary tests (q 31/32/255/256,
vol 65536/65537, nseqs 5/6 @11k, MAX_VOL=0), dispatch source tripwire (same boundaries + global-only
window + fp8-q fail-closed + output_scale), MODE env registration, and GPU tests (bf16 parity vs
fp32 oracle single + mixed-ragged, scratch reuse/growth) — skipif without CUDA/FA4. Pure predicate
helpers `route_bucket_ok`/`route_volume_ok` added to the ops module (dispatch keeps the validated
inline expression; the tripwire test pins them to each other).

### SHIP-READINESS VERDICT
All four review gaps closed by measurement: [1] Δ_routed=+0.0013 ≥0 with tool_call +0.0005 (the
review's compensation hypothesis is refuted — routed subset beats incumbent on top1 AND KL);
[2] c20 RPS/tok-s/total gates pass with the A/A control proving the earlier deficit was noise;
[3] MODE env registered/typed/consumed via vllm.envs; [4] regression suite green on the image.
**smallq-vg-bf16 is re-submitted as a full PROMOTE-CANDIDATE** (env config unchanged from the
M7-confirm handoff row; branch @ tag smallq-vg-bf16 + M8 commits). Residual known limitation
(documented, not gating): teacher-set-v1 cannot directly measure the short-suffix-over-long-prefix
cell under any dispatch (ts-v2 item); nearest evidence (M6 full-exposure long_context +0.0055) is
favorable.
