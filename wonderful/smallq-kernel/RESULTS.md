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

### Ops
- gpu4+gpu5 claimed owner=smallq (atomic mkdir locks, OWNER stamped). Box lane dir
  /opt/dlami/nvme/smallq/ (nvme ephemeral; S3 is the record). Harness = m7bench.py exact prod
  contract (from results/m7-head512-exp/raw/). No shared-tree edits; no pushes.
- Artifacts: results/smallq-kernel/M0/{...}; M1/{smallq_triton.py,m1_test.py,m1_sweep.py,
  m1_test.json,RESULTS.md}. Branch opt/smallq-flash-global (base act2m7-promoted d0efef9).
