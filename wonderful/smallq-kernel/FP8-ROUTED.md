# FP8-ROUTED — route-filtered teacher re-score of the fp8 kernel (M9)

Decision input (not advocacy): does the fp8 kernel, rejected on full-exposure M5 (0.8688 < 0.8704),
pass on the SHIPPED routed subset (q∈[32,256), vol≤65536) the way bf16 did (Δ_routed=+0.0013, M8)?

Method: identical `rescore.py` + predicate as M8, over the SAVED M5 fp8 per-position collection
(`ts_smallq`, the QUALITY.md-verified real fp8 arm = full-exposure 0.8688 / 426 / 156 flips —
reproduced here, NOT the clobbered armA). CPU-only, no GPU. Routed = the 36 short prompts (each a
single b=1 launch, q∈[32,256), vol≤65536); excluded = the 4 long-context prompts (chunks ≥2048 >256).
**All 8 tool_call prompts are short → 100% routed**, so the fp8-smallq-quality lane's tool taxonomy
(over the same 5909-position window = 4639 routed + 1270 excluded) transfers 1:1.

## 1. Δ_routed — apples-to-apples with bf16 M8
| arm (ROUTED, 4639 pos) | top-1 | Δ vs inc | KL mean | KL p95 | KL p99 | KL max | fl>0.5 | fl>2 |
|---|---|---|---|---|---|---|---|---|
| incumbent (Triton fp8-dot) | 0.8711 | — | 0.2714 | 1.267 | 5.278 | 13.06 | 355 | 101 |
| **bf16-vg (ships)** | **0.8724** | **+0.0013** | **0.2405** | 1.328 | **4.048** | 13.71 | 352 | **102** |
| **fp8-vg** | **0.8696** | **−0.0015** | **0.3390** | 1.293 | **7.344** | 20.08 | 415 | **151** |

fp8 Δ_routed is NEGATIVE (−0.0015 = ~7 net flips worse than incumbent on the routed subset), and the
gate's harshness was NOT the reason for the M5 fail — the loss persists on exactly the shipped positions.

## 2. Per-category routed breakdown + confident-flip (>2nat) classification
Routed top-1 delta vs incumbent: format +0.0205, multilingual +0.0206, instruction +0.0023,
hebrew +0.0025, **tool_call −0.0145** (the M5 dip persists on routed). Confident-flip (>2nat) deltas:
| category (routed) | inc fl>2 | bf16 Δ | **fp8 Δ** | customer-visible? |
|---|---|---|---|---|
| tool_call | 89 | +2 | **+21** | **NO** — per fp8-quality taxonomy: 25/27 extra tool flips are teacher-forced JSON-schema/boilerplate prompt-region next-token guesses; **0 argument-value corruption, 0 tool-selection change**; the 2 continuation flips are garbage-after-call-close where bf16 also flips |
| hebrew | 9 | +1 | **+13** | **YES** — customer-facing decode positions, not boilerplate |
| instruction | 0 | +0 | **+10** | **YES** — customer-facing |
| multilingual | 1 | −1 | +4 | partial |
| format | 2 | −1 | +2 | low-stakes |

So the tool_call metric damage is customer-invisible (gate doing its job conservatively), but the
confident-flip tail on **hebrew (+13) and instruction (+10)** — genuine customer-facing categories,
not schema boilerplate — is real and is fp8-specific (bf16 adds 0-1 there).

## 3. Routed KL tail (the actual concern, per the review)
**fp8 routed KL p99 = 7.344 vs incumbent 5.278 (+39%) and bf16 4.048 (bf16 IMPROVES the tail).**
Routed confident flips fl>2: fp8 151 vs incumbent 101 = **+50** (bf16 = 102, i.e. +1 = flat).
KL max fp8 20.08 vs incumbent 13.06. This is a materially heavier tail concentrated on customer-facing
positions — a per-position ~0.5%→1.0%+ chance of a confident divergence, over 50 global layers × warm turns.

## 4. Verdict table — quality (routed) × perf (@c20)
| config | routed Δtop1 | routed KL p99 | routed fl>2 | warm c20 TTFS | quality gate | 
|---|---|---|---|---|---|
| incumbent | 0 (ref) | 5.278 | 101 | 0 (ref) | ref |
| **bf16-vg (SHIPS)** | **+0.0013** | **4.048** (better) | 102 (flat) | **−3ms** (M6 full) / gated M7 | ✅ PASS |
| fp8-vg | **−0.0015** | **7.344** (+39%) | **151** (+50) | **−17ms** (M5-class) | ✗ FAIL |

## Verdict
**Per the coordinator's decision rule, BOTH kill-conditions are met: routed Δ is clearly negative
(−0.0015) AND the routed KL tail is materially worse (p99 +39%, +50 confident flips) — and the extra
confident flips are NOT all customer-invisible (hebrew +13, instruction +10 are customer-facing).**
The customer-invisible tool_call finding does not rescue it: the aggregate routed top-1 is still below
incumbent and the customer-facing tail is worse. **⇒ bf16-vg stands as the promotion candidate; fp8-vg
stays the documented speed ceiling (−17ms @c20) — NOT worth the +14ms over bf16 given negative routed
quality.** No escalation to a production-shaped fp8 probe. (If a future need makes the extra 14ms
decisive, the narrow re-open would require a production-shaped probe specifically on hebrew/instruction
confident-flip behavior, not the teacher matrix.)

Artifacts: results/smallq-kernel/M9-fp8-routed/{rescore output, m9_tail.py, FP8-ROUTED.md}; fp8 taxonomy
cross-ref results/fp8-smallq-quality/QUALITY.md.
