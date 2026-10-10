<!-- SPDX-License-Identifier: MIT -->
# Original F32 router matrix prefill

The new opt-in candidate completes the same original-model 16K diagnostic at
**238.687 prefill tokens/s**, versus **221.015** for the saved BF16-matrix
parent (+7.996%). Its 336 router projections fall from 6.527653 to 0.712319
seconds. This is one cold, instrumented .155 run. It does not qualify model
quality, canonical .157 performance or a context curve.

The [2026-10-10 quality audit](GLM53-QUALITY-AUDIT.md) keeps this candidate
eligible for isolation on the current parent and final task-quality scoring.
The changed greedy continuation is not evidence of a task-quality regression.

## Implementation and boundary

Kyojin's [wide GEMM selection](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hgemm.cu)
motivates the wide matrix policy. Its F16/EXL3 weights, library tuning,
executor and model state are not imported. First-party
[`router_matrix.hip.cpp`](../src/models/glm53/router_matrix.hip.cpp) uses the
owned Qwen LDS/WMMA scheduling experience with original immutable F32 router
weights and F32 activations. Each value is decomposed locally into three BF16
terms, giving nine WMMA products. Four magnitude groups are accumulated over
128-column partials and merged with compensated F32 additions. No converted
weights, persistent scratch, state layout or public ABI are introduced.

The tile is BM32/BN64, with one by four waves; the model trace reports 248
VGPRs and zero private scratch. `LIE_GLM53_ROUTER_MATRIX` defaults OFF and
requires batch prefill. C17 selects it only for FFN_GATE_INP with original
F32 K4096/M288 and PREFILL>=32. Small tails, one-token PREFILL and all DECODE
retain their existing direct path. The wrapper checks complete buffer extents,
owners, alignments, aliases and overlap with the active route map before
launch; existing FIFO completion, cancellation and drain/poison rules apply.

## Operator qualification

The existing GPU numeric fixture runs `--router-matrix-only` with original
F32 layouts. It compares every GPU output against the old router at the
unchanged `8e-5 + 5e-5*abs(reference)` tolerance, 2,066 sampled independent
FP64 dots and those rows' top-eight expert IDs. The largest case rotates 32
read-only mapped router banks (151.0 MB of weights plus 33.6 MB of input),
exceeding MALL. Short extents, alignment, aliases and guards are tested.

| K/M/tokens and banks | Original seconds | Candidate seconds | Full-array violations | FP64 violations | Top-eight changes |
|---|---:|---:|---:|---:|---:|
| 4096/288/1, 1 bank | 0.001260 | 0.000310 | 0 | 0 | 0 |
| 4096/288/17, 1 bank | 0.000368 | 0.000154 | 0 | 0 | 0 |
| 4096/288/2048, 32 banks | 0.602952 | 0.074584 | 0 | 0 | 0 |

Across the largest full array, 16,236,464 F32 elements differ in bits while
none exceed tolerance; maximum absolute delta is 2.384e-7, relative L2 is
2.612e-7. The three cases and 2,066 FP64 checks pass. Sampled top-eight
agreement does not prove route or semantic equality on arbitrary inputs.
Very small F32 residuals may underflow in BF16, and summation order differs.

## Matched original-model diagnostic

The original antirez GLM5.3-Flash uses 16,384 identical physical token IDs
(`5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`),
eight exact 2048-token chunks, TG128/C1 greedy AR, context capacity32768,
cache0, warmups0 and repetitions1. Only the new candidate runs; all earlier
columns are saved binaries/evidence. The original six-field model identity is
unchanged. No prompt IDs are padded, replaced or normalized.

| Metric | Saved mHC 46daff58 | Saved KDA 1cbbf447 | Saved BF16 8521151a | New router 279e1de6 |
|---|---:|---:|---:|---:|
| Prefill seconds | 86.899925 | 82.870397 | 74.130763 | **68.642213** |
| Prefill tokens/s | 188.539 | 197.706 | 221.015 | **238.687** |
| Decode seconds | 13.214979 | 13.313600 | 16.809666 | 13.175762 |
| Decode tokens/s | 9.686 | 9.614 | 7.615 | 9.715 |
| First token seconds | 91.443066 | 105.027765 | 80.744780 | 74.083706 |
| Complete job seconds | 106.146096 | 119.887952 | 98.899001 | 88.746354 |

Net prefill saves 5.488550 seconds versus the immediate parent. The runtime
trace confirms all 336 new router calls occur only in PREFILL, zero old router
groups there, zero new DECODE calls, eight complete prefill chunks, 6,458
logical prefill projections and 810 projections per generated token. All 2,720
Kyojin KDA stages remain present. The changed router output agrees for the
first 22 generated IDs, then diverges; both runs finish after 128 IDs. Model
quality and full-context state equivalence remain open.

The decode code did not change. The saved parent contains one 2.858804-second
Q8 vector dispatch; the new trace has no corresponding long dispatch. Its
source is unproven, so the observed decode gain is not assigned to this
router change. `hipHostRegister` also changes from 5.736167 to 3.592332
seconds without an implementation change. All elapsed time is retained.

Focused Release and native ASan/UBSan/LSan host tests pass 4/4 each, the
default-OFF graph passes 1/1, the trace analyzer passes 12/12, and the GPU
fixture exits 0. These host sanitizers do not cover the device kernel. Both
.155 GPU windows were fully collected and strongly closed with original lease
free, KFD empty, child exit 0 and verified artifacts. No .157 GPU was used.
Start/closure peer notifications were attempted for both windows but the
outgoing MCP transport was unavailable; no delivery is claimed. The owner's
.155 assignment requires notification only.

## Evidence and next targets

- [Qualification, binary hashes and numerical limits](../config/glm53-router-matrix-qualification.json)
- [Frozen component plan](../config/glm53-router-matrix-functional-155-r1-plan.json)
- [Frozen original-model plan](../config/glm53-router-matrix-model16k-155-r1-plan.json)
- [Runtime attribution](../config/glm53-router-matrix-model16k-attribution.json)
- [Complete benchmark output](../evidence/glm53-router-matrix-model16k-155-r1/bench.jsonl)
- [Verified compressed raw trace](../evidence/glm53-router-matrix-model16k-155-r1/raw-trace-archive.json)
- [Operator output](../evidence/glm53-router-matrix-functional-155-r1/command.stdout)

The candidate binary SHA256 is
`279e1de68a4b6f2d40351191dba4762737a4a1cd2e1d894e75011d4362f782d3`,
retained under `run/glm53-router-matrix-r1/candidate/`. Remaining high-cost
16K prefill kernels include sparse QK/PV (~17.07 s), routed expert kernels
(~17.38 s), KDA stages and DSA scoring. Kyojin's small-first grouped low-rank
gates and selected state/output fusion may also reduce DECODE launches without
using a PREFILL-only kernel there. Each candidate needs matched whole-model
timing plus independent numerical and continuation checks before promotion.
