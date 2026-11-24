<!-- SPDX-License-Identifier: MIT -->
# R631: actual original Q2 code-address GPU comparison

Both complete numerical comparisons pass. Retain the small favorable global32
means for a real-model screen, with the opposing order strata below. Buffer128
is slower in both distributions and stays private OFF. Neither instance is
promoted into the normal model by this isolated operator result.

The first comparison is native original Q2 versus global32 relative offsets.
The second compares that global32 instance directly with buffer128; its control
is **global32**, not the native kernel. Both reuse the exact R630 numerical
objects and the complete encoded-Q2 fixture, with the existing stricter graph
dependency checks enabled. M2560/logical K640/physical K768, original Q2_K,
BM128/BN48/BK2, eight wave32/256 threads. No packing, mirror, precision narrowing,
coefficient change, model inference, decode timing or task-quality claim.

## Complete-operator timing

| Candidate | Reference | Distribution | Control ms | Candidate ms | Latency change | Faster pairs |
|---|---|---|---:|---:|---:|---:|
| global32 | native | uniform40 | 2.925576604 | 2.920981896 | -0.157053% | 3/6 |
| global32 | native | skewed | 2.927647771 | 2.915999521 | -0.397871% | 3/6 |
| buffer128 | global32 | uniform40 | 2.916231396 | 2.933691167 | +0.598710% | 2/6 |
| buffer128 | global32 | skewed | 2.915804313 | 2.935405292 | +0.672232% | 2/6 |

Each distribution retains two declared warmup pairs plus six measured,
alternating AB/BA pairs. Each arm has two equal conditioning calls and eight
complete eager calls, followed by stream synchronization. Wall time charges
enqueue/synchronization; array copies, oracles, compression, graph and loaded-
module inspection are outside timing. All 32 pairs remain, including warmups;
no slow or unfavorable sample is discarded.

[Every raw pair](Q2-CODE-ADDRESS-COMPONENT-R631-SAMPLES.csv).

| Candidate | Distribution | AB latency change | BA latency change |
|---|---|---:|---:|
| global32 | uniform40 | +0.604421% | -0.911102% |
| global32 | skewed | -1.170510% | +0.381064% |
| buffer128 | uniform40 | +1.303234% | -0.099875% |
| buffer128 | skewed | -0.205600% | +1.556180% |

Global32 improves both aggregate means, but only 3/6 pairs in each distribution;
both order strata change sign. This does not establish a stable general speedup.
Keep the favorable means and test the original-model caller before a default
decision. No minimum-gain floor or fitted context/routing cutoff is applied.
Buffer128 loses both means, with only 2/6 faster pairs per distribution, so no
unchanged model retry of that instance is justified. These are instance results,
not a permanent veto of address or buffer algorithms.

## Actual qualification and release

Both GPU fixtures, both masked preflights, frozen independent review and driver
exit 0. All 66 complete output-array pairs are bit-identical; 2,112 independent
encoded FP64 witnesses, six changed-input graph replays, 224 refused invalid
calls, four bound function roles (three distinct entries) with all 12 borrowed arguments and two
exact dependency edges pass. Four complete loaded-image roles bind three
distinct numerical objects; the shared global32 object is checked in each case.
Every array and image is checked by the frozen reader, then an independent
GPU-masked CPU replay exactly reproduces the full saved result and rehashes
all 62 artifacts after replay. No model PP/TG is inferred from milliseconds.

The raw gzip arrays remain remotely retained and hash-verified; no second local
raw-array copy is claimed. Both external scans find owned PID/start/groups and
KFD empty, model metadata and boot unchanged, and exact registry/strong/release
links. External scans precede CPU replay; no later scan is claimed.
Leases=[]/ports=[] are owner-waived; no waived operation is claimed.

The copied CPU freeze test initially names R623 instead of the already-correct
R628 predecessor. Its actual failure/source is retained; correcting only that
test binding passes 17 fresh-state refusal controls. The keeper passes 49 scope/
stage/frame controls and preserves all 24 ownership helpers. The new reader
passes 48 controls plus 76 inherited array/FP64/argument/timing controls. These
CPU records are distinct from the actual GPU execution above.

Driver 49.433s; post-release CPU replay 22.844s. Sampled CPU/GPU peaks 66.625/53.000 C, CPU limit 100 C.

Strong SHA256 `c5464d0d14c59182e9a3cee176800cad2217f50aa3b36c9e3b15e3c3983cf2c7`; release SHA256 `7710d37069c26ffe2a90e786b1cb55cfdab22753fa9b19dd8026061417c8c66a`. Released `2026-10-30T20:30:27.449983+00:00`. No own GPU/CPU job, lease, waiter, reservation or future grant remains.

## Next gate

Prepare one shared-core original-Q2 C1 AR/noMTP PP2048/chunk2048/TG128 2K–8K
comparison of global32, verifying actual dispatch, loaded-module residency,
all outputs and the unchanged ordinary-AR guard. Keep the normal R627 product
selected until that evidence supports a decision. Buffer128 stays private OFF.
No unchanged GPU component retry or arbitrary context cutoff is planned.

[Actual result receipt](../../../../../development/validation/qwen-q2-code-address-component-r631-2026-10-30.json).
[Original preparation and corrected width hypothesis](Q2-CODE-ADDRESS-PREPARATION-R630.md).
