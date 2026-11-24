<!-- SPDX-License-Identifier: MIT -->
# R658: actual original-format Q2 grid traversal GPU comparison

Complete numerical qualification passes. The timing result depends on routing:
the candidate is slower for uniform40 and faster for the skewed distribution.
Retain both signs; the private instance is not promoted globally. Normal R654
remains selected. This is synthetic operator latency, not original-model PP/TG.

## Complete-operator timing

| Distribution | Native ms | Group4 ms | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| uniform40 | 2.924632417 | 2.994743792 | +2.397271% | 0/6 |
| skewed | 2.927933458 | 2.867868833 | -2.051434% | 6/6 |

Each distribution retains two declared warmup pairs plus six measured AB/BA
pairs. Both arms have two equal conditioning calls and eight eager complete
operator calls per timing, including stream synchronization. Copies, numerical
oracles, compression and loaded-image inspection are outside timing. Every
sample is retained; the two distributions are separate work, not repetitions.

| Distribution | AB latency change | BA latency change |
|---|---:|---:|
| uniform40 | +2.932944% | +1.865609% |
| skewed | -2.640428% | -1.457179% |

[All 16 raw pairs, including warmups](Q2-GRID4-COMPONENT-R658-SAMPLES.csv).

Only the feature/descriptor coordinate traversal changes. Original Q2_K,
M2560/logical K640/physical K768, BM128/BN48/BK2, block256/wave32, reconstruction,
F32 accumulation, inverse product and RN-half output remain. No new mirror,
packing, precision reduction or model-format change. The exact R657 numerical
objects are reused; both complete selected images are checked at runtime.

## Actual gates

One GPU fixture, masked preflight, frozen independent reviewer and original
driver exit 0. All 33 complete output-array pairs are bit-identical; 1,056
independent encoded FP64 witnesses, full guards/required stores/zero input,
sparse and nonpadded descriptors, three changed-input graph replays, 112
invalid-call refusals and the exact graph dependency edge pass. Every original
12-argument value is checked, together with the candidate's typed uint32
13th argument and 100-byte private frame. Both actual loaded images match in full.

The independent GPU-masked CPU replay checks every complete remotely retained
array again, exactly reproduces the frozen review and rehashes all 38 artifacts
after replay. No second local raw-array copy is claimed. Both external scans
find owned PID/start/groups absent, KFD empty, unchanged boot/model metadata
and exact registry/strong/release links. Scans precede CPU replay; no extra
post-replay scan or waived port/lock check is claimed.

The reader passes 41 new and 76 inherited array/FP64/argument/timing refusal
controls. The exercised keeper passes 47 scope/stage/frame/failure controls,
preserving all 24 ownership helpers, and 17 fresh-state controls. These CPU
checks are distinct from the actual GPU execution and full-array replay.

## Interpretation and next gate

The uniform regression prevents a global admission from this result. The
skewed benefit remains useful evidence for a routing-aware follow-up. No
context cutoff, synthetic-pattern label or minimum gain floor is fitted.
A selector must be based on actual operand-reuse state, preserve the original
native route where appropriate, and pass its own numerical/timing gate before
original-model PP/AR qualification. The present timing does not establish
cache hits, achieved bandwidth, occupancy or a hardware cause; no new profiler
trace or model-throughput estimate is claimed. MTP optimization stays paused.

The local campaign index was stale: its top-level selected build still named
R627 and its release stopped at R651. It is reconciled to the already-qualified
R654/R655 selection and this actual R658 release, with prior fields retained.
This is a metadata correction, not a new R658 model promotion or deployment.

Driver 28.226s; post-release full CPU replay 10.953s. CPU/GPU sampled peaks 63.875/54.000 C; CPU limit100 C.

Strong SHA256 `2f3dc9ca68eb5d11fcf40fa0b3fc66b89652e6c4c0553e5e362b3fc17a903e4b`. Release SHA256 `55d87881ae85a8a80061c4d67a0f6df6a795f1de25ed315f7239739c06a79832` at `2026-10-31T13:57:15.709142+00:00`. Owner-waived leases=[]/ports=[]; no own GPU job, FD, lease, waiter, reservation or future grant remains.

[Frozen scope](Q2-GRID4-COMPONENT-R658-PLAN.md).
[Source, build and CPU checks](Q2-GRID4-PREPARATION-R657.md).
[Bound result](../../../../../development/validation/qwen-q2-grid4-component-r658-2026-10-31.json).
