<!-- SPDX-License-Identifier: MIT -->
# R769: original-F32 HC coefficient addressing — actual GPU tests

The complete operator passes the numerical gate but is slower in every measured pair.
**Private OFF.** Normal R757 remains selected; R718 is retained. No unchanged model rerun.

| Check | Actual result |
|---|---|
| R765 C17/C++20 host and ASan/UBSan/LSan | Four executed programs per mode; all pass |
| R766 numerical build | One HIP translation unit, 10/10 CTests, exact native function/ABI; independent review passes |
| R767 qualifier build | Failed include order; preserved, no GPU execution |
| R768 corrected qualifier link | Same R766 numerical object/image, masked build-info and independent review pass |
| R769 GPU | 96 complete exact output pairs; 737,856 FP64 witness values over 36 rows; all guards pass |
| Graphs and timing outputs | Three changed-input replays, 32 argument values, 32 timed full-array comparisons pass |
| Loaded code | Both actual HSA images match the audited pair image byte for byte |
| Collection and replay | 30/30 hashes, unchanged full saved-array CPU replay and two external retirement scans pass |

## All timings

GPU events surround two complete operator continuations. Identical stream-ordered resets precede each arm; transfers, graphs, array checks, FP64 review and HSA capture are outside timing. Two predeclared warmup pairs are retained below; six measured pairs alternate AB/BA. No slow sample is removed.

| Round | Warmup | Order | Native ms/call | Candidate ms/call | Latency change |
|---|---|---|---:|---:|---:|
| 0 | True | AB | 1.703513980 | 1.706573485 | +0.179600% |
| 1 | True | BA | 1.695613980 | 1.717493535 | +1.290362% |
| 2 | False | AB | 1.711853505 | 1.724192975 | +0.720825% |
| 3 | False | BA | 1.705013990 | 1.717373490 | +0.724891% |
| 4 | False | AB | 1.703173995 | 1.705294015 | +0.124475% |
| 5 | False | BA | 1.694494010 | 1.727133510 | +1.926209% |
| 6 | False | AB | 1.707633970 | 1.711373450 | +0.218986% |
| 7 | False | BA | 1.695353985 | 1.722733500 | +1.614973% |

Measured mean: **1.702920576 -> 1.718016823 ms/call**, latency **+0.886492%**. Both orders are slower: AB +0.355264%, BA +1.420618%. Zero faster pairs out of six.

## Identity, arithmetic and scope

The canonical current `HcMoeHalfIssueFenceKernel` body supplies the control and private `HcMoeNextWeightsBufferKernel`. Only the next-injection coefficient load uses a typed raw b128 resource with a full 64-bit base and bounded 32-bit offset. Original F32 coefficients, source arithmetic, expert order, issue fences, four barriers and both existing output representations remain. No weight mirror or new narrowing is introduced.

At hidden2560/streams4/output4 the original coefficient tensor is 163,840 bytes. The source requests 335,544,320 logical coefficient bytes per 2048-row call, over 46 calls/chunk. These are logical requests, not measured DRAM traffic. The current R758 selected-candidate trace attributes 72.819065 ms/chunk to this family; this instrumented attribution is not this synthetic latency or model PP/TG.

| Static full-function property | Native | Candidate |
|---|---:|---:|
| Function bytes | 15468 | 14840 |
| Instruction packets | 2947 | 2857 |
| Used VGPR / SGPR | 91 / 36 | 93 / 32 |
| LDS bytes / scratch bytes | 20992 / 0 | 20992 / 0 |
| Low/high carry address-add pairs | 48 | 3 |
| buffer_load_b128 | 0 | 48 |
| Block barriers | 4 | 4 |

Fewer static address instructions did not yield a latency improvement. These are complete function counts, not measured stalls, occupancy or physical bandwidth. No hardware cause is established.

The actual model caller remains `kernels/hip/qwen_flash/hc_moe_model_entry.inc:HcMoeNextEnqueue`; the private candidate is not connected to it. The qualified latest original-model rates are still [R758 full2K..256K](Q8-CU-NORMAL-MODEL256K-R758.md). This synthetic test supplies no new model t/s or Terminal Bench result. MTP stays paused.

Observed CPU/GPU peaks during the bounded window: 77.500/38.000 C. CPU limit100C. Owner-waived leases/ports remain empty; no waived operation is claimed. Strong/release and external scans precede saved CPU replay; no later live scan is implied.

Plan `4f0eaac163e29eadaf525ab7c8abbb8dc993274153bd1f4dd7d2707cd356c623`. Strong `a46c2a164b19ddecd90ed15f1d3ce8211669165c801cacbe577efc2922aa1443`. Release `56e92b79bc8cb687480541cf4f0ccb43aee040fee2d87c5ecee54c8e4e509f8a` at `2026-11-05T23:41:31.879760+00:00`. No owned GPU work remains or future grant.

[All timing rows as CSV](HC-NEXT-WEIGHTS-COMPONENT-R769-TIMINGS.csv).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r769-hc-next-weights-component/`.
The initial unittest wildcard collected zero tests and exited5. Direct invocation of the four affected reader test programs then passed; the failed discovery remains retained. R767 include-order failure also remains failed. No checker or numerical tolerance was relaxed.
