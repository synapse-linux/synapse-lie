<!-- SPDX-License-Identifier: MIT -->
# Selected HC MoE issued-work instrumentation — R498 preparation

No new GPU execution, normal-build change or measured speedup. Selected R482
remains at the retained R483 corpus-walk rates: 1691.384 PP/27.768 ordinary AR
at 2K, 1560.429/27.781 at 8K. The current selected trace attributes
306.242926 ms/184 calls, 5.960591% of full 8K prefill, to the MoE half-output
register-even producer. HC as a whole is 23.991765%. After the neutral R495
scale fold and negative R497 reuse tile, separate this producer's work before
choosing another numerical mechanism. P05 and 2300 PP/37 AR remain open.

Six private per-wave wall-clock marks delimit five intervals:

| Marks | Issued-work scope |
|---|---|
| 0 to 1 | Injection/gate preparation, routed/shared expert accumulation, existing barrier |
| 1 to 2 | Residual update, norm square/partial reduction, existing barrier |
| 2 to 3 | Final norm scale, normalized half publication and odd-stream LDS, existing barrier |
| 3 to 4 | Next-injection dot products and wave partials, existing barrier |
| 4 to 5 | Final ascending-wave fold and stores issued by threads 0 through 3 |

Only wave 0 performs the last fold. Retain distributions for each of the eight
wave positions, alongside all-wave distributions and unresolved zero-tick
counts. The other seven waves' final intervals are not useful fold work.
Intervals overlap across waves and CTAs: never sum them into kernel/model
latency. Compiler anchors do not drain outstanding stores. These measurements
cannot by themselves identify stalls, physical DRAM, occupancy or a hardware
ceiling. All original four CTA barriers and arithmetic tokens remain.

## Static and host qualification

All 23 normal HC functions and complete metadata match selected R482. All 11
parent functions in the private module match, too. The module adds one marked
function and one calibration function; the linked executable contains the exact
audited image. The SSM diagnostic reuses the extracted marker, calibration body
and host file/span owner: all 25 old/new SSM functions and complete metadata
are equal. No public model ABI, core/session/KV state, reactive owner, normal
selector, dtype or quantization changes.

| Role | Static packets | VGPR | SGPR | LDS bytes | Explicit ABI | Timer reads | CTA barriers |
|---|---:|---:|---:|---:|---|---:|---:|
| Selected producer | 2945 | 91 | 38 | 20992 | 112 bytes / 16 arguments | 0 | 4 |
| Marked producer | 3043 | 92 | 44 | 20992 | 120 bytes / 17 arguments | 6 | 4 |
| Clock calibration | 24 | 7 | 6 | 0 | 12 bytes / 2 arguments | 2 | 0 |

Scratch and both spill counters are zero. Actual producer launch is
256 threads/wave32, one CTA per row; inherited metadata permits up to 1024.
That maximum and these register counts do not prove achieved occupancy.
The marker span has 98,352 words plus two 16-word guards, covering at most
2049 rows. The entry rejects overlap with any borrowed numerical span and
preserves the allowed exact INJECT/NEXT alias.

Thirteen focused CTest cases pass, including actual-entry/graph recorders,
HC/SSM file lifetimes, negative reader controls and inherited numerical-review
regressions. ASan/UBSan/LSan run outside ptrace with leak detection enabled.
The clock entry separately checks the two allowed iteration counts, actual
one-wave launch and error/refusal behavior. All 98,352 marker indices are
bijective. Build and tests are GPU-masked, nice10, at most two jobs, CPU98C.

The initial ABI audit caught an unnecessary 2D grid lookup adding hidden
dispatch arguments. A row-only marker fixes it before device execution; the
initial module, failed audit and hashes remain retained. The calibration ABI
is the actual 12-byte layout, not an assumed padded 16-byte layout. An added
negative SSM test also corrected its expected archive size: failed samples
are deliberately saved before validation. Actual failed test exits remain.

## Remaining GPU gates

Reuse the full existing HC numerical fixture: 96 complete array pairs,
independent FP64 witnesses, two in-place continuations, zero/asymmetric/tail
cases, three changed-input graph replays and complete timed output checks.
Bind the actual 16 control and 17 candidate graph arguments, functions,
256-thread geometry and whole loaded module. Retain all 32 timestamp records,
guards and unused tails. Host-only checks do not satisfy these device gates.

Before interpreting intervals, validate the shared serial integer clock work
against its independent affine-composition CPU oracle. Eight alternating
short/long rounds include two warmups; every measured slope must agree with
HIP event differences within 10%, and events must fit the host envelope.
Complete-operator instrumentation perturbation must be within 5% in aggregate
and within 10% for every measured pair. These are instrument-admissibility
bounds, not a minimum optimization-gain threshold. A failed bound preserves
numerical/raw evidence but leaves interval interpretation unqualified.

Freeze the complete synthetic window, then fresh boot/registry/KFD/model-stat/
storage/RAM/CPU gates, bounded own groups, collection/hash, independent review,
full saved-array replay, strong closure, release and two external scans.
Leases remain owner-waived and unoperated. No model inference, payload hash,
remote build/install/tuning/cleanup, MTP resumption or future grant is implied.

[Source identities, actual tests, images and remaining gates](../../../../../development/validation/qwen-hc-moe-stages-preparation-2026-10-28.json).
