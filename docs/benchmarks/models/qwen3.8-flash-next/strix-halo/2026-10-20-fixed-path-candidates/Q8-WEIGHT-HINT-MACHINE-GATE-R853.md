<!-- SPDX-License-Identifier: MIT -->
# Q8 selected-control machine gate and priced saved calls: R853

**Update,2026-11-07:** actual R858/R860 builds,15 CTests,complete machine/IR
and loaded-image audits and R861 GPU qualification now pass. Latency improves
0.226%/0.588% on the two reached shapes,12/12 pairs each. Model integration and
canonical model PP/TG remain open;R757/MTP unchanged. Historical preparation
observations below retain their original scope.
[Actual result,failures and remaining checklist](Q8-WEIGHT-HINT-OPERATOR-R861.md).

The R851/R852 numerical candidate and qualifier are unchanged. This block adds
the missing complete-machine audit to its isolated build recipe and checks that
auditor against the real retained selected CU function. It does not compile or
qualify the hinted HIP kernel, run a GPU or change a model default. The original
Mini R848 remains the sole live `.157` scope.

## Actual retained machine function

The reference is R840's captured `co32.hsaco`, SHA256
`d7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c`.
The complete selected `mul_mat_vec_q8_k_cu_mode` function has SHA256
`ceebbfbd80a04fcbc8d9d3ee1c90d21a179e91d2c38c0ef10380600bbed27f8f`.
Actual local LLVM note/disassembly commands recheck all 1,032 bytes and 175
instruction packets, every return, the ABI with three pointers in 24 bytes,
wave32/CU mode, 64 threads, 2,560 LDS bytes and zero reported scratch/spills.
Used VGPR 36 and descriptor reservation 40 are distinct static facts; neither
is an occupancy measurement.

The new auditor will refuse a future rebuilt control unless its complete
function, metadata and descriptor match that reference, allowing only a checked
entry relocation. Candidate names/register counts and descriptor allocation/
instruction-prefetch fields may differ; remaining ABI, numerical modes, CU mode,
LDS and no-scratch/no-spill requirements remain fixed. The complete disassembly
must match its ELF bytes and retain original dot/float/reduction/output operations.
Every flagged global-load line is recorded. Flags alone do not identify the
weight address domain or prove cache behavior: source/IR, numerical and loaded
image checks remain required.

The real reference passes the actual auditor helpers. Sixty-one deliberate
metadata/argument/descriptor/control-function/instruction defects are refused.
Candidate records in these tests are explicitly synthetic CPU fixtures; their
acceptance does not establish that a hinted kernel has compiled or has any
particular resource allocation. An earlier batch with 59 cases also passed.

The isolated CMake recipe now requires the exact retained control image,
builds the control before the candidate, and includes the full audit as a
mandatory `ALL` target over both actual numerical objects. Six existing CPU
CTest recipes are byte-identical. Qualification uses a fresh build directory;
old audit evidence is never silently overwritten during an incremental rebuild.
The required internal configuration input is
`-DLIE_Q8_HINT_SELECTED_CONTROL_IMAGE=/absolute/path/co32.hsaco`.
CMake/CTest and full HIP compilation remain unavailable locally and **unrun**.

## Original tensor cost, reconciled with saved AR calls

These are original tensor-table bytes and the saved R842/R849 four-forward 8K
profile, not new throughput measurements. The current Q8 kernel/owner/planar
sources used for this arithmetic match the recorded R840 source inputs.

- 36 SSM groups concatenate Q8 `attn_qkv` with 10,240 rows and `attn_gate`
  with 6,144 rows: K2560/M16384, 44,564,480 distinct weight bytes/group.
- 12 attention groups concatenate Q with 12,288 rows, K with 512 rows and V
  with 512 rows: K2560/M13312, 36,208,640 distinct weight bytes/group.

All underlying tensor shapes, declared Q8 format, actual padded spans and
34-byte/K32 accounting agree. The trace contains 144/48 matching CU calls, equal
to 36/12 groups across four forwards. The independent vocabulary path fires four
times with the actual 248,320-row geometry, checking the forward divisor without
using the requested generation length. Eleven altered type/span/shape/count/
duration/divisor records are refused.

| Saved operator | Distinct weight bytes/forward | Profile ms/forward | Logical weight/time proxy, GB/s |
| --- | ---: | ---: | ---: |
| Selected Q8 CU groups | 2,038,824,960 | 8.709914 | 234.081 |
| Q8 vocabulary | 675,430,400 | 2.858577 | 236.282 |

These ratios omit activation traffic, duplicate scale requests, cache-line
transactions and all physical traffic effects. There is no pointer-to-each-
tensor runtime join or memory-counter result. The table therefore establishes
neither achieved DRAM bandwidth nor a hardware ceiling or bandwidth-bound
classification. It cannot prove a large remaining gain, rule one out or turn a
cache-policy hint into an accepted optimization.

## Actual checks and remaining order

Saved-output reconciliation verifies the real native bytes/resources, 61 audit
faults, 11 cost faults, original R852 qualifier/oracle source pins and the exact
two-edit reversible numerical composition. No kernel/entry/operand/oracle source
changes accompany this gate. Final audit/cost/review thermal peaks are 76.75 C,
51.625 C and 50.125 C, below the local 98 C ceiling; GPU visibility is masked.

- [x] Complete selected-function/ABI/descriptor audit implemented and CPU-checked.
- [x] Original tensor groups and actual saved call counts/costs reconciled.
- [x] Mandatory control-before-candidate build/audit recipe prepared.
- [x] Actual HIP/CMake build and six target CTests, including full native-control
  extraction neutrality and actual candidate resource/instruction inspection.
- [x] Original full GPU arrays/FP64, changed-input graphs and actual loaded images.
- [x] Balanced complete-operator timing: R861, both reached shapes improve.
- [ ] Separate shared-core ordinary-AR integration and canonical model comparison.

R845/R846 HC-down remains the first already-prepared numerical build after
Mini strong closure/release/external verification. R847's never-staged old plan
is stale. Q8 follows under a fresh separate scope; no parallel GPU build, new
admission, future reservation, format narrowing, normal selector or MTP change.
At 05:42:22 UTC R848 has 6/19 terminal tasks, 5 PASS and the first context
exception; runner07, keeper725898/start142118029 and server725903/start142118048
are live.

Sources: `tools/qualification/q8-weight-cache-hint-audit.py`,
`test-q8-weight-cache-hint-audit.py` and `q8_weight_cache_hint/CMakeLists.txt`.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r853-q8-weight-hint-machine-gate/`,
including final real-command/result/thermal records, `priced-saved-Q8.json`,
`native-machine-output-bytes.json`, `review.json` and `Mini-observation.json`.
Original Gufo/MIT numerical provenance is unchanged; new audit source is MIT.
