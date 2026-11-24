<!-- SPDX-License-Identifier: MIT -->
# R625: private HC-down operand addressing, CPU/static gates complete

**Subsequent actual GPU follow-up [R626](HC-DOWN-BUFFER-QUALIFIER-R626.md) passes full numerical checks but is4.505816%slower and stays private OFF.**

The following records the earlier CPU/static preparation checkpoint: seven
tests and the full-function audit passed; GPU qualification was still open. R623 was the sole active
GPU workload at this preparation checkpoint; R584 remains selected and MTP stays paused.

## Hypothesis and exact scope

The closed R622 control profile prices HC-down at 88.020 ms per 2048-token
chunk, across 96 calls. This is profiled component time, not model throughput
or physical DRAM traffic. R624 identifies 24 static global128 load sites and
80 vector carry-address packets in the current fixed-surface kernel.

The candidate changes only the representation of those original operand
addresses: two raw buffer resources with 32-bit byte offsets replace 64-bit
per-packet global pointers. The original W and X spans are 6,553,600 and
41,943,040 bytes. Both fit signed32 offsets; these extents do not establish a
bandwidth ceiling. Payloads remain the same eight F16 values per 16-byte load.
No requantization, new precision conversion, mirror or model mutation.

M320/K10240/T2048, tile64x32/BK256/NBUF1, grid5x64, 256 threads/wave32,
the two ordered K16 FP32 chains, scale0.25, SiLU, F32 publication followed by
RN-half, both outputs and all barriers remain unchanged. Nine exact source
edits compose reversibly over the sole canonical HC-down body. The original
ggml/GSQHalo MIT notice and pin5fc881b114c1ea130f5df6a30a98be2f8d397de6
remain in the included native source; no separate copied arithmetic body.

This is a distinct address-delivery hypothesis, not a retry of R497's slower
BK128 or160x64 geometry. It has a private qualification entry only. The actual
C17 fixed-surface/span owner is reused; normal model selection is untouched.
Unsupported shapes/tails are refused before enqueue. Accepted launch failures
remain failures and never trigger a native retry.

## Actual CPU checks

Three normal and three ASan/UBSan C17/C++20 tests plus one composition test pass:

- The existing C17 envelope rejects8212 invalid bindings in each mode.
- The actual private entry is exercised with both arms, default and borrowed
  streams, the original four pointers above4GiB and grid/block arguments.
  It rejects164 invalid bindings/modes per mode before enqueue; sticky launch
  failure causes exactly one enqueue and one error query, without retry.
- Every one of39,321,600 reached 16-byte load coordinates matches the original
  independent 64-bit row/stage expression. Every original W/X packet has the
  expected coverage, with no gap; all65,536 raw half patterns are preserved.
  There are24 invalid-coordinate refusals and1280 wrong-offset/role rejections.
  This is integer/raw-bit ownership validation, not CPU model inference.
- Reverse projection restores the original body exactly. Twenty missing,
  duplicated, already-transformed or invalid-source controls are rejected.

Three additional CMake controls reject empty, wrong or mixed GPU targets before
compiler/device discovery. Every frozen R623 source and staged input is
rehashed unchanged. All local build/test/audit work has GPU visibility masked,
nice10, at most two compiler jobs and a98C CPU ceiling; peakCPU88.5C.

## Actual complete-function static comparison

The native function bytes and full metadata match the exact current R622
control image. The original descriptor's resource bytes also match; both
module-relative code entries resolve independently to the correct ELF symbols.
The first audit wrongly required the entry displacement bytes themselves to
match after module layout changed and exited1. That source and log remain
retained. Correcting only this relocation comparison passes without rebuilding
or changing either numerical function.

| Static property | Native control | Candidate |
|---|---:|---:|
| Used VGPR | 138 | 126 |
| Descriptor reserved VGPR | 248 | 248 |
| Used SGPR | 17 | 25 |
| LDS bytes | 50688 | 50688 |
| Scratch/spills | 0 | 0 |
| Kernarg bytes/pointers | 32/4 | 32/4 |
| Full-function instruction packets | 598 | 577 |
| Full-function code bytes | 3652 | 3396 |
| Vector carry-address packets | 80 | 32 |
| Global128 / buffer128 load sites | 24 / 0 | 0 / 24 |
| WMMA / CTA-barrier sites | 2 / 3 | 2 / 3 |

The byte-covered ELF audit includes every return block and excludes alignment
padding. All original arithmetic, half conversion, output-store, LDS-load/store
and barrier instruction-class counts match. Fewer used vector registers do
not imply a smaller allocation: reservedVGPR is still248, and SGPR use rises.
These are static sites/packets, not dynamic counts, measured occupancy, bank
conflicts, throughput or a speedup percentage.

## Open GPU and model gates

Require complete F32 and half arrays, guards, FP64 witnesses, changed-input
graph replays, exact loaded image/symbol identity and deliberate wrong-output
rejections. Then measure the complete operator with both order strata and
retain every slow sample. Only a qualified operator proceeds to a shared-core
original-model comparison. No numerical claim follows from these CPU tests or
from inspecting a static object. No new GPU admission precedes R623's verified
closure and release.

[Machine-readable preparation and exact resources](../../../../../development/validation/qwen-hc-down-buffer-preparation-r625-2026-10-30.json).

- [Actual configure/build/CTest exits](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/commands.json).
- [Exact seven-test log bytes](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/CTest.log.raw.json).
- [Full ELF/ISA audit](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/ISA-audit.json).
- [Source, target refusals and active-source preservation](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/self-check.json).
- [Original audit failure and bounded correction](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/descriptor-audit-correction.json).
