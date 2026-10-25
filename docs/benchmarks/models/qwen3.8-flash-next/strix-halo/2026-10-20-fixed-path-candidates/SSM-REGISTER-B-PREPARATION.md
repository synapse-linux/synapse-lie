<!-- SPDX-License-Identifier: MIT -->
# SSM direct B-fragment delivery preparation

The subsequent [complete GPU component](SSM-REGISTER-B-COMPONENT.md) now passes
numerical/graph/module gates but regresses 122.414% and remains unselected.
The following retains the original preparation checkpoint.

This is source/CPU/ISA preparation only. No GPU correctness, timing, model
integration or default change is claimed. The current recovered R374 normal
profile attributes154.648674 ms / 36 calls (12.588% of prefill kernel time) to the
original-Q8 SSM input projection/convolution. Older qualified R192 markers place
the matrix-loop issued-work interval above the epilogue interval; they are not
summed across waves or reassigned as current physical stall/bandwidth shares.

## One delivery hypothesis

The private BM256/BN128/BK2/eight-wave instance reads the existing F16 input
fragment at its wave consumer, bypassing B LDS publication/read and global
lookahead. Original Q8 A fetch/decode, per-accumulator ordered K16 WMMA,
four-tap convolution/history, tail stores, boundary kernel, geometry and80
source CTA barriers remain. No new weight quantization, activation narrowing,
packing, mirror, CPU model work, thread or stream. The current normal Q8-to-F16
matrix operand reconstruction is inherited, not introduced here.

This is different from R155's input-late path, which kept B in LDS but removed
its global lookahead, or R194's A-row serial schedule, which reread B from LDS.
Fixed M/K, bounds, BK1/BK4, resident tiles, register-A, compact-A, token reuse
and wave partitions have separate retained evidence and are not rerun here.

Per K64 CTA, native cooperative B global loads are16,384 logical bytes; direct
lane requests are262,144 bytes, including duplicated lane-half and wave reads.
Native B LDS publication16,384 B and lane reads262,144 B disappear. The unique
F16 payload and original Q8 A payload are unchanged. Actual cache/DRAM traffic
and bandwidth are unmeasured. Any reduction in instructions or LDS can lose
to those additional global requests.

## Static and CPU gates

| Property | Selected native | Private direct B |
|---|---:|---:|
| Device threads / wave | 256 / 32 | 256 / 32 |
| VGPR/thread | 220 | 250 |
| LDS bytes/CTA | 49152 | 36864 |
| Private scratch / spills | 0 / 0 | 0 / 0 |
| Static instruction packets | 3877 | 4322 |
| Matrix instructions and CTA barriers | Native | Same counts |
| Weight format and activation words | Original Q8_0 / existing F16 | Identical |

All 23 native device bodies, ABI and resource metadata plus all public host
entries in the affected module are byte-identical to the retained recovered
parent. One private entry is added; it is not registered in normal bench/server
or model policy. The smaller LDS allocation still has the native36864B epilogue
floor: no second resident block or occupancy gain is claimed.

The C17 coordinate helper is used by the actual private device entry. Its
independent CPU reference reconstructs native cooperative B publication and
compares25,067,520 consumer coordinates, including898,560 zero-tail cases, per
normal/sanitized CTest. Three deliberately changed token/K/tail controls are
discriminated. All four vector words and eight half words per vector retain
identical source addresses. ASan/UBSan/LSan pass; no GPU numerical evidence.

The initial compiled variant passed mapping but emitted1328 B/thread private
scratch and481 compiler-reported VGPR spills. Its complete image, source,
metadata and failed audit are preserved; it was never run. The corrected
consumer computes a safe offset once, always reads valid input bytes, then
selects zero bits for inactive tokens. This avoids divergent load paths around
live accumulators; final code has zero spills but still 250 VGPR. The compiler
scheduling anchor adds no device barrier or arithmetic. No allocator cause or
performance improvement is inferred from those metadata changes.

## Remaining gates

Build the full native/private qualifier with complete arrays, independent
encoded FP64 witnesses, changed-input continuation, tail/guard/immutable-buffer
checks and actual graph functions, all explicit arguments, edges and loaded
whole module. Then one fresh bounded synthetic GPU scope may measure complete
projection plus boundary at fixed operands. Numerical parity precedes any speed
claim; a positive component still needs shared model caller/launch validation
and canonical PP2048/chunk2048/TG128 guards. Retain every slow/warm sample.

Local GPU-masked compilation and CPU tests peak at 86.5 C; no clock/fan/power tuning.
R377 is the latest externally verified release. No R378GPU admission, stage,
job, reservation, model payload access or future grant. MTPoptimization stays
paused;2300 PP / 37 ordinary AR remain open.

[Source, exact object/image resources and CPU receipts](../../../../../development/validation/qwen-ssm-register-b-preparation-2026-10-25.json).
