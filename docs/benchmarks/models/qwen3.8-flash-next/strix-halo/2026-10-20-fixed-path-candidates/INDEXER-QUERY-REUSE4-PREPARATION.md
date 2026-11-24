<!-- SPDX-License-Identifier: MIT -->
# Four-query key reuse preparation — R418

This is a private prefill candidate, not a selected model path or a GPU result.
R417 attributes 96.575% of the selected profile's 128K-to-256K kernel-time
increase to indexer score+mark. At 256K, score takes 152.738 ms and mark
80.211 ms per 2048-token chunk. This experiment changes scoring reuse only.

The original F32 queries, exactly widened F16 keys, ordered dot-product
expressions and original rank/mark function are preserved. The candidate
reuses each loaded key across four adjacent queries instead of two. One
generated arithmetic body serves both widths; five explicit substitutions
change only query ownership, its bound/unroll and the matching launch grid.
Production source and all 94 active R416 source pins remain unchanged.

## Actual compiled code

| Arm | Function bytes | Static packets | VGPR | SGPR | Scratch bytes | LDS bytes |
|---|---:|---:|---:|---:|---:|---:|
| native | 5212 | 741 | 115 | 86 | 0 | 0 |
| selected_pair | 8052 | 1315 | 164 | 80 | 0 | 0 |
| rebuilt_pair | 8052 | 1315 | 164 | 80 | 0 | 0 |
| reuse_four | 14980 | 2411 | 164 | 82 | 0 | 0 |

The rebuilt two-query function and all its ABI/resource metadata match
the selected R406 object exactly. Both reuse widths contain 16 global-load
packets and 128 conversion packets in the static function inventory.
The four-query function is larger and uses two more scalar registers;
vector-register allocation and zero scratch remain unchanged. Instruction
counts cover the exact ELF function extent, including return blocks and
excluding alignment padding. These counts do not measure dynamic execution,
occupancy, physical DRAM traffic or speed.

## Qualification preparation

The fixture links three distinct images: the exact current native score+mark,
the exact selected two-query float-carry object, and the private four-query
object. Static complete-image comparisons pass. Runtime loaded-image capture
is required separately when the fixture runs; it has not run yet.

The planned synthetic command covers 26 numerical cases, 41 full operand
records, causal boundaries, empty rows, each tail residue, ties, cancellation,
subnormal keys and three changed-input graph replays. Timings cover complete
score+mark at 8K/32K/128K/256K, with two warmups and 12 measured rounds at
each depth. All six three-arm orders are balanced. All 1008 timed full-array
comparisons, slow samples and the unchanged independent F32/ranking oracle
are mandatory; a favorable score-only time cannot qualify the operator.

Five focused CPU tests pass, including ASan/UBSan/LeakSanitizer and deliberate
array/ranking/log defects. Independent interval checks cover all row counts
2..1024 in 18,414 additional four-query cases, and reject four malformed
ownership rules. Local work was GPU-masked; peak CPU temperature was 91 C.

These CPU checks do not establish GPU numerical parity or performance.
The existing HC R416 model comparison remains active. Its terminal receipts
and fresh live checks are needed before a new bounded component scope.
Current selected R406 rates and all fallback paths remain unchanged.
No additional quantization, F32 narrowing, model access, GPU admission,
MTP resumption or performance-target completion is claimed.

[Preparation receipt](../../../../../development/validation/qwen-indexer-query-reuse4-preparation-2026-10-26.json).
