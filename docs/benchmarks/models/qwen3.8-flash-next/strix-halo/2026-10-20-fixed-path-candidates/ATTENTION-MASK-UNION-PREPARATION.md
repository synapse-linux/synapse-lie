<!-- SPDX-License-Identifier: MIT -->
# Private attention-mask union diagnostic preparation — R423

R422 identifies a conditional sparse-attention grouping tradeoff; actual
model mask overlap is still missing. This block prepares integer counters
to measure it later. It implements no new attention arithmetic or selector.
There is no production linkage, model hook, GPU launch or performance result.
The active R421 model comparison and its frozen sources are unchanged.

One C17 owner validates borrowed read-only masks, separate count buffers,
rows/context/pitch, integer/pointer overflow and aliasing. A shared C17/HIP
word helper preserves native tail insertion and visibility clipping. A
single wave counts four individual selections, two pair unions and one
four-query union per query quad. Records have seven unsigned block counts;
the caller owns their storage. No weights, Q/K/V, outputs or masks are written.
The enqueue boundary allocates nothing, waits for nothing and claims only
enqueue status. A later diagnostic hook must remain explicit and separate
from performance measurement.

Both normal and ASan/UBSan/LeakSanitizer CTests pass 11,942 checks each:
bit-by-bit independent word/count oracles, word/tail/visibility boundaries,
random patterns, short query groups, all seven counter roles and invalid
borrowed bindings. The first sanitized attempt fails because the filesystem
sandbox blocks LeakSanitizer's process inspection; that exit8/log is retained.
The exact same two test binaries pass outside the sandbox, with leak checks
enabled and no suppression. The HIP object is unchanged by this retry.

The isolated C17/HIP C++20 build targets gfx1151 with GPU visibility masked.
Actual counter metadata: wave32, at most32 threads,23 VGPR,90 SGPR, zero LDS
and zero private scratch. This is a compiled private counter, not proof of
device execution, correctness on hardware, occupancy or performance.
Local CPU peak 92.625 C stays below98 C.

Remaining gates are a complete device-counter oracle, actual loaded-module/
argument/launch checks, an opt-in original-model hook, and a fresh bounded
diagnostic window after R421 closes and its delivery decision is made.
Model-prefix inputs, parent output and unchanged numerical images must bind
that diagnostic. Counter synchronization invalidates throughput timings;
collect grouping cardinalities only. Current model overlap remains unmeasured.

No additional narrowing/quantization, attention implementation, normal
selection, MTP resumption, remote build/install/tuning or future grant.

[Conditional grouping source audit](ATTENTION-QUERY-GROUP-AUDIT.md).
[Build, checks and pending qualification](../../../../../development/validation/qwen-attention-mask-union-preparation-2026-10-26.json).
