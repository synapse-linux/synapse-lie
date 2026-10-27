<!-- SPDX-License-Identifier: MIT -->
# R459 attention input shape propagation — CPU preparation

The existing attention projection has a fixed caller shape M=13312/K=2560,
but its numerical body still reads both values as runtime arguments. The
private entry now binds those two aliases to the actual constants. All other
operations use the exact same canonical body, including original Q8-to-F16
reconstruction, ordered K16 WMMA products, normalization, RoPE, F16 KV and
dynamic token tails. No tensor or arithmetic representation changes.

The private qualification source is
`tools/qualification/attention-fixed-shape-probe.hip`, byte-identical to the
source compiled under the retained evidence directory. It includes the native
implementation first and adds one narrowly asserted template instantiation.
No normal CMake selection, model caller, benchmark or server is changed.
Its host entry reuses the existing C17 attention projection plan.

The retained parent compiler recipe is checked against the actual selected
R420 archive, not assumed equivalent. All 23 native device functions and full
metadata match both the rebuilt native control and the candidate composition;
all 11 existing public host bodies also remain exact.

| Static property | Selected native | Private fixed shape |
|---|---:|---:|
| Instruction packets | 14872 | 14789 |
| VGPR | 221 | 220 |
| SGPR | 39 | 37 |
| LDS bytes | 49152 | 49152 |
| Private/scratch bytes | 0 | 0 |
| Kernarg bytes | 160 | 160 |
| Static WMMA packets | 64 | 64 |
| Static barrier packets | 18 | 18 |

All native argument fields/offsets are preserved. The private code no longer
loads M/K; token count and all actual operand/output parameters stay live.
This is 83 fewer static packets, not a measured dynamic instruction saving,
occupancy improvement or model speedup. No DRAM ceiling is inferred.

The actual selected R421 final-chunk profiles bind 12 calls per chunk to this
family: 46.833 ms at 8K, 48.422 ms at 16K and 52.981 ms at 256K. This is
3.562/3.560/3.137% of prefill kernel time, not the whole fixed-path budget.
These are retained diagnostic costs; no R459 GPU measurement exists.

Two initial CPU failures are retained. A non-template wrapper made an existing
discarded dependent static_assert unconditional; restoring the native template
context resolves it. Unbounded objdump then printed one zero alignment word
as v_illegal beyond ELF st_size. The byte-coverage checker correctly refused;
requesting the exact authoritative ELF start/stop addresses resolves the tool
scope without weakening its checks or clipping the function.

CPU peaks are 74.125 C for the initial build, 76 C for the corrected compile,
and 50.125 C for final audit, below 98 C, with GPU visibility masked.
No source inside the frozen HC R456 scope changes. Its post-retirement full
array collection remains independent; R459 receives no GPU admission here.

## Remaining gates

Build a complete original-format QKV fixture with asymmetric gamma/inputs,
base and structured RoPE, F16 KV offsets/guards, partial token tiles and changed
input graph replay. Retain all outputs, discriminating FP64/reference checks
and negative controls. Measure the complete operator on matched operands and
both order strata before connecting this entry to a common model selector.
Normal fallback, original full256K corpus/ordinary-AR guards and model quality
remain separate. Normal R420 stays selected; MTP stays paused. No future grant.

[Machine receipt](../../../../../development/validation/qwen-attention-fixed-shape-preparation-2026-10-27.json).
