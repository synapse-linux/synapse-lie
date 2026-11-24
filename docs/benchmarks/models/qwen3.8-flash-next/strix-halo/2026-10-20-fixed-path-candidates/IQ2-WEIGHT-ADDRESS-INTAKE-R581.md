<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 weight-address intake — R581

CPU-only inspection of the actual reached feature-wide paired IQ2 function.
Its complete module is present exactly once in each immutable R580 executable:
saved selected R509 and the R579 SSM candidate. Their full fatbins match the
frozen plan; reuse the earlier exact function/metadata/assembly audit. No new
kernel, compilation, GPU command, model payload read or default change.

The closed R570 control assigns 24.988% of full256K prefill kernel time to
routed experts and preparation. This is family attribution, not the cost of
these weight instructions alone. R580 model results remain pending.

| Static global-load operand form | Sites |
| --- | ---: |
| Per-lane 64-bit vector address | 60 |
| Scalar base plus 32-bit vector offset | 8 |

The eight scalar-base reads already exist and must not be advertised as new.
Source-corresponding candidates for the original weight reads are four
64-bit code reads at byte offset2 and four16-bit scale reads, all with vector64
addresses. The whole function has87low/high carry instruction pairs; those
are not87proven weight-only pairs, dynamic counts, occupancy or elapsed cost.
Compiler SSA provenance of each candidate site remains to be established.

Original IQ2_XXS rows use ten66-byte blocks at K2560. Each M640 expert occupies
422400bytes. Exhaustive integer coverage checks51200row/group coordinates:
409600code bytes occur once and12800scale bytes are referenced eight times,
covering every original byte with no tail overread. Another256000comparisons
at conceptual expert IDs0/1/2/255/65535 confirm equality between the original
64-bit address and a uniform expert base plus bounded32-bit relative offset.
These IDs do not establish an actual tensor extent or expert count. No codes,
scales or floating-point values are read or altered by this integer proof.

The distinct proposal is a private paired-weight reader: one uniform64-bit
expert base/resource per gate/up tensor, bounded32-bit code/scale offsets and
unchanged lookup tables, activation gathers, WMMA/K order, LDS, masks, SwiGLU
and native BN64 fallback. Two resources add scalar setup/register costs; static
address simplification can still regress complete mixed-route latency.

Do not repeat R523 wave-owned output, R536 rounded-half staging or R390 wider
BN64 as untested ideas. This proposal changes addressing only and requires
exact dataflow, private compiler/C17 byte-envelope/actual-ABI checks, then full
raw-byte/alignment/array/FP64/graph/module qualification and charged mixed-route
timing before any model plan. No precision narrowing or requantization.

The CPU audit exits0with GPUmasked,nice10,CPUpeak77.625Cunder98C. R580 continues
unchanged under its existing keeper. No second GPU scope, reservation or future
grant is created. No measured DRAM bandwidth, occupancy or speedup claim.
[Machine/source and integer proof](../../../../../development/validation/qwen-iq2-weight-address-intake-2026-10-29.json).
