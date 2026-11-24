<!-- SPDX-License-Identifier: MIT -->
# Sparse attention query-group audit — R422

CPU-only source/ownership analysis. No candidate kernel is implemented,
compiled, timed or selected. The active R421 comparison is unchanged.

The selected R406 last-256K diagnostic chunk spends 232.814135 ms in
12 sparse WMMA attention calls (13.712% of kernel time). This is saved
R407/R417 attribution, not new throughput or an estimate of speedup.
Current attention headers, launcher and C17 planner match the recovered
provider source receipt; the actual attention archive member is identical
in selected R406 and candidate R420. The observed symbol is the four-query,
16-key, packed-head, late-V instance. This audits the reached path.

The selected CTA packs four queries times twelve query heads for one KV
head into three 16-row tiles. It gathers the union of their masks, then
applies each query mask before softmax. Mask compaction already occurs
once per CTA and is shared across its twelve heads; the second KV-head
CTA repeats it. The scalar-decode split scanner is a different path.
Repeated per-head/per-split compaction must not be proposed as a missing
prefill feature. A smaller query group trades fewer masked matrix terms
against more CTAs and repeated K/V requests.

One query would occupy twelve live rows of a 16-row tile; two queries
would occupy twenty-four rows of two tiles. Both are 75% row utilization,
versus 100% for the current four-query group. The current static asserts
and C17 planner admit four-query packing only: changing a launch argument
does not implement either proposed variant.

For one KV head and a group containing U selected-or-tail blocks:

    tiles = ceil(U / 4)
    row_blocks = ceil(12 * queries_in_group / 16)
    QK WMMA wave calls = 16 * row_blocks * tiles
    PV WMMA wave calls = 16 * row_blocks * tiles

The following fixed-256K cases are synthetic masks, each with exactly
512 causal selections per query. They include the actual incomplete-tail
rules and tile rounding. Percentages count source WMMA wave invocations;
they are not kernel latency or model PP predictions. Logical K/V bytes
count predicate-live requests, not DRAM traffic, misses or a bandwidth limit.

| Common selected blocks across four queries | Proposed queries/CTA | Source WMMA-call delta | Logical K/V request ratio |
|---:|---:|---:|---:|
| 0 | 1 | -66.537% | 1.0010 |
| 0 | 2 | -33.203% | 1.0005 |
| 128 | 1 | -58.833% | 1.2318 |
| 128 | 2 | -28.058% | 1.0775 |
| 256 | 1 | -46.521% | 1.6011 |
| 256 | 2 | -19.834% | 1.2006 |
| 384 | 1 | -23.704% | 2.2865 |
| 384 | 2 | -4.593% | 1.4292 |
| 512 | 1 | +33.075% | 3.9981 |
| 512 | 2 | +33.333% | 2.0000 |

With almost disjoint masks, one-query packing cuts source matrix work
by about two thirds with nearly unchanged logical K/V requests. With
identical masks, it increases matrix work by about one third and requests
almost four times as much K/V. This is a conditional grouping hypothesis,
not a universal improvement or a selected context cutoff. Actual current
model union cardinalities are not captured in these profiles; a historical
source comment is not substituted for that missing observation.

All 25 synthetic overlap cases preserve the complete ordered visible-key
sequence across one/two/four-query layouts. Twenty-four ownership cases
enumerate 1,308,672 query/head/dimension output cells, including short
tails and incomplete query groups. Independent identical/disjoint-mask
closed forms agree. These are integer/layout checks, not floating-point
attention equivalence. Compaction changes which keys share a 16-key tile:
online-softmax rescaling and WMMA accumulation boundaries can change bits.
The selected source already converts scaled Q/probabilities to F16; this
audit adds no conversion and does not certify the parent as full F32.

After the R421 decision, a separate shared-body grouping experiment would
need complete numerical oracles against the native route and FP64, sparse/
dense/empty/tail/tie cases, true loaded-module/launch identity and complete
operator timings across overlap patterns. Actual model output/quality and
matched PP2048/TG128 must be checked before any selector change. Preserve
native fallback and existing precision, and keep ordinary decode/MTP out
of this prefill-only proposal. No extra GPU window or future grant follows.

CPU peak 77.250 C under the 98 C local guard.
All 21 frozen R421 method sources remain exact; no measured execution was changed.

[All 75 source-work rows](ATTENTION-QUERY-GROUP-SOURCE-WORK.csv).
[Source, archive and validation receipt](../../../../../development/validation/qwen-attention-query-group-audit-2026-10-26.json).
