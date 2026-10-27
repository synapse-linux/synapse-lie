<!-- SPDX-License-Identifier: MIT -->
# Native attention work and selected-artifact costs — R432

R431's one-query attention passes numerics but loses complete-operator latency
at every tested depth. This CPU-only audit prices native-four-query work removal
on all48 real R428 masks, then reattributes the unchanged selected R420 artifact's
saved R421 traces. No candidate is implemented, GPU command run, new profile or
new model throughput measured. R420/R421 remain selected; MTP remains paused.

## Preserve K/V reuse before pricing another attention variant

The native CTA packs four queries and twelve heads per KV head into48 rows,
three16-row WMMA tiles. Their query sets are `(0,1)`, `(1,2)` and `(2,3)`.
A row tile is skippable only when none of its queries has any visible key in
the current ordered16-key tile. Native union order, causal tail, future/padding
bit clipping, partial query groups and both KV-head CTAs stay unchanged.

|Depth|Native row tiles per KV|Fully masked row tiles|Masked share|QK-only total WMMA-call delta|
|---:|---:|---:|---:|---:|
|8192|4327938|112403|2.597149%|-1.298575%|
|32768|6015246|369633|6.144936%|-3.072468%|
|131072|6263778|419773|6.701594%|-3.350797%|
|262144|6157341|421547|6.846251%|-3.423125%|

These are source instruction-invocation counts, not latency or physical DRAM
measurements. Native total QK+PV work is `64 * row_tiles_per_KV` wave WMMA calls;
QK-only pruning saves `32 * fully_masked_row_tiles_per_KV`. Pruning both phases
would save twice as many calls but needs an explicit finite-V/arithmetic contract:
skipping multiplication by zero can change NaN/Inf behavior. QK-only is a separate
potential axis. Its predicate/branch/register overhead is not measured.

Logical K/V requests and CTA counts stay1.0x; their byte count is
`8192 * gathered_blocks_per_KV`, not achieved bandwidth. A direct four-query
visibility predicate would add at most128 requested mask bytes per key tile over
both KV-head CTAs. It must share an existing stage barrier and retain the native
K/V buffers; neither implementation nor no-extra-barrier proof is claimed here.

Union cardinality alone is insufficient. Two synthetic masks have the same
2049 selected blocks,513 key tiles and logical K/V bytes. Contiguous disjoint
query ranges allow768 row-tile skips; interleaving the same ranges allows zero.
The independent scalar oracle enumerates every query/head-row/key and matches
the vector analysis in168 synthetic cases, a same-union counterexample and a
262144-token tail case; eight invalid geometries are refused. All48 real masks
match the retained archive hashes, unchanged before/after bytes and qualified GPU
union/tile counters. [All48 per-call rows](ATTENTION-NATIVE-TILE-WORK-R432.csv).

## Reattribute the actual selected artifact

The three saved R421 candidate traces bind captured executable SHA256
`385d1f48932b64816f60ff446b29786c1faba31b4696d842e144a1096d27fa28`.
Their complete SHA256 values match the frozen independent review and strong
closure. Only the exact four-query indexer symbol alias is added to the retained
R417 source/geometry classifier. No unresolved dispatch or unclassified duration
remains. All prefill/decode phase totals exactly reproduce the frozen review;
kernel sum, interval union, overlap, gap and span ledgers close.

The following table is the final2048-token prefill chunk in each trace, using
kernel-duration sums. It is not unprofiled tok/s or a repeated-profile speedup.

|Family|8K ms / share|16K ms / share|256K ms / share|
|---|---:|---:|---:|
|routed experts and preparation|377.731 / 28.726%|371.723 / 27.329%|392.271 / 23.225%|
|HC projection and mixing|307.937 / 23.419%|308.584 / 22.687%|314.601 / 18.627%|
|Q8-stored SSM input projection/convolution|153.248 / 11.655%|157.241 / 11.560%|167.642 / 9.926%|
|Attention WMMA|127.465 / 9.694%|162.940 / 11.979%|232.355 / 13.757%|
|GDN PLE recurrent state|122.344 / 9.304%|120.647 / 8.870%|125.595 / 7.436%|
|Indexer score and mark|10.471 / 0.796%|15.840 / 1.165%|222.096 / 13.150%|
|Q8-stored generic dense projections|84.062 / 6.393%|87.593 / 6.440%|90.123 / 5.336%|

At8K the individual Q2-down kernel accounts for150.169ms/48 calls, selected
IQ2 feature-wide gate/up128.973ms/48 calls and native BN64 gate/up83.788ms/48
calls. Q8-stored SSM input projection accounts for153.248ms/36 calls. These
identify concrete callers to inspect; they do not assign a hardware ceiling.

Ordinary decode is represented by exactly one cold diagnostic step, established
by three once-per-layer call witnesses. At8K, Q8 dense projection is14.120ms
(41.533%) and HC7.013ms(20.629%); at256K they are14.180ms(38.034%) and
7.058ms(18.932%). This is not a sustained decode benchmark. The selected R421
unprofiled AR curve remains the performance evidence.

[Every stage, including minor families](SELECTED-STAGES-R432.csv).
[Complete phase closure including idle/overlap](SELECTED-PHASES-R432.csv).

## Decision and remaining work

Prioritize exact-shape prefill routed Q2/IQ2 and HC, then ordinary-AR Q8/HC,
using current callers and original tensor storage. Audit historical variants
before choosing one new byte/instruction-removal axis; reduced source counts
alone did not predict R431 performance. The smaller native-reuse-preserving
attention proposal remains available, without a kernel/default or speed claim.
No additional quantization is introduced. Physical traffic/ceiling is unmeasured;
logical byte budgets must be derived per proposed operator before a verdict.

Broader2300PP/37AR, original precision/task quality and serving/concurrency
remain open. A private candidate still needs CPU/ISA, full numerical/FP64,
graph/module/argument and complete-operator gates, then original-model
PP2048/TG128 corpus walks before selection. No new GPU scope or future grant.

CPU-only commands exit0, peak83.5C for the masks and68.875C for reattribution.
The last GPU release remains R431 strong9a76e76a.../released2e5c2f4....
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r432-attention-native-tile-work`.
[Receipt](../../../../../development/validation/qwen-selected-costs-native-attention-work-2026-10-27.json).
