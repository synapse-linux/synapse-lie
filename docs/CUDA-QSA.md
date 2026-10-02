# CUDA QSA block selection

The optional `lie_cuda_qsa` library implements the sparse indexer's selection
stage behind a C17 buffer contract. It consumes precomputed F32 block scores,
selects complete blocks and appends the incomplete token tail. Pooling, indexer
score computation, rotary/KV preparation and attention itself are separate
ports; this selector does not yet implement a complete QSA attention layer.

## Geometry and ownership

`include/lie/cuda_qsa.h` declares ABI 1. Rows are 1..65535, capacity is at most
1048576 positions, and `rows <= context <= capacity`. `context` bounds this
launch, while capacity determines score stride. Budget is a positive multiple
of ratio, up to 65536 tokens; ratio is 1..32. Model geometry uses budget 2048
and ratio four. Selection at one million positions is an operator capability,
not an extension of the model's 262144-position configuration or quality gate.

Every span is caller-owned, aligned to four bytes and disjoint:

| Span | Representation |
|---|---|
| position | U32 start token, on the GPU; read anew on graph replay |
| scores | F32 `[rows,ceil(capacity/ratio)]` |
| ids | I32 `[rows,budget+ratio]` |
| counts, sparse | I32 `[rows]` each |
| status | U32 `[rows]` |

Enqueue allocates nothing, starts no thread and performs no host wait or
publication. Inputs remain immutable. Completion and zero status for every row
are required before using results; a subsequent GPU consumer must honor these
faults on the same ordered stream. Keep all spans/stream alive after partial
enqueue failure or cancellation. Graph capture borrows pointers and shapes.

An invalid dynamic `position + rows` faults the entire call with status bit 1.
A consumed sparse score that is NaN or infinite faults that row with bit 2.
Faulted rows set count/sparse to zero and leave IDs untouched. Dense scores and
unused score padding are not consumed or validated. This is numeric/position
validation, not physical GPU fault qualification or a shared completion ticket.

## Stable selection and long contexts

For row r, `end=position+r+1`, `complete=floor(end/ratio)`, and
`top=budget/ratio`. When `complete <= top`, the row remains dense, records its
full end position and does not use/write IDs. This includes an incomplete tail
up to `ratio-1` beyond the nominal budget.

Sparse rows select the top complete blocks by the pinned ordered-F32 key.
Score ties prefer lower block IDs; +0 orders above -0. Chosen blocks are emitted
in ascending **block-ID order**, expanding each to ratio consecutive token IDs.
The unfinished tail follows. At model geometry the list has at most 2051 IDs;
its allocation reserves 2052 entries.

The launch policy uses `ceil(context/ratio)`, not capacity or just the currently
consumed prefix. At up to 32768 blocks, a register-key path finds the cutoff
with 33 integer halvings. Above that bound, the MiaAI recipe's four 8-bit radix
passes traverse 4096-entry tiles, followed by ordered listing. Native CUDA uses
512-thread blocks, warp-aggregated histogram updates and block scans; keys do
not occupy a whole long-context row of registers. Explicit launch bounds limit
compiler register allocation to a launchable block. Original code and patch
identities/notices are in `third_party/tensorfold-audit.json`.

The algorithm removes the reference's register-resident long-row selection
problem. This is not evidence that fresh prefill stays constant with context:
pooling, scoring, attention, projections and state traffic still have costs.
Selection parity and eventual matched whole-model performance are separate gates.

## Qualification design

`test-cuda-qsa small|long` generates synthetic scores on the GPU. An independent
scalar GPU min-heap picks the top blocks, then sorts only the selected IDs; it
does not reuse radix cutoffs or parallel prefix scans. IDs, counts, sparse flags
and statuses must match exactly, including untouched output padding.

Cases cover dense/sparse transition and incomplete tails, model budget/ratio,
ratios 1/3/32, 1/7/33 rows, launch-bound threshold crossing with unchanged input,
256K and 1M positions. Patterns include mixed signed scores, all ties, signed
zeros, increasing scores and repeated buckets. Poisoned unused scores verify
that dense rows and inactive padding are ignored. Chunking and repeated CUDA
Graphs preserve results, including graph replay after changing device position.
NaN, positive/negative infinity and invalid/overflowing positions must refuse
with untouched IDs; restoring inputs must recover the exact result.

These tests do not execute original model weights, calculate attention outputs,
qualify long-context language quality or measure PP/TG/reactive throughput.

## Native result — 2026-10-02

All **18 cases** pass (10 small, eight long), with exact heap-oracle, chunk,
graph, fault and immutability checks. All 17 CPU CTests pass in Debug and
ASan/UBSan with leak detection, locally and on ARM64. Both GPU suites pass
memcheck, racecheck and initcheck with zero errors/race warnings.

The initial long-suite attempt exited 2 before its first case: the 32768-block
variant compiled with 255 registers per thread, making a 512-thread launch
impossible. Its source/log/result remain retained. Explicit launch bounds and
32-bit key comparisons inside the 64-bit threshold search correct this; the
new immutable capsule passes both full suites and all sanitizers. Resource
inspection reports 128 registers and a 16-byte stack for that largest short
variant, versus 40 registers and zero stack for tiled selection. These counts
are not latency or speedup measurements.

The [verification receipt](benchmarks/2026-10-02/dgx-qsa-select/verification.json)
binds both 171-file capsules, all 20 native attempts (19 pass, one retained
failure), and 84 hash-verified evidence files. Postflight at **13:55:51 UTC**
verifies all 40 recorded supervisor/child identities absent, both capsule hashes
unchanged and the same lease free. GPU/platform peaks are 48/63.4 C, minimum
sampled MemAvailable is 13179252736 bytes. The existing reference remains loaded;
ACPI observations and 4096/8192 MiB admission estimates have their usual scope,
not per-core CPU proof, memory reservations/caps or clean performance isolation.
