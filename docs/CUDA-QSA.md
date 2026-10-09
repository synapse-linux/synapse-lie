<!-- SPDX-License-Identifier: MIT -->
# CUDA QSA pooling, scoring and selection

The [vision MODE2 source handoff](CUDA-ATTENTION-PREP.md#vision-mode2-source-handoff--2026-10-09)
also applies to `qsa_score.cu::pool_block`: pinned `rope_axis` falls back to
`pos + DELTA` after the image length, while the current MODE2 pooling source
always reads the rope array and its C contract requires no delta span. This
does not affect selected text-only MODE0 pooling.

The [current source conversion](CUDA-PLE-ATTN-SOURCE.md) specializes pooling
rotary MODE and selected ratio4/top512/IDW2052, retaining the existing score
body and selection geometry. It is uncompiled/unrun. Historical results below
do not qualify this checkpoint; builds and tests remain postponed.
The later [shared RoPE helper](CUDA-ROPE-SOURCE.md) preserves the existing
native math sequence and binding; generated trig/FTZ acceptance remains open.

The subsequent [complete producer source](CUDA-ROTARY-PRODUCERS-SOURCE.md)
restores original partner-cache rereading, ordered four-row mean and independent
normalization/BF16 rounding before RoPE. Native four/eight-channel input vectors
and pooled output preserve public aligned4 loans; score arithmetic/layout stay.
These source changes are uncompiled/unrun and inherit no historical
qualification or measured throughput gain.

The subsequent [parallel selection source](CUDA-QSA-SELECTION-SOURCE.md)
restores the original histogram total/prefix/maximum digit algorithm and
full-prefix cutoff representation. Common integer sum/prefix helpers now use
parallel cross-warp trees; launch geometry, stable listing, guards and reactive
ownership stay. This source is uncompiled/unrun and does not inherit the
historical operator/model qualification below. Builds and tests remain postponed.

The [current algorithm restoration](ALGORITHM-PARITY.md) pools each prepared
prompt piece once, then scores/selects/attends each bounded window to its own
end. Separate pool/rows entries preserve caller-owned status, spans and stream.
All76 new GPU operator controls pass. The subsequent actual128K model campaign
also passes1944 numerical fields and19200 complete original prompt dispatch
records. Whole-path algorithm/performance gates remain open. Synthetic1M is not model1M.

The [current original-layout restoration](DGX-QSA-LAYOUT.md) uses64 score
blocks per CTA with four warps and query reuse across eight register row groups.
Scores remain byte-exact against the current original cubin through1M synthetic
positions; all existing guards and caller-owned stream/state rules remain.

The optional `lie_cuda_qsa` library implements the sparse indexer's pooling,
scoring and selection behind C17 buffer contracts. It pools newly completed
blocks, computes sparse-row scores, selects complete blocks and appends the
incomplete token tail. Query/key projection and attention reduction remain
separate ports; [Q/K/V preparation](CUDA-ATTENTION-PREP.md)
now supplies BF16/int8 cache candidates and indexer inputs. A complete attention
layer remains work.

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
passes traverse original tiles, followed by ordered listing. Native CUDA now
uses TB4096/8warps at rows>=64, TB8192/16warps below, warp-aggregated histogram
updates and tile-wide listing scans with an early stop at TOP; keys do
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


## Pool and score contract — 2026-10-02

The subsequent separate-stage entries reuse `lie_cuda_qsa_score_args` ABI1.
`lie_cuda_qsa_pool_layout/validate/guard_validate` accept whole-piece rows and
position; query, score and row-status spans must be empty. Pool enqueue resets
only pool_status and updates only newly complete pooled blocks. No whole-piece
scoring allocation is required. Rows enqueue validates the existing scoring
descriptor, resets only its row statuses and preserves the pool/status unchanged.
A pool fault suppresses all score operands; an invalid window position or
nonzero immutable upstream status marks every affected row before scoring.
The guard bit is16 in row_status. The original combined pool/score entries
retain their existing behavior and storage contract. All stages borrow the
same stream and spans until completion; partial enqueue failure requires drain.

`include/lie/cuda_qsa_score.h` adds independent ABI 1 for the model's fixed
geometry: ratio four, four query heads, index dimension 128 and rotary half 32.
Rows are 1..65535; capacity is at most 1048576; `rows <= context <= capacity`.
Budget is a positive multiple of four up to 65536. Epsilon must be finite in
[1e-20,1]. This specialization refuses other geometry rather than silently
changing a model. C17 validates full extents, alignment and all pairwise aliases
before CUDA work. Optional unused rotary spans must be empty.

| Span | Representation and role |
|---|---|
| position | Device U32 initial cache token |
| keys | BF16 `[capacity,128]`, unnormalized indexer keys |
| pooled | BF16 `[ceil(capacity/4),128]`, committed prefix plus candidate suffix |
| queries | BF16 `[rows,4,128]`, prepared indexer queries |
| scale, inv_freq | F32 `[128]` and `[32]`, immutable model inputs |
| rope | Optional I32 `[capacity,3]` absolute cache-token t/h/w history |
| delta | Optional I32 `[1]` signed text-after-image rotary offset |
| scores | F32 `[rows,ceil(capacity/4)]`, sparse rows' complete blocks only |
| pool_status | U32 `[1]`, aggregate pool/position/rotary fault |
| row_status | U32 `[rows]`, per-row score fault |

The enqueue call resets its two status arrays, pools and scores on the caller's
stream. It adds no allocation, host wait, thread or frontier publication. A
subsequent `lie_cuda_qsa_select_guarded_enqueue` reads the immutable pool and
row statuses on the same stream. Any nonzero producer word sets selector bit 4,
zeroes count/sparse and suppresses all score reads and ID writes for that row.
The original unguarded selector entry remains available with its unchanged ABI.
The new guarded validator also refuses status aliases with selection storage.

Pool status bits are: 1 invalid position window, 2 nonfinite consumed input or
intermediate/output, 4 rotary coordinate outside [0,16777215], 16 a nonzero
upstream preparation status supplied to the additive guarded score entry.
That entry checks the immutable upstream U32 extent/alignment/disjointness;
it suppresses pool and score reads/writes on failure without a CPU wait. Score status bit
8 indicates nonfinite consumed key/query, dot product or total. Invalid pool
status suppresses every score read/write; score blocks atomically aggregate only
into their row's separate status. Other valid candidate blocks may already have
been written when a pool/score fault occurs. Completion **and every status zero**
are required before any result is consumed or any state frontier is committed.
Cancellation/partial enqueue failure still requires retaining all borrowed
storage through device completion. Hardware fault recovery is not qualified.

Only blocks `[floor(p0/4),floor((p0+rows)/4))` are rewritten. The committed pooled
prefix stays byte-identical, and an incomplete final block is untouched. Its raw
keys may include tokens preceding p0. Rotary modes are ordinary cache positions,
cache positions plus a stream offset, or interleaved t/h/w axes. Axis selection
uses `j%3` and section_h/section_w bounds (model 11/10). The axes API deliberately
uses **absolute history**, so a block starting in a previous unaligned chunk
never accesses a negative chunk-local row. The eventual owner must retain that
history and its partial block across chunk boundaries and prefix restore.
A valid current token coordinate does not imply that the first completed
block's earlier anchor is valid: offset -2053 at cache position 2053 makes that
anchor -1. QSA refuses it with pool bit4, even if Q/K/V preparation succeeded.
Use consistent history/offset policy across the partial block.

Pooling follows ordered four-key F32 additions, BF16 mean, F32 RMS reduction,
BF16 normalized values and BF16 rotate-half output. Native reduction and FMA
order follow the retained compiled reference geometry; square root/division use
the corresponding CUDA instructions, sine/cosine the installed CUDA math library.
Scoring has eight contiguous dimensions per lane, sixteen-lane reductions,
ordered four-head ReLU sums and division by sqrt(128). Dense rows and score
padding are untouched. These arithmetic choices establish a numerical target;
they do not establish full-model quality or fused-kernel performance.

## Pool and score qualification

`test-cuda-qsa-score small|long|stress POOL_CUBIN SCORE_CUBIN` is an explicit leased GPU
test, never an ordinary CPU CTest. The two arguments point to bounded,
hash-recorded copies of kernels already compiled by the admitted reference.
They are used only by the test process; production LIE does not load these
artifacts or import the TensorFold runtime. The captured pool specialization is
text-with-offset (zero offset also covers ordinary text); the score specialization
has four heads, dimension 128, ratio four and budget 2048. Image-axis pooling is
checked separately with the independent GPU formula, not called binary-parity
qualification for vision.

A scalar FP64 GPU pool/score formula supplies a second independent numerical
check. Mean/norm/rotary BF16 boundaries remain explicit, and rotary angles are
F32 as in the source. Pool tolerance is `0.0078125*max(abs(reference),0.001)+1e-6`;
score tolerance is `2e-5+2e-6*abs(reference)`. Score error is checked with identical
pooled inputs to isolate it from preceding BF16 quantization. Comparisons against
the captured compiled kernels require bitwise equality, including untouched
padding. Selected IDs/counts/flags/statuses also match the independent GPU heap
oracle from the selection tests.

Fourteen small/long cases cover 1/7/33 rows, no completed block, zero keys, a
dense/sparse transition, unaligned chunks and 256K/1M positions in all three
rotary modes. Three additional stress cases vary the keys' and queries' binary
exponents, testing accumulation order outside common-scale fixed-point inputs.
Chunk and repeated graph execution must preserve exact pool/scores and selected
IDs; graphs also read a subsequently invalid device position. Nonfinite raw
keys/scales/frequencies, overflowing rotary offsets, negative image axes,
nonfinite queries and committed pooled keys are refused and propagated to the
selector. Restoring inputs recovers the exact baseline. These are synthetic
operator cases without checkpoint payload reads, serving, model quality, fresh
prefill or throughput measurements.


## Pool and score native result — 2026-10-02

All **17 cases** pass on GB10: eight small, six long and three variable-exponent
stress cases. Scores match the captured compiled reference bit-for-bit in every
case. Pooling matches that reference for ordinary text and text-with-offset;
image-axis pooling is checked against FP64. Maximum absolute FP64 pool error is
zero after the required BF16 boundaries; maximum isolated score error is
**7.62939453e-06**, within the declared bound. These are the observed cases, not
an assertion of exact equality for every possible model activation.

Both original selection regression suites pass (18 cases). **18/18 CTests** pass
in local and ARM64 Debug and ASan/UBSan with leaks enabled. Small, long and stress
GPU suites each pass memcheck, racecheck and initcheck with zero errors/warnings.
The first native test build's three misleading-indentation diagnostics remain
retained as exit 2; corrected statement layout leaves the production kernels
unchanged. A final test-only capsule adds variable-exponent stress. Its only
source differences from the base qualified capsule are the two GPU test files;
CPU/core and production kernel identities remain identical.

The [verification receipt](benchmarks/2026-10-02/dgx-qsa-score/verification.json)
binds three 177-file snapshots, 26 native attempts (25 pass, one retained build
failure), 113 hash-verified evidence files and both reference cubin identities.
At **14:34:58.205441 UTC**, all 52 recorded supervisor/child identities are absent,
all snapshots are unchanged and the same lease is free. GPU/platform peaks are
54/69.4 C and minimum sampled MemAvailable is 11889721344 bytes. Admission
estimates (4096/8192 MiB) are not reservations or caps. The reference remains
loaded; coexistence and ACPI sensor limits exclude clean performance claims.
No original weight payload, `.157` action, foreign termination, install, tuning,
deployment or publication occurs. Complete attention/int8 KV, model ownership,
vision/MTP, quality and matched end-to-end performance gates remain open.
