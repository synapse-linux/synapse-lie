<!-- SPDX-License-Identifier: MIT -->
# Original multi attention candidate

The [current source conversion](CUDA-PLE-ATTN-SOURCE.md) specializes existing
preparation/pooling constants and makes serial storage select the BF16 operand
order already used here. Multi numerical chunk order stays. New dispatch is
uncompiled/unrun; historical qualification below retains its original scope.
Builds and tests remain postponed.

The subsequent [matrix-input source increment](CUDA-ATTENTION-MATRIX-SOURCE.md)
uses complete Q/K/P fragments, BF16 matrix shared operations and V preparation
before QK. BF16 K follows the original two-exchange PTX; KV8 now restores
complete raw-code/scale conversions, final-register FP32x2 dequantization,
original Q/P vector reads and retired raw-space reuse for P. Current generated
acceptance remains open. These source changes are uncompiled/
unrun and do not inherit the historical qualification below.

Current serial storage and multi now share the complete original merge input,
register/shared conversion and packed output source, including KV8 H32.
The existing `(rows,2)` four-warp launch and reactive ownership stay. The legacy
standalone merge remains separate. This source is uncompiled/unrun and does
not inherit earlier component results; [current scope](CUDA-ATTENTION-MERGE-SOURCE.md).

## Additive block and deferred-layer composition

`lie_cuda_attn_multi_binding` ABI1 holds the immutable HOST row/position loans
and sealed DEVICE tables. New block/deferred-layer entry points derive the
four primitive descriptors from the existing enclosing block; no duplicated
numeric configuration is accepted. Existing structures and entry points retain
their layouts and behavior. The block keeps the HC-produced sums and ordered
FP32 split-K output when selected. Decode uses full-cohort scratch; valid old
prompt/tiled blocks are explicitly refused by this new path.

Submission follows input projection, multi prep/pool, each sparse stream's
score/selection, multi chunks/merge, gate, output projection and candidate check.
The enclosing layer retains first HC, attention, second HC, MoE pairs and final
candidate check. The new MoE remains deferred to the next HC. No allocation,
new thread/stream, CPU wait, HTTP, table upload or state publication is added.
The caller still owns device identity, sealing and completion/drain retention.

Whole validation also covers DEVICE tables, the full per-stream pool-status
prefix, every HOST description/position and every layer/stream cache loan
against both HCs, projection/gate, MoE, residual/status and optional profile
spans. An incoming deferred branch may reuse later numerical scratch, but may
never overlap retained tables, positions, caches or their HOST descriptions.
Canonical extents are shared with existing layer checks; alias exemptions use
roles rather than equal addresses. Refusals occur before submission. Any partial
submission failure preserves the output pending descriptor and requires all
loans to remain alive until actual drain/completion.

Four focused CTests pass in GCC Debug, Clang Release and ASan/UBSan/LSan.
The new fixture covers BF16/KV8, capacities128/8192/262144/1048576, one/three
streams, two table layers, mixed dense/sparse ends, BF16/FP32-slice output,
both MoE modes, incoming/no incoming branch, guard/no guard at block level,
every submission failure boundary and outer/HOST/late-cache/status aliases.
It checks refusal before any callback and preservation of descriptors/pending
output. These are HOST metadata/order controls using opaque fake addresses;
they perform no GPU/model arithmetic, residency fit or performance measurement.
[Source-bound commands and all retained preparation failures](benchmarks/2026-10-05/model-cycle/attention-multi-composition-host-qualified.json).

The subsequent [original-cycle model graph](CUDA-QWEN-MULTI-GRAPH.md) now owns
retained/pinned tables, checks budgets, queues exact async prefixes and selects
these entry points for decode. Seven HOST controls pass per configuration;
SDK linking and the complete128K model GPU witness remain next. The operator
GPU receipt below applies to its recorded sources/archives, not to this new
graph integration. No new throughput comparison is admitted.

The additive C17 `cuda_attn_multi.h` contract composes the original
`attn_multi.layer` sequence from TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788:

1. Prep all rows/31 head groups with two warps, resolving absolute positions,
   stream IDs and K/V/scale/index-key cache pointers from sealed row tables.
2. Pool each stream with one warp and grid
   `(streams,max_segment_rows/4+2)` when QSA is enabled by capacity.
3. Score/select each stream whose end/4 exceeds512. Queries and scratch use
   that segment's row offset, its own position/cache and its own context end.
   Wholly dense streams leave IDs/counts/sparse scratch untouched.
4. Run chunks for all rows/two KV heads with four warps, then merge for all
   rows/two KV heads with four warps. The merge covers16 padded heads/256
   channels per KV group and masks the12 actual heads. Each row selects dense
   or sparse keys from its absolute position, independently of other streams.

The chunk bound is the maximum stream end, clipped to2051 when QSA is enabled.
Partial strides use the original `ceil(min(capacity,2051)/512)` (1..5). The
current admission contract conservatively borrows the preceding five-chunk
scratch capacity even for smaller allocations; the used packed partial prefix
has the original stride. Removing this extra unused reservation remains part
of the full workspace review, not an accepted memory-performance equivalence.

The existing single-state entries remain available. Numerical prep/pool/chunk
bodies are factored into forced-inline device helpers; multi dispatch resolves
the tables before invoking them. The old single-state merge remains separate.
The new merge retains chunk order and FP32 reduction/normalization before BF16
output/H32 writeback. The multi chunk now uses the current original BF16
kWidth2/KV8 kWidth4 dot accumulation orders. Its first BF16 mismatch and the
original compiler witnesses remain retained. Same-input whole-field GPU
comparison passes for the matrix below; selected-model integration remains
open.

## Ownership and bounds

`lie_row_tables` packs the shared HOST description. The numerical adapter
borrows its exact sealed DEVICE copies, six current cache fields per layer and
stream, and immutable HOST position-loan descriptors. Common primitive
descriptors cover the whole cohort with context==capacity solely as an admission
bound; per-stream numerical score/selection calls use actual segment ends.
First-stream common cache/position bindings must match the selected table
layer. All required selected cache loans describe their exact used extents.
The current candidate supports text positions with BF16/KV8 and the fixed
Q24/KV2/D256/indexQ4/D128/ratio4/budget2048 geometry. MTP/vision compute stays
with its separate fork; their metadata constructor proof is separate.

Whole validation precedes first submission. It checks every common span,
extended U32[streams] pool-status prefix, DEVICE table extent, HOST descriptor,
position and selected cache binding/alias across all streams/layers. Host
metadata must be real host memory; pointed backend caches are opaque. The
caller must establish physical device identity and table sealing and serialize
all retained loans. These low-level descriptors do not establish that identity
or implement an asynchronous lifetime owner themselves.

Additional LIE position/finite/status checks remain explicit work. Pool/row/
selection status resets and the attention plan are bookkeeping outside the
four original numerical kernels. A pool failure suppresses the affected
stream's attention; prep failure suppresses the cohort. Partial cache writes
are dirty candidates, with no rollback promise. Retain every HOST/DEVICE/cache/
scratch/guard loan through actual completion or failure drain. No CPU model
arithmetic, allocation, worker, HTTP, wait, state commit or publication occurs.
The existing shared reactive owner remains responsible for admission, retained
loans, completion and acceptance. Model graph/session selection is still open.

## Current qualification

Dedicated `.158` native-attn-multi-equal-input-r5/capsule8329931bca5e5496 finishes0
for all8 arms: one-unit SDK correction, private facade build, ordinary and
upstream fault/recovery controls, plus memcheck/initcheck/racecheck/synccheck.
The facade links the actual three numerical archives, recompiling only C
metadata/diagnostic code. One numerical archive changes;81 others remain
byte-identical. Twelve compiled diagnostic C layouts/all141 offsets agree.
No Torch/CUDA SDK type is added to the public production ABI.

The unchanged frozen original `Step` and `attn_multi.layer` execute directly
on identical CUDA inputs; the C core performs native table packing. Thirteen
ordinary cases match248 complete fields/2,607,220,968 bytes per phase, before
and after two graph replays. Every Q/IQ, used PO/PM/PL prefix, output, score,
ID/count/sparse field and full K/V/scale/index/pooled cache is hashed, including
untouched dense scratch and cache suffixes. Inputs/positions/tables and unused
conservative scratch suffixes stay unchanged. Successful direct statuses are
zero. Actual numerical kernel order/grid/block is identical to original;
complete captured graphs retain status memsets/plan_multi and both dynamic
shared allocations separately, without asserting SASS/allocation equality.

Cases cover capacities128/1024/1536/2048/8192/262144/1048576,1..5 packed partial
strides,1/2/3 streams, BF16/KV8 (BF16 through262144), mixed dense/sparse rows,
partial pooled blocks and the long selector threshold. Each of ordinary
fault/recovery and all four CUDA tools passes the two8192-capacity mixed-stream
cases:56 complete fields/98,437,808 bytes per phase, graph refusal preserves
numerical candidates and zero-guard recovery restores every byte/zero status.
All tool summaries show zero errors; racecheck has zero warnings/hazards.
These are synthetic GPU operator controls, without model weights or throughput.

R1 failed private diagnostic compilation against CUDA13's dependency API and
was corrected in the diagnostic only. R2/R3 retained real BF16 output/partial
mismatches; full Q/IQ/cache fields already agreed. R4's unchanged-original
TTGIR/PTX records kWidth2 for both BF16 chunk dots and kWidth4 for KV8. R5
restores that current original order in multi without modifying upstream or
overwriting any failed source/artifact. The preceding single entry remains
separate. The exact comparator never adds a numerical tolerance.

[Source/artifact binding, all attempts and100 SHA-verified raw metadata/log files](benchmarks/2026-10-05/model-cycle/attention-multi-qualified.json),
[every ordinary field and actual captured graph](benchmarks/2026-10-05/model-cycle/attention-multi-fields.json).
Supervisor322512/start91727182 is absent; actual SSH launcher reaped0. Fresh
EX|NB lease device66306/inode35395086, sources/artifacts, reference STOP/
configuration and free-GPU postflight all pass. No foreign signal, dependency
installation, tuning, service activation, publication or other-host mutation.

The operator matrix is qualified. Retained/sealed async graph/session tables,
actual selected-model wiring and the complete128K model witness are next.
Broader batching/shape, workspace/shared-allocation equivalence, PLE read-ahead,
whole algorithm/performance and actual1M model gates remain open. The C numerical
entries still add no worker/stream/allocation/wait/HTTP/state commit; the shared
reactive owner must retain every loan through completion or failure drain.

### Additive mixed-capacity storage binding — HOST only

The enclosing `lie_cuda_attn_multi_storage_binding` now reaches C17 block and
deferred-layer composition without changing numerical stage order. Actual
cache loans and capacity/table metadata cannot alias QMM/gate/HC/MoE loans or
the consumed previous branch. Pending HOST output is checked before DEVICE
reset and stays unchanged on every failure/refusal.24 focused HOST executions
and612 unchanged-original comparisons pass; each configuration tests240
composed geometries and8347 injected failures. The three legacy composition
sources remain unchanged. Model/prefill/state selection and new CUDA guard
compilation/fault qualification remain. [Receipt and exact scope](CACHE-STORAGE.md).

The new `lie_cuda_attn_multi_storage` binding supplies actual per-stream HOST/
sealed DEVICE capacities without changing existing descriptor layouts. Exact
cache loans are checked in every layer. The C17 composer retains existing
stage order, fixed score stride and original compact NCH, with empty scores
when fixed extent is at most2048. No allocation/upload/thread/wait/frontier
is added; retain metadata/operands through completion or failed draining.
New CUDA integer guards precede per-stream cache access; eleven retained
numerical bodies remain SHA-identical to6d9544b.

15 focused Debug/Release/ASanUBSanLSan CTest executions and522 original HOST
comparisons pass, including90 new Step/layer mixed-capacity table/view cases.
This source-bound campaign compiles no new CUDA guard and selects no model
path. The preceding GPU operator/model witnesses do not qualify these guards.
Actual prefill and dynamic state/graph/session binding,
sealed DEVICE copy/fault qualification and fresh full-model/performance remain.
[Contract and source/artifact receipt](CACHE-STORAGE.md).

### Preceding HOST and compilation checkpoints

Four focused HOST contract tests pass in GCC Debug, Clang Release and
ASan/UBSan/LSan. Multi controls check exact per-stream score/selection views,
dense skipping, stage order, every submission failure boundary, unchanged
descriptor/refusal, current cache bindings, compact small-capacity partial
strides and late HOST/cache/status aliases. A missing position/HOST-alias
check was found and corrected; both failed preparation receipts remain under
`evidence/attention-multi-host-r1`, `-r2` and the diagnostic receipt. These are
HOST metadata/ownership controls without device/model arithmetic.

Dedicated `.158` build `native-attn-multi-build-r1`, capsulebb09e90a4ef901ff,
finishes0 for all three arms: four ARM64 Release contracts, four ARM64
ASan/UBSan/LSan contracts, and the private SDK delta. Six production units
compile with retained SDK flags. Three numerical archives change,76 preceding
archives remain byte-identical, and three new C17 archives hold shared tables,
multi contracts and composition. The actual-model binary has not selected this
new entry. No GPU kernel execution or model forward occurs in this build.
[Exact sources, commands and terminal receipts](benchmarks/2026-10-05/model-cycle/attention-multi-build-qualified.json).

Supervisor284621/start91431857 is absent and launcher reaped0. EX|NB lease
device66306/inode35395086 and fresh pre/postflight pass; source/artifact,
reference STOP/configuration and free-GPU preservation checks pass. Sources,
builds and raw evidence remain in private persistent paths. No foreign signal,
dependency installation, tuning, deployment, reference activation or other-host
mutation occurs. The first14-file upload is unused; a new15-file capsule adds
the row-table fixture required by CMake before any job is admitted.

This preceding build established compilation, not arithmetic. The later
source-bound GPU operator witness above does not automatically promote its
actual-model binary or whole-path/performance gate. Model integration and the
complete model witness remain required before comparative timings.
