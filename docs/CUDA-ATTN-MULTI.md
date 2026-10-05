<!-- SPDX-License-Identifier: MIT -->
# Original multi attention candidate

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
output/H32 writeback. Numerical equality with unchanged original multi still
requires a same-input GPU comparison; source/compile/metadata checks do not
establish it.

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

The next gates are unchanged-original equal-input GPU controls across dense/
sparse mixed streams, every intermediate/cache field and original launch
geometry, graph replay and CUDA fault tools, followed by graph/session/model
integration and the complete model witness. The full algorithm, execution,
performance and actual1M model gates remain open. Comparative timings wait.
