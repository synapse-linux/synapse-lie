<!-- SPDX-License-Identifier: MIT -->
# Isolated OpenAI reactive API increment

## Algorithmic parity roadmap — 2026-10-10

`docs/ALGORITHM-PARITY.md` is the single active checklist for the pinned,
recipe-patched MLX inference path. Its 48/48 source-file and 16/16 source-group
counts mean coverage only, not completed 1:1 parity. All five ordered
source-conversion tasks are now closed against the selected pinned path. The
remaining gates are generated-code, numerical State/logit/token, fault and
performance acceptance; this source closeout did not run them.

HC decode's logical operand-map task closed on 2026-10-10 from a current-source
read-through of TensorFold `_qmm_hcdown/_qmm_upmix` and the hash-bound static
coordinate report in `evidence/hc-bshared-20261010-r1/coordinate-report.json`.
The selected A/B operand coordinates, ordered ten-group/five-pair math, BF16
boundaries and ring-reuse dependencies match the source. This closes roadmap
item 1 only; no build or test was run in this update.

Attention/QSA/KV8's logical layout-map task closed on 2026-10-10 from a direct
read-through of the pinned `attention.py`, `attn_multi.py` and `kvquant.py`
against the current native attention, score, selection and KV math sources.
The selected Q/K/V and KV8 code/scale coordinates, four-row pool, index-head
score order, stable ascending-ID selection, incomplete tail, sparse attention
tiles, 512-key chunks and ordered partial merge have no remaining source-level
layout or operation-order discrepancy. The reference/native source hashes are
recorded in the fixed roadmap. Older PTX/address receipts were not treated as
evidence for changed source. This closes roadmap item 2; the separate
RoPE/normalization item 3 is closed below. No build, test, model run or GPU
work was done.

RoPE and normalization equations closed on 2026-10-10 by comparing the current
pinned `_prep_row`/`_pool_block` and MODE0 position path with `attn_prep.cu`,
`qsa_score.cu`, `rope_math.cuh`, `triton_f32.cuh` and `bf16_vector.cuh`.
Partner selection, position/frequency mapping, reduction and reciprocal/
epsilon placement, libdevice-family sine/cosine calls, FMA signs and BF16/F32
boundaries correspond for the selected text path. Image MODE1/MODE2 stays out
of scope. This closes roadmap item 3 only; generated-code/FTZ and numerical
acceptance are still deferred. No build, test, model run or GPU work was done.

The selected caller-to-owner handoff task closed on 2026-10-10 after checking
the existing source-by-source flow evidence against the current pinned
`forward.py`, `multi.py`, `decode.py` and `graphs.py`, and the current C17
collective/forward/request owners. Startup, admission, prompt scheduling,
read-ahead/staging, mixed/decode/prompt ordering, accepted State frontiers,
final-row projection, sampling and output align; reactive yields retain the
resources and frontiers required by the next source operation. The current
prompt error and commit diffs preserve the mapped boundaries. Hash prefixes
are in the fixed roadmap. This closed roadmap item 4. No build, test, model run
or GPU work was done.

## Selected source-algorithm conversion complete — 2026-10-10

Reconciled each reachable operation in the fixed profile with its pinned
TensorFold caller and current C/CUDA owner, using the existing detailed kernel,
State, staging, sampling, failure and caller-flow ledgers. The source map covers
selected dispatch/shape, operation and reduction order, precision boundaries,
State mutation and caller position; LIE reactive/resource/fault ownership is
identified separately. No selected operation remains unmapped and no
source-level algorithm or ordering discrepancy remains. The fixed conversion
roadmap is 5/5 complete. This closes source-algorithm parity only; it does not
claim generated-code identity, numerical State/logit/token equality, fault
qualification or performance. No build, test, model run or GPU work was done.

## Selected Qwen GDN binding source mapping — 2026-10-10

`qwen4_exp/cuda/gdn.cpp`'s `chain` and `replay` bindings map to the C17
`lie_cuda_gdn` validation/dispatch API. Its admitted BF16/F32 tensor roles,
head geometries, projection width, recurrent-state extent and row count are
represented by the native GDN ABI; native validation additionally checks
device spans and aliasing before dispatch. No selected valid-input operation
was missing from the binding. No build or test was run.

## Selected Qwen GDN CUDA source mapping — 2026-10-10

`qwen4_exp/cuda/gdn.cu` is represented by `kernels/cuda/gdn_decode.cu` for
the selected serial chain/replay path. The convolution, BF16 roundings,
normalization reductions, gate equations, delta update, read-out and output
sum retain the pinned operation order; LIE adds optional entry guards and a
sticky non-finite status path around those values. The native build keeps
`--fmad=false`. No selected numerical-body mismatch remains in this file; no
build or test was run.

## Selected Qwen GDN I/O binding source mapping — 2026-10-10

`qwen4_exp/cuda/gdn_io.cpp`'s `front`/`back` bindings map to the C17
`lie_cuda_gdn_io` front/back arguments and enqueue calls implemented by
`kernels/cuda/gdn_multi_io.cu`. CUDA tensor roles, front window/stream inputs,
output planes, geometry and back epsilon map to the native spans; C validation
adds device ownership, loan extent and mutable alias checks before launch. No
selected binding operation is missing. No build or test was run.

## Selected Qwen GDN multi-stream CUDA source mapping — 2026-10-10

`qwen4_exp/cuda/gdn_io.cu` maps to `kernels/cuda/gdn_multi_io.cu`: it retains
the per-row stream lookup, four indexed window taps, convolution/SiLU,
Q/K normalization and gate preparation, plus the back RMSNorm/output/group
sums. The native C17 launcher adds only validated span dispatch and immutable
early guards around the source math. The separate `gdn_io.cu` kernel handles
contiguous single-stream rows and is not the selected indexed-window path. No
build or test was run.

## Selected Qwen GDN I/O wrapper source mapping — 2026-10-10

`qwen4_exp/cuda/gdn_io.py` maps its optional Q/K/V/G/beta scratch creation,
returned tuple and `front`/`back` calls to the selected C17 collective owner
and `lie_cuda_gdn_io` spans. The owner supplies the same row/head extents and
keeps the wrappers' front-before-chain and back-after-chain order, including
the interior-cut prefix/suffix path. No selected wrapper operation remains
unmapped. No build or test was run.

## Selected Qwen multi-stream GDN source mapping — 2026-10-10

`qwen4_exp/cuda/gdn_multi.py` maps `Scratch`, `Tables`, `block` and `keep` to
the C17 GDN cycle/table owners: Q plus two K/V/G/beta parity banks; per-stream
SID/window tables and per-layer conv/state pointers; front → pending-row tree
fold → back; and accepted-prefix row packing with the next parity. The native
table builder emits the same linear-chain plan used by this caller. No
selected multi-stream operation remains unmapped. No build or test was run.

## Selected Qwen serial graph source mapping — 2026-10-10

`qwen4_exp/cuda/graphs.py`'s main AR path maps its `(rows, GDN parity,
context bucket)` key, 8192-based bucket, eager first-use warmup, graph capture,
replay and over-`max_rows` eager fallback to the C17 serial graph owner. Its
warm sweep covers every row count at both GDN parities and restores the saved
bank selector. C owns capture barriers, pool routing and explicit destruction;
the separate MTP graph methods remain in their assigned worktree. No selected
main-path mismatch remains. No build or test was run.

## Selected Qwen HC self-check source mapping — 2026-10-10

`qwen4_exp/cuda/hc_check.py` maps both deterministic private checks to the
native per-device qualification owners: the five HC writeback modes followed
by norm/output/group-sum byte comparisons, and the seed-2639 Q4 upmix check at
17/32 rows with and without stored up-projection. The native path retains
draw order/counts, Philox transforms, pack layouts and SM121 gating, then
caches the passed/mismatch/fallback decision per device. C adds retained
scratch and safe failure-drain ownership. No check was run during conversion.

## Selected Qwen fused HC write/norm source mapping — 2026-10-10

`qwen4_exp/cuda/hc_fused.py` maps to `kernels/cuda/hc_write_norm.cu` for the
selected D2560/S4 prompt path: ordered branch/slot/partial producers, BF16
boundaries and residual FMA, 256-column PSS reductions, inverse RMS, normalized
BF16 stores and group32 sums. Native selected constants and generic fallback
dispatch are both represented; the existing fused-source ledger records the
lowering details. This closes source correspondence only; no build or test was
run.

## Mixed end-to-end source flow — 2026-10-10

Compared `MultiDecoder.round`/`compute_mixed` with the native deferred staging
and collective layer path. Both stage decode first; the C path then performs
prompt read-ahead, waits for prompt staging reuse, copies prompt IDs and gathers
PLE before constructing shared GDN/attention tables. Both commit prompt State
before decode sampling, accept/commit decode rows afterward, then sample prompt
endings. Reactive waits keep those data dependencies and the component
precision boundaries intact. The mixed-flow checkbox is closed in [the fixed
conversion gate](SOURCE-CONVERSION-GATE.md); no build or test was run.

## Selected Qwen HC prefill upmix source mapping — 2026-10-10

`qwen4_exp/cuda/hc_upmix.py` maps to `kernels/cuda/hc_prefill_upmix.cu` for
the selected BM32/DB128/eight-warp, D2560/K320/S4 prompt path. The ordered
group-32 BF16 weight FMA/MMA chain, rounded projection conversion, gate/product
roundings, ascending stream accumulation, mixed BF16 store and grouped sums are
represented; optional UP storage and generic dispatch remain. Staging and C17
guard/loan ownership are native lowerings. This is source correspondence only;
no build or test was run.

## Selected Qwen KV cache source mapping — 2026-10-10

`qwen4_exp/cuda/kvcache.py`'s serving path maps cache dtypes/geometry and
prefix-preserving resize to the native state contract and ordered C17 cache
owner; H32 quantize/pack and attention dequantize map to `kv_math.cuh`,
`attn_prep.cu` and `attention.cu`. The only extra `KVCache.clone` call is
reachable through `State.clone`, used by TensorFold's A/B test helpers rather
than inference; it stays in the deferred test-only surface. This closes the
selected inference operations in this file, not numerical/runtime acceptance.
No build or test was run. File ledger: **21/48 closed, 27 open**.

## Selected Qwen multi-stream source mapping — 2026-10-10

`qwen4_exp/cuda/multi.py`'s no-draft/no-vision path maps admission, cache
growth/eviction, prompt pass limits/order, mixed-round dispatch, commit,
sampling and slot retirement to the shared C17 cache/prompt policies and
`lie_cuda_qwen_collective` owners. The C API splits `round` into reactive
begin/step/accept frontiers while retaining the same ordered model work and
State publication. Static comparison found no remaining operation in this
selected profile without a native owner. `_draft_all`/`_mtp`/`_picks` and
vision helpers remain assigned to their separate worktree. This closes source
correspondence only; mixed-request/runtime acceptance remains open. No build
or test was run. File ledger: **22/48 closed, 26 open**.

## Selected Qwen QMM source mapping — 2026-10-10

`qwen4_exp/cuda/qmm.py`'s selected model calls map to the affine32 C17 QMM
contract and CUDA decode/prefill kernels, the C weight pack/stack routines,
and the paired HC kernels. They preserve group-32 nibble order, `q*s + sum(x)*b`
accumulation by group, shape-based K slices with ordered reduction, and the
BF16 output boundary. The tiled HC route is selected only for decode windows
of at most 16 rows and maps to the specialized HC down/upmix kernels; ordinary
linears and prompt HC use the fragment route. `untile_words`, dequantization,
and direct non-HC use of tiled Q4 are not called by the selected forward path.
No build or test was run. Scope correction: the two NVFP4 modules and
`bf16.py` previously counted above are optional ModelOpt, not part of the
confirmed patched MLX profile, so the fixed ledger remains 48 and now reads
**23/48 closed, 25 open**.

## Selected Qwen State source mapping — 2026-10-10

`qwen4_exp/cuda/state.py`'s text inference State and window-buffer roles map to
the C17 Qwen buffer/slot and collective owners. Reset preserves
the source behavior: zero recurrent/convolution/PLE-tail and device frontiers,
restore EOS-filled PLE history and bank zero, and leave old cache rows
unreachable rather than clearing them. Kept-point restore copies the committed
recurrent bank, convolution and PLE tail, then restores history and position;
the cache prefix remains in place. `State.clone` is test/A-B-only. MTP/head
cache fields and image RoPE delta are outside this text-only conversion slice
and remain in their assigned worktree. No build or test was run. File ledger:
**24/48 closed, 24 open**.

`qwen4_exp/cuda/__init__.py` contains only `DEPTH`, `CONFIDENCE` and
`CONTEXT` constants. The first two configure the excluded MTP path; `CONTEXT`
is not consumed by this pinned package path, whose native callers pass cache
capacity explicitly. It adds no selected inference operation. No build or test
was run. File ledger: **25/48 closed, 23 open**.

`qwen4_exp/cuda/decode.py`'s text prompt and serial decode map to the C17 Qwen
prefill and serial owners: ordered prompt chunks/read-ahead, final-row sample,
full prompt commit, then one forward/sample/commit per pending token. The pinned
serial warm formula is `min(prefill_rows+18+1,capacity)` with
`keep_at=max(1,rows-1)`, followed by ordinary full prefill/first-token sample,
kept-point release and reset. The native serial warm's row count and cut now
match those source operations. MTP and image paths remain outside this fork. No
build or test was run. File ledger:
**26/48 closed, 22 open**.

## Selected Qwen engine source mapping — 2026-10-10

`qwen4_exp/cuda/engine.py`'s selected one-GPU text route uses the five-stream
`MultiDecoder`/`Scheduler`, capacity and output-limit admission, shared startup
warm, and per-request callback path. These map to the C17 collective, cache
policy, warm owner and request/stream controllers; its one-stream serial
fallback maps to the Qwen serial engine and graph/warm owners. The selected
five-stream collective warm now matches the pinned `prefill_rows+18+1` length;
its previous `+18` was one row short and is corrected in `cuda_qwen_warm.c`.
The one-stream serial warm now also matches the pinned `+19` length and
one-token-early kept cut. TP2, ModelOpt/NVFP4, EXL3, MTP and vision branches are outside this selected MLX
conversion. No build or test was run. File ledger: **27/48 closed, 21 open**.

## Selected Qwen weight-construction source mapping — 2026-10-10

`qwen4_exp/cuda/weights.py`'s MLX branch maps config and tensor-name
selection to the C17 Qwen catalogue, then preserves embedding → decoder layers
and attached PLE → mixer → head construction order. Affine4 triples, HC
down/inject stacking, GDN/attention row selection, routed experts plus shared
expert, norm convention, RoPE frequencies, EOS merging and mapped/SSD PLE
tables have native catalogue and CUDA loading owners. The Python helper bodies
for ModelOpt, EXL3, tensor-parallel slicing and MTP stay outside this profile.
No selected MLX weight-construction operation remains unmapped; this is source
correspondence only, with no build or test. File ledger: **28/48 closed, 20
open**.

## Selected Qwen family backend-selection source mapping — 2026-10-10

`qwen4_exp/__init__.py`'s selected CUDA preflight and factory route map MLX
affine4/group32 and KV dtype checks to the C config/catalogue and cache-format
admission, then select the one-GPU collective from the configured parallel
count. `no_drafts` selects depth zero; the separate-drafter rejection, MTP,
EXL3, ModelOpt, two-rank and vision branches are outside this selected profile.
The MLX runtime/kernel-fingerprint helpers do not run on this CUDA inference
path. Static comparison found no selected factory decision without a native
caller; no build or test was run. File ledger: **29/48 closed, 19 open**.

## Selected Qwen PLE n-gram source mapping — 2026-10-10

`qwen4_exp/cuda/ngram.py` maps SplitMix64 multipliers, per-order prime sizes
and offsets, divisor-rounded table rows, checkpoint-constant verification,
EOS-reset history and per-token hash IDs to `src/models/qwen_ngram.c` and the
PLE weight verifier. C's checked unsigned products match the source's signed
NumPy products over the selected token/vocabulary bounds; prime enumeration
and head ordering also match. No selected hashing or history operation remains
unmapped. Source correspondence only; no build or test was run. File ledger:
**30/48 closed, 18 open**.

## Selected Qwen KV quantization source mapping — 2026-10-10

`qwen4_exp/cuda/kvquant.py` maps the selected KV8 path to
`kernels/cuda/kv_math.cuh`, `attn_prep.cu` and `attention.cu`: bit-zero-first
H32, max-abs plus epsilon, reciprocal and floor-grid int8 codes, FP16 scales,
then midpoint dequantization to BF16 while values remain in the rotated
domain. The C path preserves the source operation order and BF16 boundary.
The optional packed-int4 branch is outside this profile. No selected KV8
operation remains unmapped; source correspondence only, no build or test.
File ledger: **31/48 closed, 17 open**.

## Selected Qwen SSD reader binding source mapping — 2026-10-10

`qwen4_exp/cuda/ssd_read.py` only chooses/builds the optional Python extension
and wraps its `read_rows` call. The selected C route uses the existing SSD
PLE gather and bounded `pread` reader, preserving the raw row bytes and error
propagation without a Python/Torch extension loader. Upstream's native
`threads=64` means at most 64 participants: the future-I/O caller plus 63
persistent helpers. The SSD C path uses one shared 64-participant fanout across
all PLE tables and dynamically claims read runs. The SSD pipeline serializes
whole gathers, matching the upstream singleton. For each batch, C now creates
the needed `min(run_count, 64) - 1` helpers and queues the complete batch before
waking workers, so the first `pread` cannot race with helper creation. A batch
with at least 64 runs uses one caller plus 63 helpers. The generic pool retains two
dispatch lanes for other callers, but they do not overlap SSD gathers. A source trace also found
the concrete per-run drag: each C run called `lie_weight_source_read_fd`, which
performs three file-identity `fstat`s around every `pread`. C now performs the
same bounded `pread` run directly and checks file identity once before and
after the gather, retaining ordinary-mutation detection. The bench default
selects 64 for this SSD profile; explicit 16-worker configuration remains
available for TensorFold's Python fallback. Local comparison scripts that
overrode the default now request 64 and record 64 in metadata. Historical
evidence remains unchanged; neither source correction has a new throughput
measurement. No build or test was run. File ledger:
**32/48 closed, 16 open**.

## Selected Qwen SSD table source mapping — 2026-10-10

`qwen4_exp/ssd_table.py` maps first-seen shard/file layout, validated tensor
spans, sorted unique row IDs, component-major adjacent reads capped at 1 MiB,
inverse-order duplicate restoration, no-op prefetch and descriptor retirement
to the C PLE SSD binding, `row_read.c` and the staged SSD pipeline. The native
TensorFold branch's 64-participant reader atomically claims the next run; C now uses
the same dynamic run assignment with one shared 64-participant pool across SSD
tables. C now issues a direct `pread` for each run and checks source identity
once around the batch instead of doing three `fstat`s per run; the throughput
effect is not yet measured. The explicit 16-worker fallback configuration
remains available. No build or test was run.
File ledger:
**33/48 closed, 15 open**.

64-participant source correction: patched `SSDTable._gather_native` passes all
coalesced runs to `ssd_read.cpp::Pool::run`, which serializes batches, grows to
`min(run_count, 64) - 1` persistent helpers, publishes the complete batch, and
dynamically claims every run. The C SSD pipeline has the same serialization,
participant count and publication barrier. Its ceiling never truncates queued
read items; after the first observed callback error, C abandons unclaimed runs
and drains callbacks already in flight, matching `Pool::work`'s
`next_.store(n_)` failure path. Helper stacks are accounted separately from
the already-counted future caller. Source-only correction; no build, test or benchmark, and earlier
receipts describe the previous source snapshot.

## Selected Qwen SSD read-ahead source mapping — 2026-10-10

The selected `ReadAhead` portion of `qwen4_exp/host_table.py` maps its
depth-two keyed lookup cache, duplicate-key suppression, oldest cached-key
eviction, and matching `gather` consumption to the per-table C17
`lie_read_ahead` queue and pipeline tickets. The C owner keeps asynchronous
completion, cancellation and bounded resource retirement; alternate mapped
HostTable and non-affine table classes in the module are outside this SSD
baseline. No build or test was run. File ledger: **34/48 closed, 14 open**.

## Selected Qwen shared Q4 pack source mapping — 2026-10-10

`tensorfold/cuda/kernels/qmm.py::pack`, called by the family Qwen group32
loader, maps its 4096-row chunks, zero padding, eight-nibble lane order and
scale/bias transpose to the native fragment pack in
`kernels/cuda/weight_pack.cu` and the C weight-preparation caller. For the
selected group32 layout the CUDA index map writes the same packed word and
parameter positions. The family calls shared `matmul` for fragment layouts;
the selected C17 QMM contract and CUDA decode/prefill kernels own that path.
`unpack` is used only by conversion/dequantization helpers, not forward. No
build or test was run. File ledger:
**35/48 closed, 13 open**.

## Selected Qwen GDN wrapper source mapping — 2026-10-10

`qwen4_exp/cuda/gdn.py` maps its shape calculation, per-window replay scratch,
`chain` call and accepted-prefix `replay` call to the C17 serial GDN binding and
the existing decode/replay CUDA kernels. The C owner supplies the same q/k/v,
gate/beta scratch planes and output/group-sum spans, retains `--fmad=false`,
and skips replay when the full window is accepted, matching the wrapper's
caller behavior. The wrapper also derives `C=(2*nk+nv)*128` and
`PW=C+nv*128+2*nv`, matching the native GDN layout. No wrapper-level
selected-path mismatch remains. No build or test was run. File ledger:
**36/48 closed, 12 open**.

## Selected Qwen shared-kernel source mapping — 2026-10-10

`qwen4_exp/cuda/glue.py` is mapped for the selected affine4/KV8 text path:
token embedding; HC writeback, normalization, activation and mix; attention
Q/K/index preparation and output gate; and affine4 PLE embedding, gate and
convolution. The native CUDA owners preserve the selected rounding boundaries,
reduction order and residual blend documented in the existing HC, attention
and PLE source records. Static source comparison found no further selected-path
correction in this file. The selected MODE0/KV8 attention preparation and the
affine4 PLE dispatch are the counted branches; image RoPE modes, MTP RMSNorm and
stream addition, TP2 MoE partials, and optional BF16-table dispatch remain
outside this baseline. No build or test was run. File ledger:
**37/48 closed, 11 open**.

## Selected Qwen multistream attention source mapping — 2026-10-10

`qwen4_exp/cuda/attn_multi.py` is mapped for the selected text path: per-row
position/stream lookup, per-stream cache pointers, pooling over complete
absolute four-key blocks, selection only for streams past the dense threshold,
shared chunk dispatch and ordered merge. The native table builder and
`cuda_attn_multi`/`attention.cu`/`qsa_score.cu` owners preserve that sequence.
Static comparison found no additional dispatch mismatch in this file. Vision
and MTP table variants remain outside this baseline; numerical/runtime
acceptance remains open. No build or test was run. File ledger:
**38/48 closed, 10 open**.

## Selected Qwen attention source mapping — 2026-10-10

`qwen4_exp/cuda/attention.py` is source-mapped for the selected KV8 text path:
512-key chunked online softmax and rescale, BF16 probability boundary, ordered
partial merge/H32 output, QSA four-row pooling, ReLU index scores, deterministic
lower-block tie selection and sparse tail. The existing CUDA owners are
`kernels/cuda/attention.cu`, `qsa_score.cu` and `qsa_select.cu`; their operand
and dispatch source records already live in the CUDA attention/QSA source
documents. Static comparison found no additional selected-path correction in
this file. Numerical/runtime acceptance remains open; no build or test was run.
File ledger: **39/48 closed, 9 open**.

## Selected Qwen forward source mapping — 2026-10-10

`qwen4_exp/cuda/forward.py` is closed for the pinned five-stream, one-GPU
physical-token-ID text path. Its embedding and layer dispatch, deferred MoE
writeback, decode/prompt mixed ordering, final projection, read-ahead/staging,
accepted-prefix commit, GDN cut and State snapshot map to the native collective,
serial and prefix owners. No remaining orchestration mismatch was found in this
selected path. MTP, vision and optional EXL3/NVFP4/TP2 branches remain outside
this baseline. This closes source correspondence only; kernel math and runtime
acceptance remain open. No build or test was run. File ledger:
**40/48 closed, 8 open**.

## File-by-file patched source conversion — 2026-10-10

`qwen4_exp/cuda/reader.py` is represented by the native Safetensors reader,
`src/models/qwen_weight_ahead.c`, and CUDA weight-source preparation. The
selected MLX path preserves index insertion order for layer read-ahead,
excludes n-gram table tensors from those queues, and releases pages after the
layer consumer. Its selected `norms_around_one` path maps the per-layer BF16 to
F32 mean, HOST classification thresholds and scale/delta selection to the
CUDA weight-preparation reducer and C17 classifier. The row/group selectors
used by weight construction are identity slices on the selected world-one
path; GDN's ordered row selection remains in its dedicated weight mapping.
No selected-path reader operation remains unmapped. No build or test was run.
File ledger: **41/48 closed, 7 open**.

`qwen4_exp/cuda/prefixes.py` now has the selected `slot_for` fork fallback
mapped in `src/cuda_qwen_collective_prefix.c`: after a busy or shorter kept
prefix cannot be forked, it selects the best idle prefix even with no free
slot. `_best`/`_longer` retain longest-prefix selection and same-slot chain
protection; `remember` retains exact-prefix replacement, oldest-entry eviction
and returns displaced idle slots to the free pool. The earlier C path could
reuse the busy State in that case. Draft/MTP resume remains a separately scoped
branch; build and tests remain deferred until conversion is complete. File
ledger: **42/48 closed, 6 open**.

`qwen4_exp/cuda/prompt_plan.py` now has both selected functions mapped to the
existing C17 capacity and prompt-policy owners. `src/prompt_policy.c` applies
integer truncation before 64-row grouping in `pass_limit`, matching the pinned
Python order at floating-point boundaries. This is source correspondence only;
no build, test or GPU run was performed under the owner's conversion freeze.
`choose` retains the SM12.1/world-one/affine4 shape gate and charges exactly
2048 additional rows to the serving estimate, with the 4096-row workspace in
the receipt; C `product()` multiplies the row count by the row-byte geometry.
File ledger: **43/48 closed, 5 open**.

## File-by-file patched source conversion — 2026-10-10

`qwen4_exp/cuda/weight_types.py` is now mapped to the native Qwen config,
catalogue, resident-weight and Q4/HC/GDN/attention/MoE/PLE contracts. The C
config reader preserves `Config.read`'s selected MLX defaults and precedence:
head-dimension fallback, rotary defaults/overrides, default HC/indexer/PLE and
n-gram fields, unique sorted PLE layer IDs, table group metadata, PLE EOS and
ordered de-duplicated stop IDs merged from config and generation sidecar.
`Config.conv_dim` and `top_blocks` use the existing native geometry/capacity
formulas. `MTPW`, draft token selection, TP/EXL3 carriers and vision execution
are outside this no-MTP, world-one text profile; `fast_prefill` and `nbytes`
have no callers in the pinned inference path. Source correspondence only; no
build or test was run. File ledger: **44/48 closed, 4 open**.

`tensorfold/cuda/sampling.py` is mapped for the selected world-one, no-MTP
call paths. Serial `Engine.sample` maps `sample_rows` to the one-stream C
sampler; `MultiDecoder.round` maps `sample_streams` to the collective
controller. The selected collective path groups streams by candidate width,
selects `top_k+8` with the pinned PyTorch CUDA top-k translation, and applies
`choose_rows` on HOST. The pinned single- and multi-block gather paths retain
equal-threshold inputs in input-index order; for this world-one profile that
is the physical token-ID order used by the C tie rule. The direct device
sampler now follows the same eight-candidate margin before its final `top_k`
filter. Greedy BF16 argmax, full-vocabulary IDs, absolute State positions,
and top-k-off one-rank nucleus mass/share/draw with the 1024-candidate
coverage check and whole-shard retry remain mapped. Tensor-parallel gathers,
draft `id_map`/probabilities and MTP callers are outside this profile. This
closes the selected sampling-file source mapping, not the broader runtime
failure/publication gate. No build or test was run. File ledger:
**45/48 closed, 3 open**.

The selected TensorFold sampling source gate is now checked: the collective's
grouped candidate widths, pinned top-k tie membership, host `choose_rows`,
absolute positions and stream commit/publication order match the selected
world-one path. Grammar masking and raw logprob capture are LIE extensions,
not source operations; their failure and retirement branches remain open in
the failure gate. No build or test was run; the 40/21 runtime/source count is
unchanged.

`tensorfold/engine/exact_sampling.py` is now source-mapped for its selected
stochastic rule: `Sampling` normalization and `min_log`; prompt-derived SHA-256
seed over physical token IDs and salt; keyed SplitMix64 uniforms; binary64
temperature scaling, ordered top-k/top-p/min-p filtering, Gumbel addition and
first-maximum choice. The existing C sampler and CUDA candidate/controller
paths own those operations. The production C worker now derives this prompt
seed only when a stochastic request omits an explicit seed; explicit seeds,
greedy requests and direct sequence `-1` entropy behavior stay unchanged.
MLX-specific candidate and nucleus helper paths are outside the selected CUDA
caller. Source-only; no build or test was run. File ledger:
**46/48 closed, 2 open**.

`tensorfold/cuda/scheduler.py` is now source-mapped for the selected concurrent
request path: `submit` creates per-request stream/output ownership; `_admit`
fills the live decoder up to its configured stream limit and isolates admission
errors; `_loop` waits while idle, owns round progression, drains completed
requests and retires terminal replies. These roles map to `lie_core_submit`,
the single device-owner worker in `src/worker.c`, the collective's bounded
per-request State slots and `lie_flow` completion/output queues. LIE keeps
bounded admission and per-stream demand instead of TensorFold's unbounded
waiting queue and caller-thread callback queue; shared executor faults and
request-local failures retain their distinct C owner paths. No selected
round/admission operation is left without a native owner. Source-only; no build
or test was run. File ledger: **47/48 closed, 1 open**.

`tensorfold/cuda/streams.py` is now source-mapped for its selected no-MTP
Qwen path. `Stream`'s immutable prompt/request settings, committed output IDs,
output limit, configured EOS stop and terminal state map to the C17 job,
sequence and flow owners. `take`'s FIFO publication of confirmed tokens and
stop-at-length/EOS decisions map to `lie_flow_commit`; the one-row `accept`
call in depth-zero rounds maps to sampling and full-row State commit. Per-round
timing/counters map to job/executor observations with their documented
executor-time scope. MTP draft/copy fields and multi-row tree acceptance stay
with the separately assigned MTP path. `PrefixCache` is not called by the
selected Qwen `MultiDecoder`; its actual prompt-prefix path is the separately
mapped `MultiDecoder._slot_for/_remember` implementation. No selected
no-MTP Stream operation remains without a native owner. Source-only; no build
or test was run. File ledger: **48/48 closed, 0 open**.

## Selected prompt segment and PLE-plane source ledger — 2026-10-10

The [prompt staging ledger](PROMPT-STAGE-SOURCE.md) now maps segment offsets,
SSD affine4 n-gram row selection, deduplicated bounded reads, three-plane
HOST/DEVICE staging and prompt ending-row selection to pinned TensorFold.
The native ending-index copy occurs earlier so its pinned HOST lifetime uses
the staging event; the integer row choice remains the same. This checks only
that source substep in the [conversion gate](SOURCE-CONVERSION-GATE.md).
Cut snapshots, State bank order, the rest of the inference path and runtime
acceptance remain open. **No build or test was run.**

## Selected mixed decode/read-ahead/prompt order — 2026-10-10

In pinned `MultiDecoder.round`, the decode `stage` precedes prompt
`_read_ahead`, which precedes prompt `stage`. For admitted immutable-text
mixed rounds the C17 owner now completes decode staging first, submits
next-piece PLE read-ahead from its own source prompt, and waits for the
previous prompt staging event before writing prompt HOST IDs or starting
their PLE gather. The original-text benchmark client waits only for decode
staging before `begin`; the generic non-text collective keeps its eager
path. This checks the selected mixed-order source substep in the
[conversion gate](SOURCE-CONVERSION-GATE.md). Segment, plane, cut and
ending-row correspondence and the complete 1:1 conversion remain open.
**No build or test was run.**

## Synthetic warmup read-ahead before staging — 2026-10-10

The C17 warm owner now retains the selected prompt and forecast windows
across reactive staging retries. It starts next-piece PLE read-ahead before
querying the previous prompt staging event, then consumes that prepared work
once at the matching `begin_absorbing`. Its selection and forecast are no
longer recomputed while the staging event is pending. This checks the
synthetic-warm source substep in the
[conversion gate](SOURCE-CONVERSION-GATE.md); the complete conversion
remains open. **No build or test was run.**

## Prompt-only read-ahead before staging — 2026-10-10

Pinned `MultiDecoder._pass` submits the next piece's PLE n-gram read-ahead
before `forward.stage` waits to reuse prompt HOST staging. The selected AR
prompt-only C17 path now derives future keys from committed history and the
current immutable piece, submits read-ahead before `stage_ready`, and avoids
resubmitting it at `begin`. A read-ahead error is retained for the matching
`begin` and then fails the selected prompt pieces through the existing
cancel/drain path. The [source ledger](STAGING-LIFETIME-SOURCE.md) records the
caller/loan order.
The benchmark clients now keep selected pieces separate from the forecast,
so result and failure bookkeeping retains the actual selected cohort.

This checks one prompt-preparation source substep in the
[gate](SOURCE-CONVERSION-GATE.md). The full 1:1 import and runtime gates
remain open.
**No build or test was run** under the owner's conversion freeze.

## Collective pinned staging reuse boundary — 2026-10-10

Pinned `forward.py::stage` waits for its preceding `Buffers.staged` event
before overwriting HOST token/PLE/last staging. The collective previously
copied new token IDs into those same HOST buffers at `begin`, even when an
earlier accepted GDN commit had returned idle before the GPU reached its
staging event. The C17 owner now queries the selected role events before
mutation, refuses a pending reuse, and exposes nonblocking staging readiness.
An unselected role does not delay the cohort. Both
benchmark clients and the synthetic warmup wait/retry at that frontier. The
[source ledger](STAGING-LIFETIME-SOURCE.md) records the exact boundary.

The corresponding prompt-preparation source substep is checked in the
[source-conversion gate](SOURCE-CONVERSION-GATE.md). The remaining prompt-preparation mapping,
remaining prompt preparation, full 1:1 import and runtime acceptance are
open. **No build or test was run** under the owner's conversion freeze.

## Selected prompt PLE HOST failure recovery — 2026-10-10

The pinned `MultiDecoder` fails all selected prompt pieces on a HOST
read-ahead/stage error and keeps a mixed round's decode windows. The C17
collective now records the selected prompt-slot mask and the read error,
cancels/releases its PLE loan, waits for already queued prompt copies on the
existing CUDA queue, discards the failed prompt batch without publishing its
State, and continues decode-only or returns idle. The HOST-comparison and
original-request benchmark clients mark those requests failed and retire
their slots. CUDA submission and numerical failures retain terminal owner
behavior. The [source ledger](PROMPT-FAILURE-SOURCE-DELTA.md) records the
boundary.

The named HOST PLE recovery substep is checked in the
[source-conversion gate](SOURCE-CONVERSION-GATE.md); the encompassing failure
path, other source boxes and 40/21 mixed source/runtime count remain open.
This code has **not** been built or tested. The owner forbids all builds and
tests until the complete 1:1 source conversion is closed.

## Final projection source mapping — 2026-10-10

The first box in the source-only conversion gate is checked: the pinned
`finish` sequence (pending writeback, STREAMS copy, prompt ending-row/PSS
gather, mixer readout, optional head QMM and BF16 logits publication) maps to
the actual native collective callers, including mixed decode/prompt order and
the no-logits prompt path. [Operation-by-operation ledger](FINAL-PROJECTION-SOURCE.md).
HC/QMM numerical bodies and all runtime acceptance remain separate open
items. No build, test or GPU work was performed for this source review; the
40/21 mixed acceptance count is unchanged.

The [prompt-stage failure source delta](PROMPT-FAILURE-SOURCE-DELTA.md) was
recorded here before the subsequent source correction above. Its wider
compute/grammar/GPU fault correspondence remains open.

## Source conversion before all testing — 2026-10-10

The owner stopped the premature C1 comparison build and explicitly forbids
all builds and tests until the selected patched TensorFold algorithmic import
is complete. The supervised `.158` build was interrupted with exit 125 before
any model/GPU arm. Its result records no GPU client, the original lease is
free, its owned supervisor/container are absent, and the source/build capsule
was removed after collecting the failed-run logs under local
`evidence/c1-stagger-b1329ee0-r1/`. No performance or numerical result came
from this attempt. The uncommitted C1 test controller was removed from tools.

The [source-conversion checklist](SOURCE-CONVERSION-GATE.md) now separates
specific remaining implementation/correspondence tasks from later numerical,
fault and performance acceptance. **No conversion checkbox was closed and no
percentage is asserted.** The 40/21 mixed acceptance count remains unchanged.

## C1 mixed-request comparison control prepared — 2026-10-10

`synapse-lie-bench --stagger-after-first-output` and the pinned Python-engine
wrapper now apply the same request-arrival boundary to the native collective
and original-request clients.
Requests after the first are absent from the scheduler's waiting count until
the first request emits a token; a first request that ends without a token
releases them so the trial can retire. The plan JSON records the schedule.
Both HOST comparison-client objects compile in ordinary and ASan/UBSan builds;
the focused wrapper-arrival, prompt-policy and benchmark-report CTests pass in
both configurations.
No CUDA build or original-weight run was made for this change. The [C1 checklist](ALGORITHM-PARITY.md#active-11-conversion-roadmap--2026-10-10)
remains **40 checked, 21 open** pending actual mixed-request admission,
State/cache and numerical comparison.

## Roadmap update: all-live grammar failure returns before C1 prompt selection — 2026-10-10

The original-request comparison client previously selected a prompt piece
after grammar preparation failed every live decode stream. Pinned
`MultiDecoder.round` returns those failed streams immediately; the next call
runs `_make_room` before another prompt choice. The decision now lives in the
shared C17 prompt policy and the client calls it. The source substep is checked in the
[active C1 roadmap](ALGORITHM-PARITY.md#active-11-conversion-roadmap--2026-10-10).
The two focused CTests and client object compile in normal and ASan/UBSan builds
(`ASAN_OPTIONS=detect_leaks=0` locally). No
original-weight mixed-request run was made; admission/State parity and the
top-level **40 checked, 21 open** count remain unchanged.
[Source receipt](../benchmarks/2026-10-10/c1-grammar-empty-source.json).

## Roadmap update: C1 scheduling source decisions are visible — 2026-10-10

The [active 1:1 checklist](ALGORITHM-PARITY.md#active-11-conversion-roadmap--2026-10-10)
now separates two checked C1 source substeps from the open multi-request
admission/State gate. The unchanged pinned Python bodies and C17 policy agree
on 16 synthetic multi-request pass-length, stable-order, ending-cap and
selected-piece forecast cases. The existing shared `_fill` decision matches
seven pinned boundaries. The two focused prompt-policy CTests pass again in
ordinary and ASan/UBSan builds (`ASAN_OPTIONS=detect_leaks=0` locally).
This records the already implemented source behavior from `56904418`,
`305bdfa1` and `95d10b48`; it adds no new inference code or GPU evidence.
The **top-level** roadmap remains **40 checked, 21 open**. The latest HC
substep is the injected down comparison in `5ee169a8`; the latest top-level
checkbox remains `f9dbaa9b`.

## Roadmap update: injected HC-down boundary qualified — 2026-10-10

Checkpoint `5ee169a8` selects the pinned Python/Triton N=324/with-inject
cubins for rows 1 and 5 and compares them with the selected native tiled
HC-down on identical synthetic inputs. All NORMED BF16 and F32 partial bits
match in bias-only, dot-only and combined arms; three original repeats per
arm are stable. This substep is now checked in the
[active 1:1 checklist](ALGORITHM-PARITY.md#active-11-conversion-roadmap--2026-10-10).
The top-level count remains **40 checked, 21 open** pending model State/logits,
other shapes, generated payload and performance.
[Exact receipt](../benchmarks/2026-10-10/hc-direct-inject-exact.json).

## Roadmap update: direct HC up/mix boundary qualified — 2026-10-10

Checkpoint `1d0e058c` compares pinned Python/Triton row-specific SM121
up/mix cubins with the selected native CUDA kernel on identical synthetic
ACT, group sums, affine4 words, scales, biases and normalized values. For
rows 1 and 5, every `MIXED` BF16 and mixed group-sum F32 bit matches; three
original repeats per shape are stable. The HC up/mix substep is now checked in
the [active checklist](ALGORITHM-PARITY.md#active-11-conversion-roadmap--2026-10-10).
At that checkpoint the top-level roadmap remained **40 checked, 21 open**;
the separate injected down boundary is qualified above. Model intermediates,
other shapes and performance remain unqualified.
[Exact receipt](../benchmarks/2026-10-10/hc-direct-upmix-exact.json).

## Roadmap update: direct HC-down boundary qualified — 2026-10-10

The [active 1:1 checklist](ALGORITHM-PARITY.md#active-11-conversion-roadmap--2026-10-10)
now shows checked and open substeps for C1 prompt scheduling and HC decode.
The exact HC-down comparator and pinned reference evidence are saved in
`150429bf`.
The top-level count remains **40 checked, 21 open**: neither parent item has
met its full acceptance criterion. The pinned Python/Triton runtime selected
different N=320/no-inject cubins for one and five rows. Using those same
original binaries, the native tiled HC-down matches every NORMED BF16 and F32
partial bit in bias-only, dot-only and combined synthetic arms at both row
counts; all 18 original repetitions are stable. The prior intermittent zeros
came from directly launching a cached cubin that Python did not select for
those `M` values. The HC-down substep is checked in the roadmap; the separate
up/mix and injected down boundaries are qualified above. Model intermediates
and other row counts remain open. No
performance conclusion follows. [Exact receipt](../benchmarks/2026-10-10/hc-direct-down-exact.json).

## C1 fill continuation moved to the shared core — 2026-10-10

The C1 comparison and original-request benchmark clients now call one C17
`lie_prompt_policy_fill_continue` decision. It retains pinned
`MultiDecoder.round/_fill` behavior: a newly joined stream stays in the
current round, a newly queued foreground request yields after the pass, and
the scheduler's held NoRoom request alone does not yield. Seven boundary
observations are checked against the unchanged Python `_fill` body; the two
focused CTests pass in ordinary and ASan/UBSan builds. Both client objects
compile. Local LeakSanitizer cannot run under ptrace, so the sanitizer CTest
used `ASAN_OPTIONS=detect_leaks=0`. No original-weight GPU or performance run
was made. C1 multi-request admission/order remains open and the active roadmap
stays **40 checked, 21 open**.
[Receipt](../benchmarks/2026-10-10/c1-fill-core-source.json).

The current [1:1 roadmap and all 21 open items](ALGORITHM-PARITY.md#active-11-conversion-roadmap--2026-10-10)
are at the top of the parity document. **40 top-level scoped items are checked;
21 are open.** The latest top-level checkbox changed in `f9dbaa9b` on
2026-10-10; the separate C1/HC substeps are listed above. The HC packed-FMA
experiment was rejected and did not change the count.

## HC decode packed-FMA experiment rejected — 2026-10-10

The pinned TensorFold HC decode PTX uses `fma.rn.f32x2` for adjacent F32
columns. An isolated SM121 native build accepted the same packed instruction,
but its SASS retained the scalar FFMA count and added static up/mix register
movement and logic. No original-weight or performance run was made. The
selected HC source was restored and the experimental capsule/build removed;
the [active roadmap](ALGORITHM-PARITY.md) stays **40 checked, 21 open**.
[Exact static receipt](../benchmarks/2026-10-10/hc-f32x2-static-rejection.json).

## C1 decode and prompt join source order — 2026-10-10

The comparison client's mixed C1 round now publishes decode samples before
updating the round-time estimate, then joins and publishes finished prompt
samples, matching the pinned patched `MultiDecoder.round` control order.
Terminal decode slots retire after prompt join to preserve the sampler's
round data. The focused C17 client-object compile exits 0. The sampling fixture
now accepts queued acceptance's immediate `IDLE` state and checks that decode
samples remain readable before prompt join; two focused HOST tests pass in
ordinary and ASan/UBSan builds (LeakSanitizer disabled under ptrace). This checks one
source-control substep; mixed-request GPU execution, scheduling decisions and
timing parity remain open. The [active roadmap](ALGORITHM-PARITY.md) is now
**40 checked, 21 open**.
[Receipt](../benchmarks/2026-10-10/c1-sample-timing-source.json).

## Selected HC decode B shared transport — 2026-10-10

The pinned patched TensorFold decode converts each affine4 B group into a
shared BF16 tile and reloads its MMA fragments with `ldmatrix.x4`. The native
selected down/up-mix kernels now do the same instead of feeding their exact
BF16 values directly from registers. A source-bound symbolic check covers
20,480 down and 40,960 up/mix B values across all ten groups. The new native
SM121 `synapse-lie-bench` build exits 0; static selected SASS gains the B
matrix loads (down 4 to 8, up/mix 80 to 120) with HMMA and async-copy counts
unchanged. One supervised C1 8K/256 original-weight run exits 0 and matches
all 256 reference IDs. Seventeen remote evidence files match their persistent
local hashes; the original lease was reacquired and two postflight scans find
no owned PID or GPU client. The maximum observed GPU temperature was 60 C.

This removes one source/transport difference but does not prove dynamic
register payload, all State/logits, mixed requests, long contexts or repeated
performance. The active 1:1 roadmap remains **39 checked, 21 open**; the HC
decode qualification box is still open.
[Exact receipt](../benchmarks/2026-10-10/hc-bshared-source-smoke.json).

## Current selected-path build and focused ownership checks — 2026-10-10

The active 1:1 roadmap is **39 checked, 21 open**. The isolated current
source was staged on the dedicated `.158` under the local lease/thermal
supervisor. The first three build admissions exited 1 before source compilation:
missing target platform, implicit CUDA architecture, then unavailable HTTP
`libuv` in a non-core configuration. The fourth admission used the native
CUDA 13 compiler, SM 12.1 and `LIE_CORE_ONLY=ON`; it exited 2 after compiling
most selected CUDA objects because serial forward still referenced the removed
collective `starts` field. The serial kept-point initializer also referenced
removed snapshot fields. Both stale bindings were removed in `2698a2dd`.
The supervised incremental build r5 exited 0 and linked native
`synapse-lie-bench` on `.158` with CUDA 13/SM 12.1; the binary SHA256 is
`3404634fd79567fe68287189bd566308ab950e63a595336abcff1b0e899df4f5`.
All supervised staging/build receipts were collected locally, including failed
exits 1/1/1/2, with no surviving owned processes or thermal violations.
No original-weight inference or performance result is claimed.

Local focused CTest now passes five HOST ownership/request cases in both the
ordinary and ASan/UBSan builds. The fixtures were updated for the two-cycle
GDN structure, queued acceptance state and serial graph resource ownership.
These checks also caught and fixed
an actual partial-create close bug: generation zero must never be settled as
a queued GDN acceptance. The HOST fixtures use inert GPU endpoints and do not
qualify CUDA arithmetic or model performance. The selected-path build/CTest
checkbox is now checked; the protocol server, numerical, GPU fault and matched
performance gates remain separate.
[Compact receipt](../benchmarks/2026-10-10/mlx-selected-current-build.json).

One later bounded original-weight C1 collective run on the current binary used
the existing physical 8K input, context 262144, chunk 2048, KV8, no MTP and
device sampling. It exited 0; all 256 generated IDs match the first 256 of
the pinned-original 2048-ID reference. The exclusive supervised window closed
with no remaining owned processes or thermal violations (observed GPU maximum
60 C). This is a short correctness witness only; it does not close another
roadmap box or establish intermediate State/logits, concurrency, 256K, faults
or repeatable throughput.
[GPU smoke receipt](../benchmarks/2026-10-10/mlx-selected-8k256-smoke.json).

## Ordered successor before GDN retirement — 2026-10-10

The active roadmap now has **38 checked, 22 open** after separating and
checking the kept-prefix snapshot/fork/resume source correspondence. Its
successful GPU reuse and failure-path qualification remains open; no new
build, sanitizer, model run or performance result is claimed.

The collective now queues GDN acceptance and its completion event, publishes
the accepted HOST State/replay metadata, and returns to IDLE while retaining
the old cycle, generation ticket, tables and fault result. A subsequent cohort
selects the other cycle and uses the same ordered CUDA stream. A nonblocking
poll on each live owner entry, including idle `step`, retires the old result;
one unsettled prior acceptance is the maximum. A failed old result poisons
the collective and pending core so dependent work cannot be published. Source
checkpoint: `95592392`; the active roadmap later reaches **37 checked, 22 open**.
The current source has not been built or tested, and no GPU value, fault-path
acceptance or throughput benefit is claimed. Build, CTest, sanitizers and
GPU/model checks remain deferred as requested.
Close refinement `bfc4c540` handles a prior acceptance whose table retirement
poisoned its cycle before `accept_poll` could report `done`: after the shared
stream drain it aborts that generation and continues with the retained bridge
and cycle owners. At that checkpoint no new roadmap box was checked;
fault/cancel source review and GPU fault-path qualification were open.
The next source fix separates an already-settled GDN result from a completion
bridge still awaiting retirement. A retry now handles only the bridge, while
checked close aborts the old generation only if that GDN result is unsettled.
It remains unbuilt. The subsequent source-ownership review splits and checks
the source part of this gate, bringing the roadmap to **37 checked, 22 open**;
actual GPU fault/cancel qualification stays open.
Checked close also marks the collective terminal before its first drain: if
cleanup later fails, the surviving handle can retry close but cannot start a
new round from partially retired ownership. This too is unbuilt source work;
the GPU fault/cancel checkbox remains open.

## Distinct acceptance wake owner — 2026-10-10

The collective now reserves a second CUDA completion bridge for GDN acceptance.
Numerical, sampling and draft frontiers retain the original bridge. Its public
borrowed FD is a Linux `epoll` descriptor watching both bridges' notice and
watchdog FDs; no extra worker or compute stream is created. Acceptance arms,
observes and retires the second bridge, with checked close retaining both
owners. The fixture now supplies real inert FDs for this source path. Source
checkpoint: `bb902005`; the active roadmap remains **34 checked, 24 open**.
At this checkpoint the collective still waited for acceptance retirement
before another cohort, so there was no overlapping execution or performance
result. Build,
CTest, sanitizers and GPU/model checks remain deferred as requested.

## Selected GDN cycle routing — 2026-10-10

The collective now retains a pointer to its selected GDN cycle for a whole
cohort. Begin, layer submission, numerical seal/poll, acceptance and failure
close use that same pointer. Successfully retired GDN cohorts alternate
between the two distinct cycle records; prompt-only rounds do not change
the selection. At this checkpoint it still waited for acceptance completion
before starting another round. Source
checkpoint: `993bde5a`. The active roadmap remains **34 checked, 24 open**:
the before-retirement successor, independent FD/wake owner and dependent
fault path are open. Build, CTest, sanitizers and GPU/model checks remain
deferred as requested; there is no new performance result.

## Two GDN cycle records — 2026-10-10

The shared GDN owner now constructs two cycles against the same pending-row
core, fixed numerical Scratch and ordered CUDA stream. Each cycle has its own
HOST control, event, binding, ticket and transient table loans. Resource
admission covers two DEVICE table sets, two pinned controls and three cached
HOST blocks per power-of-two size bin; close and output-alias checks inspect
both records. At this checkpoint the collective still selected its primary
cycle and one completion FD, so successor queueing, independent wake ownership
and fault propagation remained open. Source checkpoint: `98597923`; the roadmap
was **34 checked, 24 open**. Build, CTest, sanitizers and GPU/model checks remain
deferred as requested. There is no new performance claim.

## Queued GDN replay metadata — 2026-10-10

The GDN acceptance path now publishes frozen kept rows and scratch parity
after submitting its ordered commit and recording the event. A separate
generation ticket keeps the GPU result and table loans unsettled until the
checked poll. The shared pending core can begin a dependent cohort meanwhile,
refuses a second acceptance until settlement, and poisons dependent work if
the earlier GPU result fails. At that checkpoint the collective still had one
cycle/FD bridge and waited for that poll before another forward, so there was
no overlap or performance claim. Code checkpoint: `d96f15aa`; the roadmap was
**33 checked, 21 open**. Build, CTest, sanitizers and GPU/model checks remain
deferred as requested.

## Per-round GDN owner grouping — 2026-10-10

The GDN cycle now groups its mutable ticket, pending table view, HOST/DEVICE
table loans, acceptance counts, event and status word in `lie_cuda_gdn_round`.
The selected numerical kernels, one-queue order and checked retirement are
unchanged. This is the ownership boundary needed for a later overlapping
successor; the pending-row core and completion bridge still admit one round
at a time. Code checkpoint: `b1c8023e`. The roadmap remains **32 checked,
21 open**. Build, CTest, sanitizers and GPU/model checks remain deferred as
requested; there is no new performance claim.

## Prompt HOST State at commit enqueue — 2026-10-10

The collective now publishes prompt HOST position, PLE history and absorbed
MTP length immediately after queuing the prompt GPU commit, matching patched
`forward.commit` in both prompt-only and mixed rounds. The first checked
DEVICE completion still guards logits and first-token sampling, and the HOST
fixture now expects the committed metadata already in DEVICE. This refines an
existing checked roadmap item without changing the **32 checked, 21 open**
count. Code checkpoint: `b661fb47`. Build, CTest, sanitizers and GPU/model
checks remain deferred as requested.

## Decode HOST State at commit enqueue — 2026-10-10

The accepted decode now advances HOST position, PLE history and pending-kept
rows immediately after queuing its ordered GPU commit, matching the pinned
`forward.commit` point. The checked GDN acceptance completion still retains
the tables, counts and fault result; the collective waits for that frontier
before starting another round. The HOST fixture now expects COMMIT-stage
State publication. This source step is committed at `c15ebf05`; build,
CTest, sanitizers and GPU/model checks remain deferred as requested. The
active roadmap is **32 checked, 21 open**. Overlapped-round ownership and
whole-engine numerical/performance acceptance remain open.

## Prompt HOST State before first-token sampling — 2026-10-10

At this earlier checkpoint, the first checked DEVICE completion published
prompt position, PLE history and absorbed MTP length before sampling the
first token. It publishes once, including when decode and prompt rows share
the round; decode positions still wait for their GDN acceptance completion.
The HOST fixture now expects the updated READY-stage positions, MTP length
and failed/cancelled mixed-round state. This is source-level ordering work;
build, CTest, sanitizers and GPU/model checks remain deferred as requested.
The active roadmap is **31 checked, 21 open**. Whole-engine 1:1 and
performance acceptance remain open.

## Prompt commit before first-token sampling — 2026-10-10

At this earlier checkpoint, the selected collective queued the GPU prompt
State commit after forward and optional MTP absorption for every prompt piece.
Previously no-drafting
text waited until acceptance, after first-token sampling; patched Python
commits inside `_absorb` before `_joined` samples. Prompt-only acceptance now
used the already checked first DEVICE completion to publish HOST State, so it
does not enqueue a second status copy/event. Mixed decode keeps its GDN
acceptance frontier. The existing HOST fixture records the new source route,
but build, CTest, sanitizers and GPU/model performance checks remain deferred
as requested. The active source checklist is **30 checked, 21 open**; this
does not certify whole-engine 1:1 parity or a speedup.

## Patched-source scheduling audit — 2026-10-10

The current MLX cold loader has the pinned two-layer event/queue/prepare/drop
order at source level. The C17 prompt policy also matches the pinned
pass-limit, ordering, fill-guard, ending-row and forecast decisions. Neither
review qualifies installed weight bytes, multi-request execution or startup
memory peak. At that audit the active 1:1 checklist was 29 checked and 21 open.

At that audit, one selected decode difference remained: patched Python could
enqueue the next round after it submitted commit and advanced HOST State,
while the collective C owner waited for a second checked completion before
publishing those positions. The HOST publication has since moved to commit
enqueue; next-round overlap remains open.
The roadmap now spells out the per-round loan/fault ownership needed to remove
that delay without discarding the reactive completion path. This is a source
finding, not an attributed performance measurement. No build, test or GPU run
was performed in this audit, following the requested conversion-first order.

## Direct per-State GDN/PLE window shifts — 2026-10-10

Collective decode and prompt commits, interior GDN cuts and kept-point PLE
snapshots now call the existing direct CUDA `shift_windows` translation with
the State window, source rows and accepted `keep` value. For one State this is
the same `[old; new[:keep]]` load/barrier/store body as the previous indirect
table route and the pinned Python call. It removes three one-thread control
kernel launches per shifted window, the unused HOST start descriptors and nine
unused control slots per batch. The direct path keeps the same guarded ordered
queue and GPU loan retirement. There is no current-build or throughput
measurement yet; the source-level direct-shift item is now checked in the
active 1:1 checklist (**29 checked, 21 open**). Its GPU and timing gates remain
open. Build, CTest, sanitizers and GPU runs were deferred for this source step
as requested; `git diff --check` passed.

## Patched MLX absorbing prompt read-ahead contract — 2026-10-10

The selected MTP-absorbing collective entry now requires one forecast for
each unfinished PLE prompt piece. Previously an empty forecast disabled that
check and silently skipped the next-piece read, although patched
`MultiDecoder._read_ahead` submits it for every such piece. The original
benchmark and warm clients already pass the forecast. The active roadmap
remains **28 checked, 21 open**; this source correction has not been built or
GPU-tested under the owner's deferred test campaign.

## Collective GDN status ownership without duplicate readback — 2026-10-10

When a selected collective round has an active GDN cycle, its numerical and
acceptance polls already observe the sticky CUDA status through that cycle's
own pinned result. The completion bridge still records an event and wakes the
reactive owner, but the collective no longer copies the same four-byte status
into a second pinned result. Rounds without a GDN cycle retain that copy and
validation. The second post-commit completion frontier remains; no build,
CTest, GPU run or throughput claim is made. The active 1:1 checklist remains
**28 checked, 21 open**.

## Shared cache-prefix copy in patched MLX collective fork — 2026-10-10

The collective fork and independent serial kept-State copy now submit valid
K/V, scale, index and complete pooled prefix rows through the shared C17
cache-prefix operation already used by ModelOpt. It checks the full
source/destination layout and byte extents before
queuing any GPU copy, while preserving the pinned Python FLOOR pool boundary
and the collective's stream/order. The active 1:1 roadmap remains **28 checked,
21 open**: successful reuse, mixed-request resume and GPU/error-path ownership
still need qualification. This change has not been built or tested because the
owner postponed that campaign until source conversion is complete.

## Patched MLX collective State commit source gate — 2026-10-10

The [active 1:1 roadmap](ALGORITHM-PARITY.md) now checks the selected
collective AR cache/State commit caller order at source level. Decode GDN
accepted convolution rows, prompt GDN window shifts, staged PLE tail shifts,
position writes and completed HOST history/position updates follow the pinned
`gdn_multi.keep`/`forward.commit` frontiers. This does not establish numerical
equality for mixed requests or long contexts. The roadmap is **28 checked,
21 open**; no build, CTest, GPU command or benchmark was run.

## Patched MLX capacity source gate — 2026-10-10

The [active 1:1 roadmap](ALGORITHM-PARITY.md) now distinguishes the already
translated capacity arithmetic from installed memory acceptance. C17
`lie_capacity_get_receipt` uses the pinned `resident + max(staging, serving)`
receipt, and `lie_qwen_capacity_prompt_choose` follows the patched GB10
2048-row extra-workspace and 4096-row selection rule. The active roadmap is
**27 checked, 21 open**. Actual allocations, mapped-page residency and fit
still need qualification; this source review ran no build, CTest, GPU command
or benchmark.

## Patched MLX MoE cold-source lifetime — 2026-10-10

Selected native MoE preparation now retires each routed/shared source triple
after that projection's GPU table concatenation. Python `weights.moe` also
forms gate, up and down tables separately before `experts.make` packs and
stacks them. Ordered ReadAhead retirement keeps pending same-stream copies
valid; the concatenated tables still live through their consumers. The
[active 1:1 roadmap](ALGORITHM-PARITY.md) is **26 checked, 21 open**.
This is a source-lifetime correction; no build, CTest, GPU command or
benchmark was run, and installed peak/timing acceptance remains open.

## Patched MLX native cold-loader route checklist — 2026-10-10

The [active 1:1 roadmap](ALGORITHM-PARITY.md) now separates the selected
read-ahead name/route gate from installed weight-byte and memory-peak
acceptance. The actual collective benchmark selects the native CUDA loader;
its current/next layer queues enumerate canonical checkpoint names in
original index order and omit mapped n-gram tables, matching the pinned
`_Reader.layer_names` selection. The preceding `8a85ed83` correction also
bounds direct-reader fallback reservation to selected canonical layers.
The roadmap is **25 checked, 21 open**. This source review ran no build,
CTest, GPU command or benchmark; cold-load equivalence remains open.

## Patched MLX cold-loader selected-layer admission — 2026-10-10

The native direct-reader fallback plan now considers only canonical
`layers.{i}.` names for indices selected by the pinned Python
`_Reader.layer_names`. Previously the plan counted every `layers.*` tensor,
including extra or zero-padded names that the original read-ahead never
queued. Actual tensor preparation, the eight Reader workers and GPU kernels
are unchanged. The active cold-load roadmap item remains open for installed
weight bytes, scheduling and startup memory peak. No build, CTest, GPU run or
benchmark occurred; the owner's grouped-test deferral still applies.

## Patched MLX text reply source-order review — 2026-10-10

The [active 1:1 roadmap](ALGORITHM-PARITY.md) now checks the selected grammar,
raw-logprob and token-publication caller order at source level. Pinned
`multi._joined` and `multi.round` were compared with the concrete C17 request,
grammar, sampling and Stream owners called by `cuda-bench-original.h`. The
first-token and decode mask/capture/advance/emit boundaries agree; capture
copies its HOST token/position/row metadata at admission and keeps the GPU
logits loan through completion. The C17 grammar/probability binders and
collective benchmark preflight now reject their simultaneous use, as pinned
`FlashNextEngine.generate` does. Current-build masked values, captured scores,
mixed-request error retirement and performance remain open. No build, CTest,
GPU run or benchmark occurred.

## Patched MLX ordinary QMM 16/32-slice source path — 2026-10-10

The [active 1:1 roadmap](ALGORITHM-PARITY.md) now checks the original family
target160 split-K selection through32 for ordinary group32 decode shapes. The
C17 QMM contract sizes and validates a caller-owned F32 partial loan only when
the count exceeds8; the CUDA launcher uses the retained non-cluster numerical
body and ordered 256-thread reduction, guarded when the upstream status is
guarded. Explicit HC partials and selected cluster shapes keep their existing
routes. This is source-only: no build, CTest, GPU run or benchmark was made.
The existing contract fixture was adjusted for the new borrowed extent but
was not executed; current-build values and lifetime remain open.

## Patched MLX selected QMM source gate — 2026-10-10

The [active 1:1 roadmap](ALGORITHM-PARITY.md) now checks the selected
affine4/group32 packing coordinates and prompt/decode projection dispatch at
source level. The audited selected shapes retain HC explicit 32 slices, PLE
key/value 1/4, the output projection 8 and prefill tile0. Existing pinned
QMM numerical bodies remain unchanged. Input group-sum values, current-build
row shapes, installed packed bytes and the ordinary 16/32-slice fallback for
other shapes remain open. No code edit, build, GPU run or benchmark occurred.

## Patched MLX HC prefill source gate — 2026-10-10

The [active 1:1 roadmap](ALGORITHM-PARITY.md) now checks the selected HC
prefill arithmetic and BF16 boundaries at source level. The reviewed path
includes the guarded write/norm selection, fragment group32 down/up, BF16
activation and injection, eligible tiled up/mix, ordered stream reductions
and both self-check fallbacks. Current-build row-shape values, generated
instructions and performance remain a separate open item. This review made
no numerical source edit and ran no build, GPU command or benchmark.

## Patched MLX prefix-fork failure rollback — 2026-10-10

The selected C17 prefix-reuse path now follows `prefixes.slot_for` when a
spare fork fails during growth or cache copy: attempt to return the spare to
the free list and force-shrink it, then release the protected snapshot reference. A failed
acquire also releases that reference. The original failure is propagated if
rollback succeeds; rollback failure remains observable. This changes a
failure branch, not the successful model forward. The active 1:1 roadmap keeps
the broader prefix snapshot/reuse/resume item open. Builds, sanitizers, GPU
qualification and benchmarks remain postponed by the owner.

## Collective attention and MoE guarded enqueue — 2026-10-10

The guarded C17 wrappers for multi-stream attention, storage-backed
multi-stream attention and grouped MoE now perform one complete descriptor
validation per valid call instead of repeating it before the same enqueue.
A missing guard still reaches the guarded validator and is rejected before
submission. Numerical kernels, stage order, resource ownership and ABI are
unchanged. This is a host-side overhead reduction with no measured speedup;
GPU benchmarks and other tests remain postponed by the owner.

## Patched MLX attention operator boundary — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now separates already qualified
attention chunk/merge arithmetic from open full-model KV transitions. The
existing direct original/native equal-input CUDA comparison matches 248 fields
over 13 dense/sparse, BF16/KV8 and one-to-three-stream cases through a 1M
operator capacity. The current 8K/64K model witnesses are only C1. This source
review did not change inference code or run a new test; mixed/high-context
model acceptance and performance remain open.

## Patched MLX terminal EOS in collective comparison — 2026-10-10

The simplified collective comparison client now includes a terminal EOS in
its emitted physical IDs and token timestamps before retiring the stream.
Pinned `Stream.take` appends and emits that token before setting `done`; the
other original-profile client already uses the shared C17 Stream contract.
This fixes a comparison-output discrepancy, while grammar, logprob and full
request publication acceptance remain open. No GPU run or benchmark claim was
made for this change.

## Patched MLX collective comparison fill-round control — 2026-10-10

The comparison client in `tools/cuda-bench-collective.h` now retains one
admission and `make_room` decision across standalone prompt passes and the
first joined decode, as patched `MultiDecoder.round`/`_fill` does. It also
yields after a pass when an unadmitted queued request exists, while retaining
the original held-request distinction. The active roadmap's C1 prompt
ordering item remains open pending current multi-request execution. No GPU
run, benchmark result or performance claim follows from this source edit.

## Patched MLX QSA selected-source boundary — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now records source-level
correspondence for QSA pool, score, block selection and context-end dispatch.
The pinned source and native callers select complete ratio-four pools,
four-head scores, the 32768-block small/long policy, ordered radix/tie
selection, 4096/8 or 8192/16 long tiles, and each prompt tile's end after
whole-piece pooling. The native attention merge consumes those selected key
counts in chunk order. Current-build sparse IDs/values, generated reductions,
faults and matched high-context timing remain open. No code edit, build or GPU
run occurred in this source review.

## Patched MLX PLE history/tail source boundary — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now records selected PLE
history and tail transition source correspondence. Pinned `State` supplies
EOS-initialized history; `forward.commit` and `cut_snapshot` select accepted
token prefixes and shift `[old tail; NROW]` by `keep`. Current C17 commit and
snapshot callers select the same prefixes, and `window_shift.cu` retains the
original load/barrier/store selection. Mixed-stream rollback, resumed kept
points, cancellation and asynchronous lifetime still require current-build
qualification. This review made no source-code edit, build or GPU run.

## Patched MLX PLE arithmetic source boundary — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now marks selected affine4 PLE
embedding, gate and convolution arithmetic source-matched. Direct comparison
of pinned `glue.py` and current `ple.cu` confirms gathered group32 operands,
BF16 publication, gate and convolution reduction order, residual arithmetic
and normalized `NROW`; the existing source/PTX receipts and 8K/64K C1
State/logit witnesses support this narrow scope. N-gram history and tail
commit/rollback through all mixed and kept-point branches remain open, as do
generated-specialization and lifecycle qualification. No source code, build,
test, GPU run or benchmark changed in this review.

## Patched MLX SSD PLE selected-source boundary — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now marks the selected SSD PLE
lookup/forecast/staging order as source-matched and keeps physical read overlap,
failure/cancellation retirement and pinned-buffer GPU lifetime open. The
existing G1–G3 ledger maps `SSDTable.gather/_reads`, `MultiDecoder._read_ahead`
and `forward.stage` to the shared C17 row reader and collective caller. A
fresh source review confirms mixed rounds stage decode before forecast, then
prompt, while prompt-only passes forecast before current staging. The earlier
16 unchanged-original forecast cases remain the HOST evidence; no new build,
test, GPU run or benchmark was performed in this review.

## Patched MLX GDN collective source boundary — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now distinguishes the ordinary
collective source path from waiting/rejoining streams. A direct review of the
pinned `gdn_multi.Tables`, `gdn_multi.keep`, `forward.commit` and the current
C17 table/cycle/collective callers found corresponding segment windows,
linear-chain plans, pending K/V/gate/beta parity, accepted contiguous rows and
convolution-window commit. `tools/import-gdn-tree-kernels.py --root .` exits 0
for the complete pinned numerical tree/replay body and selected dispatch.
The existing 8K/64K C1 witnesses include a final pending row. Neither that
source check nor C1 covers native saved-operand detachment/restoration during
waits, mixed concurrent acceptance or request retirement. No new build, GPU
run or benchmark was performed for this review.

## Patched MLX GDN prompt source correspondence — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now records source-level
correspondence for prompt GDN projection/front/chain/back, interior cut,
convolution-window shift and recurrent bank selection. The pinned prompt
window indices are `row + tap`; the native buffer initializer and per-segment
front binding provide those same operands. Both pinned numerical-body source
verifiers, `tools/import-gdn-io-kernels.py` and
`tools/import-gdn-prefill-kernels.py`, exit 0 against this tree. The earlier
8K/64K C1 State/logit witnesses cover ordinary selected prefill. Current-build
GPU cut/boundary/resume and mixed-request acceptance remain explicit open
roadmap items. No model source changed and no build, GPU run or benchmark was
performed for this source review.

## Five-slot MLX pressure policy source account — 2026-10-10

The active [1:1 roadmap](ALGORITHM-PARITY.md) now separates source/metadata
pressure decisions from actual GPU request retirement. The current collective
binds the shared C17 MemoryGate/cache policy after its initial buffers and
slots, using live-memory, cache geometry, resize/reset, prefix-eviction and
ended-mask callbacks. Both original-profile benchmark clients observe ended
slots and retire them. The policy and gate source still match the hash-pinned
HOST comparison against original `MultiDecoder` and `MemoryGate`: 447 policy
records and 6144 gate operations. No new test or GPU run was made for this
source account. Current-build GPU pressure, waiting-stream resume, error
publication and full request-consumer retirement remain open.

## Patched MLX five-stream C1 64K numerical witness — 2026-10-09

The actual recipe's five-stream `MultiDecoder` and LIE's collective C1
executor also agree on one physical 65536-token prompt with 256 outputs.
All 732 current engine source files match their entries in the previously
qualified 1070-file build manifest; the native model binary was reused, and
only the observer was compiled for the 64K frontier. Both arms exit 0 with
SSD PLE, KV8, chunk2048, context262144, depth0 and matched sampling. All 692
raw State, pending-GDN and
BF16-logit fields and all 256 output IDs agree byte for byte. The 26 collected
receipts pass transport hashes. Independent postflight finds no live owned
process/group or container, a free original lease and GPU, stopped reference,
and unchanged model/source/binary identities. Native and original telemetry
record zero violations. [64K receipt](benchmarks/2026-10-09/mlx-c1-collective-state-logits-64k-r1.json).
The observers synchronize/copy GPU values, so this is numerical evidence
only. Other inputs, near-capacity context, faults, unobserved source branches
and matched repeatable PP/TG remain open.

## Patched MLX five-stream C1 numerical witness — 2026-10-09

The first current-source comparison of the recipe's actual five-stream
`MultiDecoder` against LIE's five-slot collective C1 executor passes on one
physical 8192-token prompt with 256 outputs. Both use SSD PLE, KV8,
chunk2048, context262144, depth0 and the same sampling options. Build and
observer link, native and original arms exit 0; all 692 paired raw fields are
byte-exact: 146 prompt State fields, 146 decode State fields, 144 pending GDN
fields and 256 BF16 logit rows. All 256 sampled IDs agree. Twenty-six remote
receipt files were collected with transport hashes checked. The independent
postflight finds no live process among 362 recorded own identities, all three
owned containers removed, GPU and lease free, reference stopped, and model,
1070 compiled source files and both binaries unchanged. Telemetry reports no
violation. [Exact receipt](benchmarks/2026-10-09/mlx-c1-collective-state-logits-r1.json).
The observers synchronize and copy GPU state; their times cannot be used as
prefill/decode performance evidence. Other inputs, long contexts, unobserved
branches and the full source/throughput gates remain open.

## Five-stream C1 diagnostic launcher — 2026-10-09

The C1 observer now discovers the actually admitted native slot and its GDN
pending-row identity. A new bounded `.158` controller checks the 732-file
remote source baseline, stages only five changed production files into an
isolated source tree, builds the current collective client under the existing
host-local lease, and prepares paired original/native 692-field captures.
The controller and build script parse locally; the C observer passes strict
C17 syntax against HOST CUDA declarations. This is preparation only: no
current CUDA build or original-weight comparison has run yet. The roadmap's
execution and numerical gate remains open.

## Actual five-stream C1 comparison instrumentation — 2026-10-09

The original patched MLX observer now selects `MultiDecoder` with five slots
and one live AR request; the corresponding C17 observer attaches to the native
collective benchmark. Both prepare raw prompt/decode State, all 256 BF16 logit
rows and the final GDN kept row's K/V/gate/beta operands at every linear
layer. The pending row is required because collective decode defers its fold
until the next round. The planned paired set is 692 fields. Python source and
CLI parsing, plus strict C17 HOST CUDA-declaration syntax pass. The observer
has not been linked into a current CUDA binary or run against the model; the
roadmap records that numerical acceptance separately.

## Empty collective round admission — 2026-10-09

The patched `MultiDecoder.round` can return without a runnable window while an
admitted stream waits for memory. Both native collective benchmark clients now
retain that trial, wait on the existing reactor notice with a bounded timeout
and retry admission. A lone unadmitted `NoRoom` stays an error, as in
`Scheduler._admit`. Previously both cases were fatal benchmark errors. The
selected benchmark source compiles in regular and ASan/UBSan HOST
configurations. This is a caller scheduling correction; no
CUDA/model execution or performance claim follows.

## Collective decode staging and table order — 2026-10-09

The C17 collective owner now waits for both decode and prompt staging before
creating its GDN pending-row cycle and attention pointer tables, matching the
pinned `MultiDecoder.round` order. Previously `begin` created the tables before
PLE staging finished. The HOST fixture checks that no cycle is active after
`begin` and that decode tables exist after staging. Its tiled-HC and CUDA
metadata stubs were brought up to date; the verification fixture now borrows
next-round pending rows after the delayed table creation. Nine focused CTests
pass in both regular and ASan/UBSan builds with leak detection disabled under
the current ptrace environment. Intermediate build/test failures and their
actual exits are retained in local `evidence/collective-stage-tables-host-r1/`.
No CUDA model run or performance comparison was performed.

## Patched MLX collective benchmark default — 2026-10-09

The production CUDA `synapse-lie-bench` now selects `--gdn-flow collective`
when the caller omits `--gdn-flow`, matching the patched TensorFold recipe's
five-stream `MultiDecoder` even for one AR request. Explicit eager and serial
controls remain available; ModelOpt dispatch is separate. Matched recipe runs
still set the physical context, token counts and other workload options
explicitly. A focused HOST option test passes in regular CTest and
ASan/UBSan CTest, and the collective client
object compiles in both configurations. LeakSanitizer itself cannot run under
the current ptrace environment: its failed CTest exit 8 and the subsequent
ASan/UBSan pass with `detect_leaks=0` are retained under local
`evidence/collective-default-host-r1/`. This is default-path source selection;
the current CUDA binary, State/logit equality and PP/TG are still unverified.

## Collective C1 queued-versus-held admission — 2026-10-09

The collective benchmark client now distinguishes a foreground request still
queued because its configured slots are occupied (five in the C1 recipe) from
the single request that `Scheduler._admit` holds after a below-limit `NoRoom`
result. The pinned
`MultiDecoder._fill` yields after one pass when `waiting.foreground()` sees
the former; it may continue prompt-only passes for the latter. The client now
stops admission at the slot limit and carries the held-request state through
the same logical round. Regular and ASan/UBSan HOST collective client object
builds pass. No current CUDA binary, original-weight State/logit run or PP/TG
comparison is qualified by this source correction.

## Collective C1 fill/decode round boundary — 2026-10-09

The benchmark client now follows the pinned `Scheduler`/`MultiDecoder.round`
boundary across a sequence of prompt-only `_fill` passes and the first joined
decode. It admits queued requests and calls the cache `make_room` policy once
at the start of that logical round. A second waiting foreground request ends
the fill sequence after the current pass, as in `Scheduler.arrived`; a joined
live request proceeds to decode without a second admission/growth decision.
The change is in the current five-slot collective client, not the HTTP client.
Both local regular and ASan/UBSan HOST compile-only collective targets exit 0;
the selected CUDA binary and original model were not rebuilt or run. This
closes one caller-order source discrepancy, not whole-path 1:1 acceptance.

## Patched MLX collective cold-load source connection — 2026-10-09

The five-slot `--gdn-flow collective` client now selects the same native GPU
cold-weight loader and deferred PLE table startup as the serial client. Its
capacity geometry uses five slots even for one active request, matching the
patched recipe's `streams=5` startup; the default prompt-row selection now
comes from `TENSORFOLD_PREFILL_ROWS` on both paths. This closes one source
selection gap in the actual C1 route, not the complete `MultiDecoder` algorithm
gate. The host collective client compiles with native loading enabled; focused
CPU owner CTest passes in the regular and ASan/UBSan builds. The initial
sanitizer CTest exited 8 because LeakSanitizer could not run under the current
ptrace environment; a second run with leak detection disabled passed. No CUDA
build, original-weight run, State/logit comparison or performance test was
performed. The previously estimated 70% source conversion is unchanged and
is not a measured acceptance percentage.

## Corrected patched MLX C1 executor selection — 2026-10-09

The pinned original recipe client starts TensorFold with five streams. Its
`FlashNextEngine` creates `MultiDecoder` and `Scheduler` for any stream count
above one; `draft=False` disables drafting, not this executor selection.
The original C1 round uses GDN tables, retains accepted rows between rounds,
and calls `commit(..., states=False)`. The native controls used the distinct
`--gdn-flow serial` engine. Their matching generated IDs are an output control,
not proof of whole-path 1:1 algorithm parity. The remaining source gate now
explicitly requires comparison to the native collective C1 path or a disclosed
change in reference scope.

An owned `.158` 8K/256 State/logit diagnostic retained attempts r1–r5 with
actual exit codes. r1 failed observer linking (1); r2/r3 exposed an observer
physical-capacity assertion (native 90), fixed from 262144 to 262145 cache
slots; r4 was an SSH timeout (255) before admission. In r5 the observer built
and the native arm exited 0, producing all 620 planned raw fields. The
original arm exited 1 at its serial-GDN assertion because the actual
five-stream reference used `gdn_multi.Tables`; no State/logit comparison or
performance result follows. Each admitted attempt released its original
lease and reported stopped reference, free GPU and unchanged installed model
stats. The serial-component capture partner is now configured for upstream
`streams=1, depth=0`; it has not been rerun and cannot qualify the five-stream
recipe. [Routing and failure receipt](benchmarks/2026-10-09/mlx-c1-actual-executor-routing-r1.json).

## Serial GDN source identity — 2026-10-09

The selected serial GDN update, chain and replay numerical CUDA bodies match
the pinned patched original after excluding only native guard/fault code. A
hash-pinned verifier rejects a mutated update expression; the NK16/NV48 launch
keeps the original 1024-thread-per-value-head geometry. This closes a source
body account, not generated-code, intermediate-State or throughput acceptance.
No CUDA build or GPU run occurred in this check.
[Verifier and receipt](benchmarks/2026-10-09/mlx-gdn-serial-source-r1.json).

## Current serial State/logit diagnostic source — 2026-10-09

The retained 128K observer targets the historical `lie_cuda_qwen_state_resolve`,
generic GDN guard and direct sampling entry points. The current C17 serial
request uses `lie_qcol_serial_commit`, `lie_cuda_gdn_serial_guard_enqueue` and
`lie_cuda_sampling_streams_begin` instead. A separate read-only observer now
captures committed State, the equivalent previous-row GDN input and complete
BF16 logits at these actual current entry points. Its patched-original capture
partner hooks the serial decoder's directly imported commit and captures
recurrent State after both prompt and accepted decode commits. It accepts
physical prompt/output lengths and the matched sampling
options; the historical scripts and source hashes remain intact. The proposed
first comparison is the existing 8192-ID input with 256 outputs. These new
sources have local Python CLI, C17 syntax with a CUDA API stub and diff checks
only: they have not been
compiled, linked or run on `.158`, and establish no State/logit parity or
performance result. The original lease protocol remains required for that run.
[Source hashes and validation scope](benchmarks/2026-10-09/mlx-current-state-logits-observer-source-r1.json).

## Current patched MLX 8K output control — 2026-10-09

The `67cbe72f` binary with the corrected PLE gate reduction completed one
matched-SSD original/native AR control at physical 8192 tokens, 2048 generated
tokens, KV8, chunk2048 and context262144. Both arms exited0 and all2048 IDs
matched. Independent postflight verified the original `.158` lease free, own
processes and containers absent, GPU free, reference stopped, model metadata
unchanged and all16 collected file hashes. The single native/original decode
rates were27.58/32.8 tokens/s; intermediate State/logits, fault behavior and
repeatable performance remain open. No .157 work occurred.
[Exact receipt](benchmarks/2026-10-09/mlx-current-correctness-67cbe72f-r1.json).

## Selected PLE convolution generated-code boundary — 2026-10-09

Read-only disassembly of the hash-matched original cubin and current native
object finds two packed BF16 residual additions in each selected convolution.
The native convolution SASS is byte-identical to its predecessor before the
gate-only correction. Static FFMA, load and branch counts differ substantially,
but include native guard/alignment paths and cannot identify the executed path
or prove a numerical discrepancy. Intermediate values and dynamic instruction
cost remain open; no model or GPU kernel ran in this inspection.
[Generated-code receipt](benchmarks/2026-10-09/mlx-ple-conv-generated-r1.json).

## PLE gate FP32 dot reduction order — 2026-10-09

The selected PLE gate now adds its four rounded BF16 products in the retained
TensorFold PTX order `(v2+v3)+v0+v1`, before the existing warp/block reduction.
The preceding native order was `(v0+v1)+v2+v3`; a BF16-representable
cancellation witness yields FP32 results 0 and 2 respectively. The new source
compiled and linked on dedicated `.158`, and its generated PTX has the intended
three-add chain in the selected specialization. Independent postflight matches
the source/binary hashes, finds the original lease free and no owned process
or GPU client in two scans. No model, fault or performance test ran.
[Source/PTX/build receipt](benchmarks/2026-10-09/mlx-ple-gate-dot-order-r1.json).

## Grouped current MLX CUDA source build — 2026-10-09

The selected attention gate, PLE and shared BF16 source edits through
`72c3b0d8` now compile and link together in `synapse-lie-bench` on the
dedicated `.158`. The supervised build ran with `CUDA_VISIBLE_DEVICES=-1`;
supervisor, child and CMake each exited 0. An independent postflight matched
the three updated source hashes and binary, found the original lease free,
found no owned process or GPU client in two scans and found zero violations in
771 thermal samples. The preceding preparation and QSA source hashes also
match the local worktree. The reused CMake tree retains its older configured
label; no model, numerical or performance test ran.
[Build and collected hash receipt](benchmarks/2026-10-09/mlx-current-cuda-build-r1.json).

## Selected attention gate vector transport — 2026-10-09

The gate now loads four input and projected BF16 channels as two-word vectors
and publishes the four already rounded BF16 results the same way. The retained
original `_attn_gate` PTX has those load/store shapes, and its Python function
AST equals the current pinned function. The public four-byte span contract
retains alignment fallbacks. The gate's numerical operations, local sum and
fault guards are unchanged; compilation, model values and speed are deferred.
[Source receipt](benchmarks/2026-10-09/attn-gate-vector-source-r1.json).

## Affine4 PLE embedding vector publication — 2026-10-09

The affine4 embedding now keeps the eight rounded BF16 outputs of each lane
and publishes them as one 16-byte vector, matching the retained original
unit-scale PTX's store shape. The current optional nonunit table-scale branch
keeps both original BF16 boundaries before the same store. Its independently
dequantized 32-lane group-sum face is unchanged. This is a source correction;
native compilation, values and throughput remain deferred.
[Source receipt](benchmarks/2026-10-09/ple-embed-vector-publication-r1.json).

## Selected PLE convolution packed residual path — 2026-10-09

The selected convolution now follows the retained original PTX's BF16 vector
loads, FP32x2 current-row normalization, BF16 pair additions for gated-plus-
activation and hidden-plus-PLE, and vector OUT/NROW stores. Tap order and FMA
accumulation are unchanged. The historical/current `_ple_conv` function ASTs
agree; the source change has a local diff check only. Native generated
instructions, model values, fault behavior and throughput remain deferred.
[Source receipt](benchmarks/2026-10-09/ple-conv-vector-bf16-source-r1.json).

## Selected PLE gate vector transport — 2026-10-09

The gate's four-channel key/hidden/value loads and gated output now use the
same two-word BF16 vector shape visible in the retained original PTX. Norms
use a four-FP32 vector when the borrowed pointer is 16-byte aligned, with the
existing scalar fallback for the public four-byte alignment contract. Each
gated product is a BF16 multiply, packed two per instruction on SM121. The
dot and reduction order from the preceding correction are unchanged. Source
and span checks pass; generated instructions, model values, faults and speed
remain deferred. [Source receipt](benchmarks/2026-10-09/ple-gate-vector-source-r1.json).

## Selected PLE gate packed BF16 product — 2026-10-09

The PLE gate dot now uses the original pair sequence: two FP32x2 normalization
multiplies per key/query pair, one BF16 pair conversion, and `mul.bf16x2`
before FP32 reduction. The retained historical gate PTX contains those
instructions, and its Python gate function AST equals the current pin. The
previous scalar FP32 product plus BF16 rounding has been removed from this
selected dot. Native generated instructions, numerical values, fault behavior
and timing remain deferred. [Source receipt](benchmarks/2026-10-09/ple-gate-bf16-pair-source-r1.json).

## Selected attention gate local reduction — 2026-10-09

The selected gate now initializes each four-value FP32 local sum from the
first rounded BF16 output before adding the other three. The retained original
PTX has that sequence; the historical and current pinned `_attn_gate` Python
function ASTs are identical. This removes a native source-level `+0` before
the first value, with a possible signed-zero effect. The CUDA edit has only a
local source/diff check; generated native instructions, model values, faults
and performance are deferred.
[Source receipt](benchmarks/2026-10-09/attn-gate-first-lane-source-r1.json).

## Selected MLX router MMA coordinates — 2026-10-09

A hash-pinned source/ISA verifier checks all four selected router shapes
against the retained original generated-shape receipt. Native `cp.async`
staging covers each shared BF16 cell once; `ldmatrix.x4` A/B coordinates and
the final MMAv2 output owner cover the original logical `tl.dot` matrices.
It also checks the masked final tile for the shared gate's 513th expert row.
This narrows the router gap to actual generated addresses/register bits,
asynchronous execution, numerical results and performance. It runs locally
without a CUDA compiler, GPU or model.
[Reproducer](../tools/verify_router_mma_coordinates.py) and
[receipt](benchmarks/2026-10-09/router-mma-coordinate-source-r1.json).

## Preparation final BF16 promotion follows original consumers — 2026-10-09

The selected attention preparation source now promotes rounded Q/K BF16 to
FP32 only where the pinned `_prep_row` does: quantized Q before H32 and
quantized K before KV4/KV8 coding. BF16-cache Q/K and index queries retain
the packed words through their stores. LIE's final nonfinite guard reads the
same BF16 exponent bits for all branches. The grouped `.158` CUDA build now
compiles and links this source; fault checks, model values and timing remain
deferred.
[Source mapping](CUDA-ROTARY-PRODUCERS-SOURCE.md).

## Selected QSA final guard reads published BF16 bits — 2026-10-09

The QSA pool now tests the two final packed BF16 words for a nonfinite exponent
directly. This removes the native guard's BF16-to-FP32 conversions after the
original single-rounding boundary while preserving the same guard decision
for every BF16 encoding and storing the same words. The grouped `.158` CUDA
build now compiles and links this source; fault injection, numerical outputs
and timing remain deferred. [Parity checklist](ALGORITHM-PARITY.md).

## Grouped final BF16 guard CUDA build — 2026-10-09

The dedicated `.158` supervisor built both latest BF16 CUDA edits with the
GPU hidden and linked `synapse-lie-bench`. The initial attempt exited 2 before
source mutation because the staged capsule had the wrong directory name; its
log is retained. The corrected attempt, child and CMake build exit 0. An
independent postflight matches both source hashes and the binary, reacquires
and releases the original lease, finds own identities/groups absent in two
scans and no GPU client. Eight build thermal samples contain no violation.
Only the two changed source files were hash-pinned; the reused build tree has
an older configured label. No model, GPU-value, fault or throughput test ran.
[Build receipt](benchmarks/2026-10-09/mlx-bf16-guard-build-r1.json).

## Selected MLX cold-weight source mapping — 2026-10-09

A hash-pinned review follows the patched original `weights.load`, `Reader`,
`ReadAhead` and group32 Q4 packing through the C17 loader and CUDA weight
preparation. The selected component order and fragment/tiled source-coordinate
formulas agree. The native resource owner has different scheduling and failure
machinery, so this source result does not qualify actual GPU weight bytes,
I/O overlap, whole-model values or load/performance parity. No new build or
model run was made for this review.
[Source ledger](benchmarks/2026-10-09/mlx-cold-weight-source-ledger-r1.json).

## Grouped BF16 publication CUDA build and PTX — 2026-10-09

The dedicated `.158` supervisor compiled the hash-pinned QSA pooling and
attention-preparation corrections together and linked `synapse-lie-bench` with
`CUDA_VISIBLE_DEVICES=-1`; supervisor, child and build exit 0. The selected
MODE0 QSA PTX has four fewer scalar BF16 conversions than the preceding object
and stores the final packed words directly. The BF16-cache (`BITS=0`) MODE0
preparation entry has no scalar BF16 conversions; KV8 retains its required
later query conversion. Eight thermal samples have no violation or GPU client;
independent postflight finds the original lease free and all owned identities
absent in two scans. The two source/object and binary hashes are recorded.
The reused build tree's old label and other source files were not reverified;
no model, GPU values, faults or throughput were tested.
[Build/PTX receipt](benchmarks/2026-10-09/mlx-bf16-publication-build-r1.json).

## BF16-cache attention preparation publication — 2026-10-09

The `BITS=0` preparation branch now stores the first rounded Q/K BF16 words
directly and copies projected V BF16 words without a BF16-to-FP32-to-BF16
round trip. This follows the pinned `_prep_row` store boundaries while keeping
LIE's nonfinite guard. KV8/KV4 arithmetic is unchanged. The source diff passes
`git diff --check`; the grouped build above compiles it, while GPU values,
fault injection and throughput remain deferred.
[Source receipt](benchmarks/2026-10-09/attn-prep-bf16-storage-source-r1.json).

## Selected attention BF16 publication — 2026-10-09

The selected MODE0/KV8 `_attn_prep` source now copies raw index-key BF16
words directly, retaining LIE's bitwise nonfinite guard, and stores the
already-rounded packed index-query BF16 words without a second conversion.
The pinned Python `_prep_row` has these same raw-copy and single-round
boundaries. Query H32 and its later BF16 round remain unchanged. The source
diff passes `git diff --check`; the grouped build above compiles it, while
GPU values, faults and throughput are deferred.
[Source receipt](benchmarks/2026-10-09/attn-prep-bf16-publication-source-r1.json).

## Selected QSA pool final BF16 store — 2026-10-09

Read-only, hash-verified original and native MODE0 PTX identified a redundant
native terminal conversion: after `cvt.rn.bf16x2.f32`, LIE converted the four
rounded values back to FP32 for its fault check, then rounded them to BF16 a
second time for the store. The original stores its packed final result once.
The selected CUDA source now passes the already-rounded two packed words to
the aligned/fallback store. Both compiled predecessors use packed FP32x2
rotary math and libdevice sine/cosine; the original evaluates both rotary
half expressions before selecting the live half, while native evaluates the
selected half. The source diff passes `git diff --check`. The corrected source
has compiled, and the selected PTX confirms the terminal-store correction;
intermediate values, faults and performance remain open.
[PTX/source receipt](benchmarks/2026-10-09/qsa-pool-final-bf16-source-r1.json).

## Selected HC masked up/mix word zero-fill — 2026-10-09

The original selected HC up/mix SASS includes 16 masked four-byte async
word copies with `!PT` zero-fill, paired with 16 masked eight-byte ACT
copies. The previous native source committed those word groups without a
copy. Checkpoint `47728279` now submits a four-byte zero-fill copy using
an admitted base pointer. A dedicated `.158` build links the selected
binary; independent postflight finds the lease free, no owned process or
GPU client, and zero telemetry violations. Final SASS matches the original
56 four-byte and 56 eight-byte up/mix copies, 112 commits and 80 BF16 MMAs;
down retains its matching 6/12 copies and eight MMAs. Generated
shared/register transport, intermediate values and performance remain open.
[Build/SASS receipt](benchmarks/2026-10-09/mlx-hc-upmix-zero-fill-47728279-r1.json).

## Prior `a7a3a844` HC and current RoPE generated-code inspection — 2026-10-09

Read-only inspection of the already-built `.158` objects anchors HC and
attention-preparation PTX/SASS to their object hashes. HC down has the
original 18 static async commits, `wait_group 6/0`, 12 eight-byte plus six
four-byte copies, and eight BF16 MMAs; up/mix has 112 commits and 80 BF16
MMAs. At that checkpoint, up/mix SASS had 16 fewer static four-byte copies and fewer
`LDSM`/barrier instructions than the original, so dynamic transport and
register values are still open. The selected preparation PTX now visibly
uses packed F32x2 rotary multiply/FMA and BF16x2 conversion from the current
source. No kernel, model or benchmark ran in this inspection.
[Exact receipt](benchmarks/2026-10-09/mlx-generated-hc-rope-a7a3a844-r1.json).

## Selected HC masked-tail CUDA build — 2026-10-09

The `a7a3a844` HC async input-class and masked-tail correction compiles and
links `synapse-lie-bench` on dedicated `.158` with the GPU hidden. The
supervisor, child and build exit 0. Independent postflight confirms both
source hashes and the binary hash, the original lease free, no owned live
process and no GPU compute client. Six thermal samples report zero violations.
The reused build tree still embeds an older build label. No model run,
generated HC scheduling analysis, numerical acceptance or performance result
is implied. [Exact receipt](benchmarks/2026-10-09/mlx-hc-tail-build-a7a3a844-r1.json).

## Selected HC async input-class commits and pair refill — 2026-10-09

The selected affine4 HC shared down/up-mix now follows the retained original
PTX's separate H/SCALE/words and words/ACT async commit groups. Its original
four-group prologues use 12/8 commits and `wait_group 6/4`; the native source
requests those allowances with the original 8/4-byte lane copy widths and
blocked producer coordinates. It now submits masked future groups 10–13,
using zero-fill/empty commits and the original constant pair waits without
out-of-loan reads. An exhaustive
HOST enumeration confirms unchanged up/mix ACT shared-byte mapping. Both future
groups refill after the current GPI2 pair's ordered dot/scale/bias consumers,
as in the original TTGIR. The C17 owner, arithmetic and public ABI are
unchanged. The source-bound HC MMA-coordinate and async-pair verifier exits 0
with its previous A/B/C counts and the original 12/8 prologue commits.
The later build above compiles this source; emitted GPU scheduling,
numerical equality and throughput remain
open. [HC source mapping](CUDA-HC-DECODE-PAIRED-SOURCE.md),
[verifier receipt at that checkpoint](benchmarks/2026-10-09/hc-tiled-mma-coordinates-current.json).

## Selected greedy serial sampling source correspondence — 2026-10-09

The pinned `Engine.sample` world-one text path calls `sample_rows`; greedy
sampling takes BF16 `argmax`, with the first physical ID winning finite ties.
The current C17 planner selects the same greedy group and its CUDA reduction
uses the retained PyTorch `ArgMaxOps<float>` body before reactive I64 readback.
The model guard remains LIE control work. This closes the selected sampler's
source rule, while current GPU values, end-to-end internal State/logits and
decode latency remain unqualified. [Caller ledger](MLX-AR-CALLER-LEDGER.md).

## Selected HC tiled MMA operand coordinates — 2026-10-09

A hash-pinned source/ISA reproducer now checks the TensorFold affine4/group32
HC down/up-mix A shared tiles, complete MMA A/B fragment coordinates and C
output coverage against the selected native source. It verifies 20,480 down
A/B coordinates and 20,480 up A plus 40,960 up B coordinates, with exact
1,024/2,048 output positions. This narrows the HC source gap to generated
register values, arithmetic and asynchronous schedule; no GPU run, model
comparison or performance claim follows. [Reproducer](../tools/verify_hc_tiled_mma_coordinates.py)
and [receipt](benchmarks/2026-10-09/hc-tiled-mma-coordinates.json).

## Selected KV8 Q/P MMA A-coordinate proof — 2026-10-09

The pinned original source and PTX, current attention source, and documented
PTX `stmatrix.x4` lane distribution yield the same Q/P MMA A-input coordinates.
A hash-pinned symbolic check follows all 16,384 Q and 4,096 P lane/register
coordinates, including 4,096 masked Q zeros, and shows every one of the 1,024
P BF16 cells has one writer. These K visits agree with the previously checked
K/V B-operand coordinates. This is source/fragment selection only; it does not
prove compiled GPU register bits, FP32/BF16 arithmetic, fault behavior or
performance. [Reproducer](../tools/verify_attention_kv8_a_operands.py) and
[receipt](benchmarks/2026-10-09/kv8-mma-a-operand-coordinates.json).

## Selected KV8 Q/P shared-address proof — 2026-10-09

The retained original `_chunks` PTX and current native source agree on the
Q producer, Q MMA A-reader, P `stmatrix.x4` row address and P MMA A-reader
shared-address formulas for every lane. A hash-pinned static check passes
5,760 address comparisons. Q writes cover all 8 KiB exactly once, and the
Q/P readers cover their complete 8/2 KiB tiles. The current native PTX is
pinned as an artifact, but its register values and `stmatrix` payload are not
proved by this address check; GPU arithmetic, fault behavior and throughput
remain open. [Reproducer](../tools/verify_attention_kv8_qp_addresses.py) and
[receipt](benchmarks/2026-10-09/kv8-qp-shared-address-proof.json).

## Selected KV8 K/V MMA operand-coordinate proof — 2026-10-09

The pinned Python dequantization geometry and selected native attention now
agree on every symbolically propagated K/V code and F16 scale coordinate in
the 128-lane KV8 tile: 16,384 K codes, 2,048 K scales, 16,384 V codes and
16,384 V scales. The check includes the PTX matrix load/store fragment
distribution and exits 0. It narrows the open attention gap to generated
register values and arithmetic, GPU numerical/fault behavior, and measured
performance; it does not replace those gates.
[Reproducer](../tools/verify_attention_kv8_operands.py) and
[receipt](benchmarks/2026-10-09/kv8-mma-operand-coordinates.json).

## Selected KV8 shared-address transport proof — 2026-10-09

The retained TensorFold `_chunks` PTX and current LIE KV8 attention
source/PTX have matching K/V raw-code and scale shared-address formulas for
all 128 lanes. The two K writer passes each cover the same 8192 bytes; V
writers and readers each cover all 16384 bytes exactly once. A pinned,
hash-checked reproducer exits 0 after 6144 address comparisons. This proves
the selected shared-address transport only; register values, numerical parity
and matched throughput still require separate evidence.
[Reproducer](../tools/verify_attention_kv8_transport.py) and
[receipt](benchmarks/2026-10-09/kv8-transport-address-proof.json).

## Current common attention CUDA build — 2026-10-09

The `4f63be95` standalone/storage/multi attention source compiles on the
dedicated `.158` host and links `synapse-lie-bench`. The one-file update is
hash-pinned to the prior `d3a15261` attention object, run through the original
nonblocking host lease and thermal supervisor with the GPU hidden. Build,
supervisor and child exit 0 in 13.9 s. Independent postflight confirms the
same source and binary hashes, free original lease, no owned live process and
no GPU compute client; 15 observations have zero thermal violations.

The generated PTX retains 64 MMAs in the selected KV8 storage and standalone
BF16 chunks. The common partial exchange requests six vector FP32 global
stores per lane, with the scalar alignment fallback; standalone merge now
has the same selected PTX operation counts as storage merge. These are static
instruction observations. Current-source GPU values, faults, long contexts and
matched performance were not tested. The reused build tree keeps an older
embedded build label. [Exact build/PTX/evidence receipt](benchmarks/2026-10-09/mlx-attention-build-4f63be95-r1.json).

The retained original `_chunks` PTX's first two global head offsets use OR,
while native source uses addition. Their common base is divisible by four and
both operands occupy only its two low zero bits. Those addresses are therefore
identical over the selected geometry; the remaining generated-layout and
numerical gates are separate.
[Source-bound address proof](benchmarks/2026-10-09/attention-output-or-add-proof.json).

The selected current KV8 storage PTX preserves the original final 16 KiB
shared output exchange's writer/read addresses. A 128-lane HOST enumeration
finds 1024 unique 16-byte writes and 1024 unique reads with identical sets,
covering the entire arena. This closes the output exchange's address mapping,
while input fragment/register values and GPU numerical equality remain open.
[Source/PTX proof](benchmarks/2026-10-09/attention-shared-output-ptx-proof.json).

## Selected SSD PLE next-piece source handoff — 2026-10-09

The current one-PLE MLX serial source was compared again with pinned
`decode.prefill_chunk` and `forward.read_ahead`. Both advance the committed
n-gram history through the current piece and submit the next piece's SSD row
keys before staging/compute. The original SSD table wraps `ReadAhead` at depth
two; the native C17 pipeline also admits depth two. The original mapped
`HostTable` has no `read_ahead`, consistent with the native mapped path.
This closes the *source handoff* identified in the older frozen audit; actual
I/O overlap, worker timing and throughput are still unverified. Serial models
with more than one PLE remain outside the admitted contract.
[Caller ledger](MLX-AR-CALLER-LEDGER.md).

## Common original BF16 attention chunk for all entries — 2026-10-09

The standalone BF16 attention entry now instantiates the same translated
TensorFold `_chunk` as serial storage and multi. The pinned Python standalone
and multi wrappers both call `_chunk`; the native entry had retained an older
packed-kWidth4 staging route. Removing that route makes the Q/K/V vector
producers, kWidth2 MMA operands, transposed V reads and final FP32 partial
publication common across BF16 entries. KV8/KV4 and public ABI are unchanged.
This edit is source-only and remains uncompiled/unrun; standalone numerical,
fault and throughput acceptance remain open.
[Source receipt](benchmarks/2026-10-09/all-attention-chunk-source.json).

## Common original attention merge for standalone, storage and multi — 2026-10-09

The standalone BF16/KV8/KV4 merge now calls the same translated TensorFold
`_merge_row` body as storage and multi. Its validated `counts` field represents
the original dense or selected QSA key count. The launch uses the original
two-KV-head/four-warp arrangement instead of the older 24-head scalar kernel;
the superseded four-value H32 helper is gone. This closes the source-level
standalone merge split. It does not qualify CUDA compilation, numerical or
fault equality, or performance; those checks remain after the source blocks.
[Source receipt](benchmarks/2026-10-09/all-attention-merge-source.json).

## Common BF16/KV8/KV4 chunk output transport — 2026-10-09

All native attention chunk entries now publish their partial FP32 output
through the same 16 KiB shared MMA-to-blocked exchange. The preceding legacy
BF16 standalone entry was the last scalar-store branch; the original Python
`_chunk` has one output publication for all BITS modes. The retained BF16
multi and KV8 standalone PTX show the same exchange; the direct standalone
BF16 generated layout remains unverified. The earlier exhaustive HOST mapping
applies to the same accumulator logical indexing. This is source-only and
does not qualify CUDA output, faults or throughput.
[Source receipt](benchmarks/2026-10-09/all-chunk-partial-output-source.json).

## BF16 storage/multi attention partial-output exchange — 2026-10-09

The selected BF16 storage and multi chunks now use the same final shared
MMA-to-blocked output exchange as quantized chunks. The retained original
`_chunks_multi` BF16 PTX has the same shared writer/reader formulas and six
active four-FP32 global stores per lane; the preceding native BF16 path
published the 12 live heads with scalar stores. The earlier exhaustive HOST
address proof applies to these identical formulas. At this earlier checkpoint
the standalone legacy BF16 entry retained scalar publication; the later
common-output edit above covers it. Arithmetic, State, launch
geometry, reactive ownership and public ABI are unchanged. This edit is
uncompiled and unrun; generated layout, numerical output, fault and throughput
acceptance remain open.
[Source receipt](benchmarks/2026-10-09/bf16-partial-output-original-layout-source.json).

## KV8 attention original shared exchange source — 2026-10-09

The selected quantized chunk now uses the retained original `_chunks` PTX's
exact shared-memory writer and reader address formulas for its final
MMA-to-blocked conversion. It requests eight four-FP32 shared stores and
eight four-FP32 shared loads per lane, then six four-FP32 global stores for
the 12 live heads when the output loan is aligned. A HOST-only exhaustive
mapping check found 4096 unique shared words in 16 KiB and 3072 unique,
correctly mapped live output words for each tested chunk/KV-group pair.
Global head indexing follows the original Python and TTGIR addition; the
cached PTX's first two head addresses use `or.b32`. The later address proof
shows that OR equals addition for every admitted selected head. At this source
checkpoint the edit had no CUDA compilation; the later current build above
closes compilation only. GPU output, fault and throughput remain unqualified.
[Source receipt](benchmarks/2026-10-09/kv8-partial-output-original-layout-source.json),
[address proof](benchmarks/2026-10-09/attention-output-or-add-proof.json).

## KV8 attention partial-output layout source — 2026-10-09

The selected original `_chunks` PTX transposes its accumulator through shared
memory and has six active four-FP32 global stores per lane (two further static
stores are predicated false for the padded heads). The preceding native KV8
PTX used 24 active scalar stores per lane on average for the same partial
values. Native quantized attention now stages all 16 padded heads in the
retired 16 KiB KV raw arena, applies a bank-spreading XOR swizzle, then
requests aligned four-FP32 stores for the 12 live heads. A four-byte-aligned
output loan retains a scalar fallback. A HOST-only exhaustive address check
found 4096 unique staged values and 3072 unique live output values, each read
from its writer.
This earlier derived swizzle has since been replaced by the exact cached
original shared writer/reader formulas above. CUDA compilation, GPU outputs,
fault equivalence and throughput for both source edits remain unverified.
[Earlier source receipt](benchmarks/2026-10-09/kv8-partial-output-layout-source.json).

## KV8 attention Q/scale fault admission source — 2026-10-09

The selected quantized attention chunk now carries its Q nonfinite flag into
the first tile's existing K/V scale admission. Every admitted chunk has at
least one tile, so that collective check still rejects a nonfinite Q before
QK or PV consumes it. Later tiles check only their own scales. BF16 and legacy
paths keep the earlier Q check. Cache reads, matrix fragments, arithmetic,
State/KV updates, reactive ownership and public ABI are unchanged. This removes
one source-level collective fault check per active quantized chunk; it does
not yet establish the generated instruction delta, fault equivalence, token
equality or a throughput gain. No CUDA compiler or GPU run was used in this
source increment. [Exact source receipt](benchmarks/2026-10-09/kv8-query-scale-fault-source.json).

## KV8 attention edited-source whole-model equality — 2026-10-09

The `d3a15261` executable completed one supervised native MLX AR request on
the same physical 8192-token prompt used by the pinned-original matched-SSD
comparison. All 2048 generated IDs equal the retained original sequence;
the original JSONL file was checked against its SHA-256 before use. Native
prefill was 2133 tokens/s and decode 27.73 tokens/s in this one run. Those
times cannot establish an improvement or regression against different thermal
and execution windows. Independent postflight confirms the lease free, own
processes/containers absent, GPU free, original reference stopped and model
file metadata unchanged. All 11 remote evidence files match their SHA-256
manifest; 101 thermal observations have no violations, with a 61 C GPU peak.
The fan reached level 7/12 in this run; 12 is its maximum step, not 12 C.
Fault injection, intermediate State/logits, long contexts and balanced repeated
performance remain open. [Exact equality receipt](benchmarks/2026-10-09/kv8-attention-native-equality-d3a15261-r1.json).

## KV8 attention one-file build and generated PTX — 2026-10-09

Source `d3a15261` was applied after checking the `f61688ac` attention file hash
and compiled on the dedicated `.158` under its original lease. Only
`attention.cu` recompiled; `synapse-lie-bench` linked. The successful supervisor,
child and build exited 0 in 13.9 seconds. Independent postflight confirms the
source and binary hashes, free lease, no own live process and zero thermal
violations in 15 observations. The selected QSA/KV8 PTX keeps the same 64 MMA,
256 FP32x2 multiplies and 132 BF16 pair conversions, while collective fault
reductions decrease 5→4 and static conditional branches 115→98. These are
generated-code counts, not measured throughput.

The first transfer script had an incorrect base revision; its supervised build
refused the source before mutation and exited 1. The corrected build and both
postflights are preserved. A focused synthetic test build exited 2 because this
benchmark build tree does not contain the `test-cuda-attention` target; no test
kernel ran. The full model, numerical fault and performance gates remain open.
[Build, failure and PTX receipt](benchmarks/2026-10-09/kv8-attention-build-d3a15261-r2.json).

## Current KV8 attention generated-code audit — 2026-10-09

The cached TensorFold v0.6.1 QSA/KV8 `_chunks` PTX from the matched-SSD
comparison was compared with the correct `f61688ac` native
`chunks_storage<true,5,true,false>` entry. Both selected entries contain 64
matrix multiply instructions, eight matrix loads, three matrix stores, 256
packed FP32x2 multiplies, 128 packed additions and 132 packed BF16 conversions.
The native entry also contains fault reductions, status atomics, alignment
fallbacks and scalar partial stores. The different compiler versions and static
PTX counts do not assign a share of the measured decode gap to any one cause.

The subsequent source change validates K/V scales at one collective boundary
and uses non-short-circuit finite predicates in the selected KV8 path. The
original and base-native cached PTX and exact static counts are in the
[audit receipt](benchmarks/2026-10-09/kv8-attention-ptx-f61688ac-r1.json).

## Current patched MLX matched-SSD 8K correctness — 2026-10-09

The `f61688ac` native build and pinned original TensorFold each exit 0 on
identical 8192 physical prompt IDs, 262144 logical context, 2048 generated
tokens, 2048-row prompt chunks, INT8 KV and one serial AR request. Both read
PLE n-grams from SSD. Every generated ID agrees. Native/original prefill is
2346/2068 tokens/s and decode is 27.70/32.75 tokens/s in this single ordered
comparison. This removes the PLE storage confound in the earlier 8K result,
but does not isolate the remaining decode gap or establish repeatability.

The controller and both arms exit 0. Independent postflight finds the original
lease free, no owned processes/containers or GPU clients, the reference stopped
and model file metadata unchanged. All 16 remote evidence files match their
collected SHA-256 hashes. GPU peaks are 61/64 C; no thermal violation is
recorded. Intermediate State/logits, injected faults and current-source long
contexts still need qualification.
[Full options, exits and file hashes](benchmarks/2026-10-09/mlx-correctness-f61688ac-r1.json).

## Current patched MLX source build — 2026-10-09

Checkpoint `f61688ac` compiles and links `synapse-lie-bench` on the dedicated
`.158` host. A leased, device-hidden build verified all 26 changed source files
against their prior and current hashes; the reusable build tree retains its
older embedded build label. Supervisor and child exited 0 after 832.6 seconds.
The 788 thermal observations have zero violations, with maxima of 43 C GPU
and 56.8 C platform. Independent postflight confirmed the binary hash, all
26 source hashes, a free lease and no remaining owned processes. The first
read-only postflight SSH attempt timed out (exit 255); its retry exited 0.
No model, fault-injection test or performance benchmark ran. This build includes
the paired RoPE/normalization sources and the SSD PLE benchmark default; their
generated instructions, GPU values and storage-matched rates remain open.
[Build, postflight and evidence hashes](benchmarks/2026-10-09/mlx-source-build-f61688ac-r1.json).

## Selected MLX AR caller handoff source review — 2026-10-09

The pinned Python `stage/compute/layer/finish/commit` and serial
`prefill_chunk/serial_decode` sequence was compared with the actual C17
collective/serial callers. The selected call order agrees at the reviewed
boundaries, including queue-ordered prompt output clones and staging-event
reuse without one whole-forward wait per prompt piece. This does not validate
numerical bodies or GPU overlap. The source-only handoff map and its limits are
in [the caller ledger](MLX-AR-CALLER-LEDGER.md).

## Paired preparation and pooling normalization source — 2026-10-09

The pinned TensorFold `_prep_row` and `_pool_block` normalize primary and
independently loaded partner channels by multiplying by the shared inverse RMS,
then the channel weight, then rounding once to BF16. The current CUDA source now
expresses those two ordered FP32 multiplications and the BF16 boundary in
adjacent pairs. The shared `bf16_vector` helper uses `mul.f32x2` twice and
`cvt.rn.bf16x2.f32` on SM100+, with ordered scalar FP32 operations on older
targets. Both attention preparation and QSA pooling use it for primary and
partner producers. No cache, State, scheduling or public contract changes.

This is source transport correspondence, not evidence that the original
selected compiler specialization generated the same pair layout. The later
`f61688ac` CUDA build links; generated instructions, original-weight values
and performance remain unverified. The earlier GPU receipts predate this change.
[Producer source map](CUDA-ROTARY-PRODUCERS-SOURCE.md).

## Paired SM121 rotary arithmetic and BF16 source — 2026-10-09

The retained original attention-preparation PTX uses packed FP32x2 multiply
and FMA for adjacent RoPE channels; the source-verified `464292c4` native
object used scalar FP32 instructions. The shared CUDA rotary helper now carries
both channels through `mul.f32x2` and `fma.rn.f32x2` on SM100+ after the same
per-channel angle and libdevice sine/cosine evaluation. Preparation and QSA
pooling call it; both now use the existing packed BF16 converter at the original
rotary boundary. Pooling has the same original source expression, while its
selected generated-code sequence remains to be checked. Older CUDA targets
keep scalar FP32 arithmetic. Cache/State transitions and C17 reactive
scheduling are unchanged.

This is a source correction to the observed generated rotary arithmetic and
conversion differences. The later `f61688ac` CUDA build links on `.158`;
actual PTX/SASS, original-weight numerical equality and any throughput effect
remain open. Historical GPU
receipts do not qualify this source.
[Original/native PTX observation](benchmarks/2026-10-09/attn-prep-native-ptx-464292c4.json),
[math boundary](CUDA-ROPE-SOURCE.md).

## PLE storage correction for the current MLX comparisons — 2026-10-09

The native `464292c4` JSONL plans for physical 8K, 64K, 128K and 260095
all report `ple_storage=mapped-ram`, `ple_on_ssd_requested=false` and no
future lookup schedule. The pinned original logs report n-gram tables read
from SSD, following the patched recipe. The 2048 output IDs at each point
still match, but the prefill/decode rate differences cannot be assigned to
the inference implementation at matched storage. The receipts retain the
actual rates and now label this confound explicitly.

The current MLX benchmark source selects SSD PLE by default for original,
collective and serial flows, with `--ple-on-ram` as an explicit comparison
control. The legacy eager flow keeps mapped RAM. This does not change KV
storage or the distinct ModelOpt client, whose original NVFP4 PLE branch
rejects SSD. The CLI change compiles in the later `f61688ac` CUDA build, while
a storage-matched run still needs a new `.158` lease. Focused parser/owner CTest passes
in the local CPU build and with ASan/UBSan. LeakSanitizer cannot run in this
environment because `ptrace` is unavailable; the initial exit 8 and the
successful sanitizer rerun with leak detection disabled are retained in
`evidence/ple-storage-correction-r1/verification.json`.

## Selected serial attention fault propagation in the gate — 2026-10-09

The current native serial AR decode runs a standalone sticky kernel after
attention and another after its gate for every attention layer. The first
launch only transfers the completed attention status into the session guard
before the gate reads it. The selected one-row text path now passes that
status directly to a gate specialization. On an attention fault the gate ORs
the same attention bits and its upstream bit into its status; the unchanged
second sticky launch publishes both to the session guard before projection.
The gate's numerical calculation and original TensorFold operator sequence
are untouched, and the session guard remains read-only during the gate launch.
Prompt, multi-client and MTP paths still use their prior launch sequence.

This is source progress toward eliminating LIE control overhead in the
measured AR decode gap. The new C17 span contract passes strict local syntax;
the later `f61688ac` CUDA build compiles the selected code and caller on `.158`.
Fault injection, output parity and launch/time
measurements remain required before claiming a speedup.

## Current patched MLX physical 128K/near-256K comparison — 2026-10-09

A CPU-only first-party generator now turns the pinned public TensorFold prose
and installed tokenizer into exact physical 131072- and 260095-token inputs,
with chat suffix and SHA-256 manifests. The 260095-token prompt leaves room
for 2048 outputs under the original engine's 262144-token `_limit` rule. No
model weights or GPU inference are used while preparing the inputs.

The source-verified `464292c4` LIE binary and pinned original each generated
2048 identical IDs at both physical lengths, with serial AR, INT8 KV, 2048-row
prefill, no MTP/vision, fresh prefix and EOS ignored in both test clients.
Native PLE used mapped RAM and original PLE used SSD; the rates below are
cross-storage observations, not a matched throughput comparison.

| Physical input | LIE prefill | Original prefill | LIE decode | Original decode |
| ---: | ---: | ---: | ---: | ---: |
| 131,072 | 2,138 tokens/s | 2,312 tokens/s | 26.91 tokens/s | 30.97 tokens/s |
| 260,095 | 1,740 tokens/s | 2,034 tokens/s | 25.92 tokens/s | 29.40 tokens/s |

The first original 260095-token arm stopped at its 5 C GPU firmware-margin
supervisor guard (exit 125), after fan step 12/12; GPU max was 80 C and ACPI
max was 89.8 C. A cooled, original-only retry changed the supervisor stop
guard to 3 C and exited 0; its observed minimum margin was 10 C, fan reached
step 12/12 and no thermal violation occurred. The original engine and model
were unchanged. Both campaign closures independently reacquired the free
lease, found owned processes/containers absent, GPU free, reference stopped
and model stats unchanged. All 26 plus 13 collected remote files match their
SHA-256 manifests. These are one-shot results; public prose differs from the
earlier 8K/64K prompts, and intermediate State/logits, source-wide 1:1,
variance and concurrency remain open.
[Full parameters, exits and evidence hashes](benchmarks/2026-10-09/mlx-current-original-long-464292c4.json).

## Current patched MLX original/native C1 comparison — 2026-10-09

One dedicated `.158` campaign ran the source-verified `464292c4` native binary
and pinned original TensorFold v0.6.1 against identical prepared physical IDs.
Both 8K and 64K cases requested 2048 outputs with 262144 logical context,
INT8 KV, 2048-row prefill, one AR sequence, no MTP and a fresh prefix. All
2048 output IDs match in each case. The four arms and controller exit 0;
independent postflight reacquired the original lease, found the GPU free,
reference stopped, own processes/containers absent and model stats unchanged.
All 26 remote evidence files match the collected SHA-256 manifest.
Native PLE used mapped RAM and original PLE used SSD. The rates below are
cross-storage observations, not a matched throughput comparison.

| Physical input | Native prefill | Original prefill | Native decode | Original decode |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2,407 tokens/s | 2,227 tokens/s | 28.00 tokens/s | 32.74 tokens/s |
| 65,536 | 2,349 tokens/s | 2,487 tokens/s | 27.11 tokens/s | 31.52 tokens/s |

This is one run per point, not a repeatability claim. Equal sampled sequences
do not prove every intermediate State/logit or all branches equal. The decode
gap is about 14% at both points; the 64K prefill is about 5.6% lower under
different PLE storage. Current
source has eager AR twins even though primary startup graphs were enabled.
The C host launches CUDA kernels and retains extra LIE fault propagation;
host-language conversion alone does not make GPU arithmetic faster. Source
inspection finds two standalone `lie_qcol_sticky` propagation launches per
selected serial attention layer, after attention and gate. Their contribution
to the measured gap is unmeasured; changing fault order without a trace would
weaken an existing safety contract. Subsequent physical 128K/near-256K
one-shot results are recorded above; current-build intermediate comparison,
a decode launch/resource diagnosis and repeatability remain open.
[Exact result, parameters, raw-file hashes and limitations](benchmarks/2026-10-09/mlx-current-original-group-464292c4.json).

## Q2 EOS coordination report and MLX parity status — 2026-10-09

The operator reported a strongly closed `.157` Q2 EOS Core-19 run: exit 0,
one of one receipts and reward1 1, with no remaining own process, FD, lease,
waiter or future grant. The report and its hashes are recorded in
[COORDINATION.md](COORDINATION.md); LIE did not run on `.157` and has no new
admission there. The dedicated `.158` patched MLX path remains at compiled
source checkpoint `464292c4`. Selected source bodies and benchmark bindings
are present, while whole-path source sign-off, current-build intermediate and
output parity, and matched prefill/decode remain open. No new model run or
performance result is implied by this coordination update.

## Patched MLX attention preparation generated math — 2026-10-09

Read-only inspection tied the selected KV8/text/guarded native preparation
object from the `464292c4` build to its PTX, SASS and resource usage. The
retained original and native PTX use the same inspected libdevice sin/cos
coefficients, no direct approximate trig instructions, and the same
division/root instruction classes for RMS normalization. The native PTX uses
scalar F32 where the original packs two F32 lanes; exact SASS, values and
throughput remain open. The original `glue.py` witness belongs to the
`qwen4_exp` family. No model or GPU kernel ran.
[Generated-code receipt](benchmarks/2026-10-09/attn-prep-native-ptx-464292c4.json).

## Patched MLX current source compiles on dedicated `.158` — 2026-10-09

The owned, device-hidden build of checkpoint `464292c4` verified all 4,618
tracked source hashes and linked `synapse-lie-bench`. Changed QSA, GDN and HC
CUDA objects compiled. Supervisor and child exited 0; 15 resource samples had
no violations. Independent postflight reacquired the same free lease and
confirmed the executable hash. This is build integration only: the reused
configuration embeds an older build label, and no model, fault or performance
test ran. [Exact receipt](benchmarks/2026-10-09/mlx-current-source-build-464292c4.json).

## Patched MLX AR twin graph selection source review — 2026-10-09

The original no-draft request creates a lazy `Engine.twin()` with
`graphs=None`; LIE's matching fallback creates a State-only twin with no
graph cache. The selected AR twin uses eager prefill and decode on both sides.
The benchmark's existing `graphs` field reflects the primary startup option,
so a `true` value does not mean that AR decode replayed a graph. This closes
the selected-path graph dispatch question at source level only; primary warmup,
current CUDA values and performance remain open. No build, model run or
benchmark was performed. [Source receipt](benchmarks/2026-10-09/ar-twin-graph-source.json).

## Selected serial GDN fault check in its compute kernel — 2026-10-09

The selected native AR decode previously launched a separate full-field
`finite_check` kernel after every GDN chain. The guarded chain now checks the
same final recurrent FP32 State, every BF16 output row and every stored FP32
group sum while those values are already in registers. An atomic OR records
the same sticky nonfinite bit before the next queued kernel; the entry reads
that word atomically because other value-head blocks can set it. The original
DeltaNet update and output arithmetic are unchanged. The serial caller no
longer launches its redundant scan; the other GDN callers retain their scans.
This removes one launch per linear layer in the selected decode source, but
CUDA compilation, injected-fault equivalence, model values and net throughput
remain unverified. No GPU work or benchmark ran for this change.

## Patched MLX QSA score BF16 accumulation source correction — 2026-10-09

The selected native block-score dot used to convert all eight BF16 operands
to FP32 and issue FP32 FMAs. The retained historical TensorFold `_scores` PTX
multiplies local channel 1 in FP32, then applies seven `fma.rn.f32.bf16`
instructions to channels 0 and 2..7 with an FP32 accumulator. Native source
now carries the raw BF16 bits and that operation order on the SM121 target;
the existing nonfinite guard reads the BF16 exponent directly. This narrows a
real instruction/operand-format gap, without claiming the current-pin compiler
output, identical scores or a speedup. No CUDA build, model execution or
benchmark ran. [Source receipt](benchmarks/2026-10-09/qsa-score-bf16-fma-source.json).

## Patched MLX QSA score local-dot source correction — 2026-10-09

The selected native QSA score previously formed each eight-channel local dot
with eight FP32 FMAs from zero. Retained historical TensorFold `_scores` PTX
starts with one FP32 multiply and contracts the remaining seven products with
FMA; the pinned v0.6.1 source retains the same `tl.sum(k * q)` expression.
Native source now spells that operation boundary explicitly. The historical
PTX's lane permutation and the current-pin specialization still need
generated-code acceptance. No CUDA build, model execution or benchmark
ran for this change. [Source receipt](benchmarks/2026-10-09/qsa-score-dot-source.json).

## Patched MLX HC pair-wait source correction — 2026-10-09

The retained SM121 down/up TTGIR waits once for both GPI2 groups at each
outer iteration: six outstanding async tokens for down (three commits per
group) and four for up/mix (two commits per group). The selected native ring
commits once per group but previously waited for each group separately. It
now waits once per outer pair, allowing at most two newer native groups to
remain before either member is consumed; the final pair drains to zero.
Per-group shared barriers, slot reuse, arithmetic and group order remain.
This is source correspondence only; current CUDA compilation, values and
performance are unverified, and the previous binary predates this change.
[Pinned source and native schedule receipt](benchmarks/2026-10-09/hc-pair-wait-source.json).

## HC up/mix pair expansion compiled — 2026-10-09

The dedicated `.158` incremental build of source checkpoint `06dded32`
compiled `hc_fused.cu` and linked `synapse-lie-bench` under its original lease.
The selected up/mix SASS now has 80 static BF16 HMMAs, matching the retained
TensorFold C1 cubin count; the preceding native binary had 16 in a five-trip
loop. Native register use is 54 with 7,168 shared bytes and no reported
stack/local storage; original cubin reports 108 registers plus 1,024 static
shared bytes and its cache metadata declares 8,192 shared bytes. These
different footprints and instruction schedules still need numerical and
performance acceptance. Supervisor/child exit 0, seven samples have zero
violations, and independent postflight reacquired the free lease and confirmed
the executable hash. No GPU model, test or benchmark ran. The reused build
tree's configured `LIE_BUILD_ID` remains older than this source.
[Build and SASS receipt](benchmarks/2026-10-09/hc-upmix-unroll-build.json).

## Patched MLX HC up/mix outer-pair expansion — 2026-10-09

Read-only SM121 cubin disassembly of the retained original C1 `_qmm_upmix`
shows all four streams and five GPI2 pairs expanded: 80 static BF16 HMMA
instructions. The compiled LIE shared-path up/mix has 16 HMMA instructions
inside a five-trip loop because its outer loop explicitly forced unroll1.
Both down cubins have eight static HMMA instructions in their loop. The native
up/mix source now requests all five outer pairs unrolled, preserving the
increasing group and stream arithmetic while restoring the original scheduling
shape. A subsequent build confirms the 80 static native HMMAs, while exact
values and performance still need verification. No model or benchmark ran.
[Cubin/source receipt](benchmarks/2026-10-09/hc-upmix-unroll-source.json).

## One-row HC async source built on dedicated `.158` — 2026-10-09

The corrected checkpoint `da3d64ee` synchronized nine changed tracked files
after the previous 4,609-file manifest, verified all 4,611 current tracked
hashes, compiled `hc_fused.cu` and linked `synapse-lie-bench` under the
dedicated lease. Supervisor and child exited 0, six thermal/resource samples
have zero violations, and an independent nonblocking postflight reacquired
the lease and matched the executable SHA-256. The current resource dump lists
only the shared HC instantiations for tiled down/upmix: down uses 56 registers
and 10,880 shared bytes, up/mix 55 registers and 7,168 shared bytes. The former
one-row register instantiations are absent. This proves compilation and selected
binary transport, not exact original layout, numerical equality or speed.
No model, GPU kernel, test or benchmark was run; the reused build tree still
has an older configured `LIE_BUILD_ID`.
[Build and resource receipt](benchmarks/2026-10-09/hc-async-build.json).

## Patched MLX one-row HC selects the original async layout — 2026-10-09

The retained current-pin SM121 TensorFold `_qmm_hcdown` and `_qmm_upmix`
TTGIR contain four raw shared slots, asynchronous global-to-local copies and
five ordered outer pairs even for one-row decode. The prior LIE dispatch
selected its register-transport specialization for that case. It is now routed
through the existing paired shared pipeline for both HC down and up/mix;
multirow dispatch and C17 ownership stay as before. The previous executable
used 127 registers/0 shared bytes for one-row down, compared with the
original's 80 registers/12,800 shared bytes; its selected native resource
figures do not describe this new source. The edit now compiles and links under
the dedicated lease, without model execution. Exact values, generated layout,
and performance remain open in the postponed grouped campaign.
[Source and resource receipt](benchmarks/2026-10-09/hc-selected-async-source.json).

## Patched MLX PLE embedding transpose restored — 2026-10-09

The retained earlier-pin SM121 `_ple_embed.ptx` writes 32 affine4 word slots
(20 valid for DH160) to a 128-byte shared transpose. It separately dequantizes
the contiguous output and the sum input, assigning each of 32 lanes one channel per group
before XOR reductions at distances 16, 8, 4, 2 and 1. The preceding native
reuse change kept the rounded values but reduced each group across four word
lanes and eight local registers; its FP32 addition tree differed. Native source
now restores the raw transpose, both dequantization faces and the original
32-lane reduction order. The current v0.6.1 source retains that layout and
adds an optional table-scale BF16 round. C17 ownership, reactive scheduling
and output layouts are unchanged. A dedicated `.158` incremental build compiled
`ple.cu` and linked `synapse-lie-bench` with exit 0, but no model or test ran;
exact values and performance remain for the postponed grouped campaign.
[Source and PTX mapping](benchmarks/2026-10-09/ple-embed-transpose-source.json).
[Build and lease receipt](benchmarks/2026-10-09/ple-embed-build.json).

## Prior MLX source benchmark build linked — 2026-10-09

On dedicated `.158`, the incremental Release build linked the complete
`synapse-lie-bench` from checkpoint `1d890e6a` with exit 0. Before compiling,
the supervised job verified SHA-256 for all 4,607 tracked files after applying
the 41-file source delta. It ran with `CUDA_VISIBLE_DEVICES=-1`, a 4 GiB
admission estimate and a nonblocking lease. All 838 observations have zero
violations; observed GPU temperature peaked at 43 °C. The child and owned
descendants retired, and a separate nonblocking postflight reacquired the same
lease and confirmed the executable hash.

The reused build tree still has its older configured `LIE_BUILD_ID`; the source
manifest and binary hash identify this build, while the grouped numerical
campaign needs an exact current-checkpoint build label. No CTest, sanitizer,
model or performance run occurred.
[Build receipt](benchmarks/2026-10-09/mlx-current-source-build.json).

## Patched MLX QSA pooling cubin correction — 2026-10-09

Read-only disassembly of the already cached original SM121 `_pool` cubin shows
one `FMUL` and three dependent `FFMA` instructions for each lane's local
four-square sum. It also shows `FFMA(sum, 1/128, epsilon)` before the RMS
root. Native QSA pooling now contracts the final square with `__fmaf_rn` and
uses the fused-mean helper. The prior separate mean division/addition was a
source-only assumption that the executed cubin disproves for this
specialization. No build, GPU/model run or test occurred. Current native SASS,
exact values and model/performance parity remain open.
The hash-matched original PTX confirms FP32-result mean additions with BF16
input operands, resolving the apparent BF16-accumulator concern raised by the
cubin's `FHADD.BF16` mnemonic.
[Read-only receipt](benchmarks/2026-10-09/qsa-pool-cubin-readonly.json).

## Patched MLX attention preparation normalization PTX — 2026-10-09

One already cached TensorFold SM121 `_attn_prep.ptx` was copied read-only from
the dedicated `.158` checkout; its SHA-256 matches the independently recorded
cache hash. The source dataflow has a squared-sum reduction, `div.full.f32` by
dynamic width128/256, epsilon addition, `sqrt.approx.ftz.f32`, then
`div.full.f32(1, root)`. The existing native `inverse_rms_divide` spells that
PTX-level sequence. The full original cubin disassembly then exposes a concrete
local-square mismatch: its x1 FMUL is followed by dependent x0/x2/x3 FFMAs,
whereas native previously used a separate FMUL/FADD for x3. The preparation
kernel now uses `__fmaf_rn` for x3. Tracing cubin width/sum/epsilon registers
also identifies `MUFU.SQRT` at `0x2df0` as this attention RMS root, despite
interleaved trigonometric instructions. No build, GPU/model run or test
occurred. Current native SASS, exact values and model/performance parity stay
open.

[Read-only receipt](benchmarks/2026-10-09/attn-normalization-ptx-readonly.json).

## Patched MLX PLE normalization: PTX versus executed cubin — 2026-10-09

The Python source and retained TensorFold `_ple_gate.ptx`/`_ple_conv.ptx`
express a separate FP32 mean division and epsilon addition. A bounded,
read-only disassembly of those exact original cubins on dedicated `.158`
shows that PTXAS folds the selected normalization into `FFMA` with the rounded
`1/2560` literal, followed by `MUFU.SQRT` and `MUFU.RCP` in both operators.
The existing native `inverse_rms_fma` choice therefore matches the executed
original instruction order more closely than a forced separate division.
The four-call-site source-only change in `7c8efc93` is reverted in the next
checkpoint; the discrepancy between source/PTX and cubin remains explicit.

The same original `_ple_conv` cubin also executes the four ordered tap
products as dependent `FFMA` instructions. Native convolution had forced
separate FP32 multiply and addition; it now uses explicit `__fmaf_rn` for each
tap, including the zero-seeded first tap. The BF16 candidate boundaries and
tap order are unchanged. This is the concrete numerical CUDA source change
supported by the cubin inspection.

This disassembly did not compile or run the current native source. Exact
original/native values, complete model output and matched performance remain
in the postponed grouped campaign. [Read-only receipt](../evidence/ple-normalization-disassembly-2026-10-09/receipt.json).

## Patched MLX affine4 PLE embedding reuse — 2026-10-09

Pinned `glue.py::_ple_embed` dequantizes each selected n-gram value once,
rounds it to BF16, stores it and sums those same rounded values by group of
32. The selected native `ple.cu::embed` previously recomputed each group's
dequantization in a second loop solely for its sum. It now reuses the first
loop's rounded values. The reduction preserves the prior native XOR order
16, 8, 4, 2, 1 across the four physical word lanes and eight values per lane;
masked groups still participate in the warp shuffles and publish nothing.
One warp vote carries nonfinite sums from any valid group to the existing
thread-0 fault word.
The extra shared word copy, repeated scale/bias loads and second dequantization
are removed from source. This narrows one concrete execution difference in
the confirmed Vontra MLX path. Current CUDA compilation, exact original/native
group-sum equality and any throughput effect remain unverified; the owner's
grouped test campaign is still postponed.

## Confirmed TensorFold model reference — 2026-10-09

The owner confirmed the recipe's default
`MODEL_ID=Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP` as the intended patched
model; the prior ModelOpt identification was mistaken. The primary 1:1 target
is now explicitly the pinned TensorFold v0.6.1 default-patched MLX text path.
The [current completion checklist](ALGORITHM-PARITY.md#confirmed-patched-mlx-baseline-and-completion-checklist--2026-10-09)
separates implemented source from current-build numerical and performance
acceptance. The ModelOpt entries below remain historical optional-source
work; their linked builds did not load or qualify a ModelOpt checkpoint.
MTP and vision remain separately owned. No GPU work or benchmark ran for this
reference correction.

## ModelOpt direct raw numeric cast source coverage — 2026-10-09

Pinned `weights.py` uses direct `.to(torch.bfloat16)` and `.float()` for
embedding, HC, PLE, GDN, norms and shared expert inputs. Their native C17/CUDA
cast contracts previously admitted only BF16, F16, F32 and E4M3. The shared
CUDA conversion now admits every numeric dtype exposed by the safetensors
catalogue, with one typed conversion used by the direct casts and the block-FP8
scale expander. `dense()` retains its separate source restriction on unscaled
linears. Strict local C17 syntax for the packing contract passes; current CUDA
source is not yet compiled and wide-integer/F64 rounding remains numerically
unverified. The patched checkpoint is unidentified, so no selected dtype or
whole-model 1:1 claim follows; no GPU run or benchmark occurred.

## ModelOpt FP8 block scale dtype source correction — 2026-10-09

Pinned `Fp8BlockLinear.column_scales` converts a checkpoint's 128×128
`weight_scale_inv` tensor with `tensor.float()` before repeating each value
over rows and 64-input groups. The native block expander previously accepted
only F32, F16 and BF16 tensors even though the catalogue bound other numeric
dtypes. Its C17 plan and CUDA conversion now accept all catalogue numeric
dtypes, including E4M3 and F64, before the unchanged expansion layout.
Strict local C17 syntax passes. The selected patched checkpoint dtype is still
unknown, and current CUDA source remains uncompiled and numerically unverified;
no GPU work or benchmark ran.

## ModelOpt final mixer HC binding — 2026-10-09

The pinned `hc_nvfp4` final mixer has no injection matrix. Native weight
preparation records zero injection streams for it, but the common ModelOpt HC
binder previously demanded the configured stream count from every weight
object. That would reject the mixer before the final forward. The binder now
accepts zero only for the no-injection mixer and requires injection plus the
configured count for attention/MLP HCs; the CUDA numerical operation still
receives the configured count. Strict local C17 syntax passes. No model,
remote build, GPU run or benchmark was executed; the latest CUDA binary
predates this correction and full 1:1 acceptance remains open.

## ModelOpt F32 parameter cast gate — 2026-10-09

The pinned loader uses `raw(...).float()` for HC, attention, PLE and GDN
parameters. A private native caller check still rejected raw E4M3 even though
the shared CUDA F32 cast accepted it. The ModelOpt parameter caller now uses
the shared raw-numeric byte rule. Strict C17 syntax with the private
CUDA-declaration stub and `git diff --check` pass. No model load or GPU work
ran; the selected checkpoint's dtype inventory and cast values remain open.

## ModelOpt raw E4M3 conversion source correction — 2026-10-09

The pinned loader's direct `raw(...).to(torch.bfloat16)` and
`raw(...).float()` branches accept E4M3 values, but the native shared weight
casts rejected that dtype. The C17 byte extents and CUDA casts now admit
E4M3 for those direct numeric conversions, using the same finite value before
the BF16 rounding or F32 mean. `weights.py::dense()` still rejects an
unscaled E4M3 linear; its separate face classification is unchanged. Strict
C17 syntax passes for both changed C files with a private CUDA-declaration
stub; `git diff --check` passes. CUDA compilation, selected checkpoint binding
and byte/numerical comparison remain postponed. No GPU job or benchmark ran.

## ModelOpt QSA and serial decode source dispatch audit — 2026-10-09

The pinned patched TensorFold text source and native ModelOpt caller agree on
the inspected QSA branch and launch decisions: four-key pooling, 64-block
score CTAs bounded by current context, top-512 selection above the 2048-token
budget, and the 32768-register-row cutoff followed by the original prompt or
decode tile/warp choice. The serial twin also retains eager one-row forward,
next-position sampling, mask/capture/commit/grammar order and pending-token
EOS/length decisions. These inspected predicates are now recorded in the
[TP1 correspondence ledger](MODELOPT-TP1-CORRESPONDENCE.md). No code change,
GPU run or benchmark was made. The actual patched checkpoint's branch selection,
State/logit equality and matched throughput remain open.

## ModelOpt PLE and FP8 prompt source audit — 2026-10-09

Direct comparison with pinned `host_table.py::open_table` confirms that the
native PLE format priority and same-shard-file requirement agree in source.
The selected checkpoint remains unidentified, so no format or row-byte claim
is made. The FP8 prompt source consumes only `quantize_rows`' fragment bytes
and F32 row scale; LIE materializes both with the same source permutation and
amax/448 rule. CUDA FP8 conversion/division and complete outputs remain
unqualified. No compile, model load, GPU work or benchmark was run. A second
read-only name search on `.158` found the recipe directory and the Vontra MLX
cache directory only within its bounded roots; its exit 1 and limits are
preserved in local `evidence/modelopt-checkpoint-cache-2026-10-09.json`.

## ModelOpt checkpoint identity boundary — 2026-10-09

A read-only metadata lookup on dedicated `.158` found only the Vontra MLX
Qwen Flash Next directory at the top level of its standard Hugging Face hub
cache. A later bounded directory-name search likewise found no ModelOpt path,
and the recipe's expected `.env` file is absent. A later read-only inspection
of the historical TensorFold container shows only the same Hugging Face cache
and its compiler cache mounted; it supplies no separate model path. The patched ModelOpt
checkpoint may be elsewhere; neither its ID nor
its tensor headers are bound yet. No model payload, GPU job or remote build
was touched. The observed command exits, including SSH setup failures,
are retained under local `evidence/modelopt-checkpoint-cache-2026-10-09.json`.


## ModelOpt BF16 HC rounding order — 2026-10-09

Source comparison found a numerical divergence in the BF16 hyper-connection
readout. Pinned `forward.py::_readout_b16` requests an F32 down projection,
and `glue.py::_hc_act` divides that F32 value by the stream count before its
first BF16 rounding. Native `hc.cu::act_scalar` rounded the F32 value first.
The ModelOpt caller now selects a no-input-rounding activation for both the
SiLU and inject lanes; the shared QMM activation keeps its existing rounding
order. Strict C17 syntax and `git diff --check` pass locally. CUDA compilation,
original-weight numerical comparison and performance measurement remain
postponed; this source fix alone does not establish whole-model 1:1 parity.

## ModelOpt CUDA launch ownership under C workers — 2026-10-09

The native QMMf, prompt and W8 prompt wrappers now keep their one-time
`cudaFuncSetAttribute` flag per host thread. Their prior shared mutable flag
could race when reactive workers first used a kernel specialization together.
The CUDA device bodies, tile policies, shared-memory sizes and launch arguments
are unchanged. This is a host dispatch correction, not proof of numerical or
performance parity; CUDA compilation and model execution remain postponed.

## ModelOpt shared FP4 split reduction geometry — 2026-10-09

Pinned `nvfp4.py::_reduce` launches a 1,024-cell tile with four warps after
split-K FP4 matmul. The native shared-FP4 reduction previously launched one
256-thread block per 256 cells, a different grid that can affect throughput
even though each cell's F32 slice-add order was the same. It now launches
128 threads per 1,024-cell tile, each lane processing eight independent cells
and visiting slices in the original order. This is a CUDA source correction;
the changed kernel is not compiled or GPU-qualified here. No model run or
benchmark was started.

## ModelOpt native numerical-body correspondence — 2026-10-09

Static comparison against pinned TensorFold finds byte-identical device bodies
for `qmmf_kernel`/`reduce_kernel` (11,981 bytes) and `prefill8_kernel`
(10,902 bytes), plus the routed NVFP4 expert device body (5,730 bytes).
Their ATen wrappers have been replaced by the LIE C17
contracts and CUDA launch ownership; selected shape/argument dispatch is a
separate correspondence item. BF16 and shared FP4 are independent CUDA
translations, so this evidence does not qualify their arithmetic or imply
whole-model parity. No model, GPU job or benchmark was run.

## ModelOpt FP4 split-for source parity correction — 2026-10-09

Differentially comparing the compiled C17 `lie_cuda_nvfp4_shared_plan` against
the pinned `nvfp4.py::bucket/split_for/gpi_for` found 27 differences among
1,060 row/weight shapes: the C planner limited `SHAPES16` split-K overrides
to the 16-row bucket, although Python's `split_for` applies them to all row
buckets. The C planner now applies the three shape overrides for every M;
the source differential exits 0 with zero mismatches. This corrects slice
count, F32 partial allocation and reduction order for larger prompt windows
on the affected shapes. It does not yet prove CUDA arithmetic, model output
or throughput. A read-only .155 gateway reachability check exited 255 with
connection refused, so no remote build or GPU run occurred.

## Shared ModelOpt FP4 pattern tile queue source — 2026-10-09

`nvfp4_shared.cu` now queues up to three K16 activation and pattern-BF16
weight tiles with `cp.async` for aligned plain shared experts. The packed
NVFP4 and unaligned paths retain scalar staging. The existing per-K16 dot,
scale/F32 accumulation and split-K reduction order are unchanged. A local
address-index check covers representative row buckets and K slices, but does
not execute the CUDA kernel.
Pinned `nvfp4.py` leaves the default Triton stage count to its compiler, so
this queue depth does not establish identical generated scheduling. CUDA
compilation, original-weight numerical equality and measured throughput
remain pending; no GPU run was started.

## ModelOpt FP8 checkpoint header inventory support — 2026-10-09

The bounded Safetensors metadata inspector now recognizes FP8 E4M3/E5M2
header lengths and offers `--tensor-headers` to list every tensor name, dtype,
shape and shard. A local two-tensor E4M3/U8 fixture passed with zero payload
reads. The installed `.158` ModelOpt checkpoint inventory remains pending:
one read-only SSH reachability attempt exited 255 after a connection timeout.
No GPU run, remote build or model hash occurred. This enables, but does not
complete, the per-tensor selected-branch comparison required for 1:1.

## Three-stage ModelOpt BF16 staging source — 2026-10-09

`qwen_bf16_mm.cu` now queues up to three aligned K64 activation/weight tile
copies with `cp.async` and waits for the oldest before its existing ordered
K16 WMMA steps. It retains the single-tile path for nonaligned activation
strides and when large dynamic shared-memory opt-in is unavailable. Split-K,
F32 slice reduction and the external C17 contract are unchanged. This source
responds to the pinned Triton `num_stages=3` choice; it does not prove equal
generated instructions, exact output or performance. CUDA compilation and
original-weight comparison remain pending; no GPU job or benchmark ran.

## ModelOpt tensor-group source audit — 2026-10-09

The [TP1 source ledger](MODELOPT-TP1-CORRESPONDENCE.md#weight-construction-decisions-inspected-in-source)
now maps embedding, HC, GDN, attention, PLE, MoE and tail tensor groups from
the pinned ModelOpt loader to the C17 catalogue/preparation calls. It also
checks plain/MXFP8/block-FP8 run selection, block scale expansion and mapped
PLE read-ahead behavior. No further concrete branch mismatch appeared in
these inspected sources. The actual checkpoint header inventory and GPU
packed-byte/numerical comparison are still missing; this is source evidence,
not 1:1 acceptance. No build, model run or benchmark was started.
The same audit isolated the prior BF16 one-tile staging gap; the three-stage
source above addresses its queue depth, while generated instructions and
performance remain separate acceptance gates.

## ModelOpt ordinary prompt queue source correction — 2026-10-09

The C17 serial prefill now submits successive ordinary full-keep prompt chunks
after the prior pinned token/PLE/fault-descriptor staging event, matching the
pinned TensorFold queue order. One same-stream sticky OR retains GPU faults
across the queued chunks; the LAST completion checks it before publishing the
first token. The flow drains queued work before releasing borrowed resources
on close. Kept/stopped/callback/controlled prompts still complete each chunk
at their host observation points. Strict local C17 syntax and `git diff --check`
pass. CUDA compilation, focused lifetime/sanitizer checks and original-weight
numerical comparison have not run for this change, so no parity or throughput
gain is claimed. [Source ledger](MODELOPT-TP1-CORRESPONDENCE.md).

## ModelOpt TP1 forward/commit source correspondence — 2026-10-09

The new [source ledger](MODELOPT-TP1-CORRESPONDENCE.md) maps the pinned
ModelOpt loader, face/MoE preparation, BF16 matmul, stage, compute, layer,
finish, commit and prefill controller to their native implementations. It
identifies one concrete scheduling difference: native prefill waits for full
GPU completion before the next chunk, while the pinned source waits only for
prior pinned staging copies. The current fault collector overwrites one
host-result word per window, so pipelining needs retained ordered fault
results and safe output/State lifetimes before removing that wait. This is
source evidence only; no GPU inference or numerical comparison was run.

## ModelOpt SSD PLE client wiring — 2026-10-09

The C17 ModelOpt benchmark now exposes opt-in `--ple-on-ssd` and passes it
through the shared table planner, deferred model owner, cold startup and
storage-aware capacity estimate. The SSD route uses sixteen sparse-read
workers, omits whole-table prefetch/page locking and reports the selected
storage in JSONL. Mapped RAM remains the default. Strict local C17 syntax
passes for the changed files with the repository CUDA declaration stub.
Pinned TensorFold `weights.py::ple_nvfp4` refuses SSD for ModelOpt; this is
an opt-in LIE storage extension, so source-matched ModelOpt measurements use
mapped tables.
The `.158` incremental build from `0d506d2e` first timed out (exit 125) after
archive timestamps caused broad recompilation, then completed the full
`synapse-lie-bench` link with exit 0 in a fresh leased attempt. Both results,
logs and telemetry are in local `evidence/modelopt-source-build-2026-10-09/`.
No model was loaded; numerical/performance comparison remains pending.

## Complete ModelOpt CUDA link — 2026-10-09

The dedicated `.158` Spark configured and linked the complete C17/CUDA
`synapse-lie-bench` target from commit `c5a0f0dd` with exit 0. The first
Ninja configure failed exit 1 because Ninja is unavailable; the corrected
Unix Makefiles run completed exit 0 after 944.9 seconds. The successful job
recorded no GPU clients or thermal violations and retired its child process.
The 61,644,640-byte binary's remote-reported SHA-256 is
`6a99d4439ea3a455f9dd2a602502e2d8ecf36f60737d62caf0de63f3b97a13b3`.
Both attempts' logs/results/telemetry are retained under local
`evidence/modelopt-source-build-2026-10-09/`. No model weights, GPU
inference, numerical comparison or benchmark were run. The 1:1 algorithmic
and performance acceptance remains open.

## ModelOpt optional FP8 prompt primitive — 2026-10-09

The FP8 precision choice now also applies to shared MoE faces during decode,
matching pinned `Buffers(prefill=False, moe_prefill=True)`. Decode scratch
reserves its row quantization buffers for those faces; ordinary decode faces
still use the lane path. This closes a source dispatch mismatch discovered
after the first FP8 integration checkpoint. CUDA numerical qualification is
still pending.
The opt-in capacity estimate now adds both prompt and decode-MoE scratch,
matching those separate allocations; it adds none when no FP8 face exists.
The dedicated `.158` incremental CUDA link from commit `aba4f540` exited 0;
its command log and actual exit are retained under local
`evidence/modelopt-source-build-2026-10-09/modelopt-incremental-build-aba4f540/`.
No model or numerical benchmark was executed.

The original `qmm_prefill8w` device body is available behind a C17 GPU-loan
contract, with CUDA source for E4M3 row quantization and MXFP8/block-FP8 BF16
group-scale materialization. The face dispatcher, cold resident-weight loader,
scratch planner, shared ModelOpt resource owner and benchmark client now select
the opt-in path end-to-end. The block-FP8 head retains the original `lane=True`
exception. Strict local C17 syntax and exact numerical-body source comparison
pass. The dedicated Spark CUDA build now links the full client; no GPU run or
matched performance result is claimed.

## ModelOpt KV format client admission — 2026-10-09

The ModelOpt bench now selects BF16/INT8/INT4 cache modes through
`--kv-bits 16|8|4`. Its capacity geometry uses the external bit count and
its State options convert BF16 to the internal `0` sentinel. The prior
hard-coded `16` State option would have rejected default startup. The
existing ModelOpt attention binder forwards this mode to the shared CUDA
cache; no CUDA build, model run or numerical comparison is claimed.

## ModelOpt MXFP8 prefill source dispatch — 2026-10-09

The selected text loader had an unresolved MXFP8 `mx_prompt_fold`: the
forward required 1 or 2, but preparation only stored 0. Each resident MXFP8
face now runs the pinned all-scale-byte GPU predicate during cold preparation
and retains its prompt-GEMM/lane-GEMM choice before synthetic warm. This
closes a real selected-path source gap without changing the GPU arithmetic.
The C timing of the one-time decision is at cold load, while Python resolves
it at first warm prefill. Local strict C17 syntax and whitespace checks pass;
CUDA compilation, numerical equality and performance remain deferred.

## ModelOpt benchmark client source wiring — 2026-10-09

`synapse-lie-bench --backend modelopt` now connects the header-only TP1 text
weight/context estimate to cold loading, the shared C17 ModelOpt runtime and
its reactive serial inference consumer. It accepts physical token IDs and
emits JSONL plan, prefill/decode timings and exact output tokens. It honors
explicit `--chunk` or `TENSORFOLD_PREFILL_ROWS`; the automatic path uses the
pinned idle prompt choice. Host-only chunk, graph-warm and startup handoffs
advance immediately, while real I/O and CUDA frontiers still wait for their
notices. Local strict C17 source syntax and `git diff --check` pass; CUDA
build, model execution and performance tests remain postponed until the
source-block comparison is complete. The client covers greedy TP1 text serial,
not the full MTP/vision/OpenAI serving surface. Resource component budgets
are conservative envelopes; memory fit and numerical parity are unproven.

## ModelOpt C17 runtime composition — 2026-10-09

The new `lie_cuda_modelopt_runtime` owns one notified I/O queue, queued CUDA
memory and the ModelOpt model, and exposes its serial consumer to any client.
Its wait path polls both I/O and GPU completion descriptors with a bounded
timeout; the caller still drives model/serial advances. This provides the
source-side bridge that the bench and future HTTP client can share. The
benchmark client above now supplies options/admission; original-weight
execution qualification and HTTP integration remain open.

## ModelOpt completion wake exposure — 2026-10-09

The C17 ModelOpt model owner now exposes the CUDA completion bridge's borrowed
notice and watchdog descriptors. A client can wait on those plus the existing
caller-owned I/O wake while startup, prefill and decode frontiers advance;
`observe` drains the GPU bridge itself. This closes a source-level polling
gap; the benchmark client above uses the interface, while no GPU reactivity
or throughput result is claimed.

## ModelOpt weight-capacity source — 2026-10-09

The C17 header-only capacity planner now accepts the ModelOpt text catalogue
and applies the pinned one-GPU, draft-off, mapped-table weight estimate to the
verified shard index. This supplies weight, staging and mapped-page inputs to
the existing indexed geometry and shared admission search. The benchmark
client above connects this planner to cold startup; memory fit and GPU
performance remain unverified.

## ModelOpt independent serial State — 2026-10-09

The ModelOpt resource owner now reserves peak device budget for the primary
and serial States, creates the serial State on first use, and shares weights,
decode/prompt Buffers, scratch, fault collection and the CUDA queue. Serial
requests own separate prefill/eager-decode controllers, preserving any direct
kept point and direct decode graph; each completed serial request reselects
the primary State. The decoder refreshes the active State position after its
resource loan. Strict local C17 syntax passes. CUDA execution, isolation,
memory fit and matched numerical/performance tests remain postponed until the
source conversion is complete.

## ModelOpt original warm and serial twin dispatch — 2026-10-09

The C17 synthetic warm now samples with the pinned Python `None` profile and
restores the configured default afterward. ModelOpt serial requests now use
eager decode, matching `Engine.twin().graphs=None`; direct decode may still
use the graph owner and startup captures. Decode window ABI is 5. Strict local
C17 syntax passes. The independent twin State is connected in the subsequent
source block above; GPU numerical/performance qualification remains open.

## ModelOpt resumed reply controls — 2026-10-09

The text prefill now accepts prepared grammar or probability controls on
kept-point, stop-point and resumed paths. These routes share the final-row
mask/sample/capture/advance sequence introduced for fresh prompts, preserving
the pinned Python `prefill` argument combinations without a new CUDA stream
or worker. Strict local C17 syntax passes. Cache-manager wiring, lifetime
checks, original-weight equality and matched performance remain open.

## ModelOpt grammar and logprob request wiring — 2026-10-09

Serial request ABI 4 now accepts prepared grammar/mask and
probability/capture owner pairs. Fresh prefill and one-row decode apply the
mask before the shared GPU sampler; chosen-token capture completes while the
logits loan is live; grammar advances after the corresponding accepted token.
The serial owner holds these dependencies until release and aborts active
controls on a poisoned close. Prefill ABI is 3 and decode ABI is 4. Strict
C17 source syntax passed locally; CUDA build, numerical equality, lifetime
qualification and performance are postponed until the source blocks finish.
The caller must still prepare same-model controls with admitted budgets.
The serial path refuses a grammar and logprob collector together, matching
the pinned `generate` preflight.

## ModelOpt per-request sampling — 2026-10-09

The pinned Python serial path receives one sampling profile per request.
ModelOpt serial ABI 4 now accepts a request override or its model default and
sets both prefill/decode consumers before starting the prompt. Matching
profiles retain the existing GPU sampler; profile changes rebuild only the
idle sampler allocations under their original resource budgets. Strict C17
syntax passed locally. CUDA execution, stochastic token equality, allocator
lifetime and switch latency remain unqualified. Prepared grammar and
raw-logprob capture were wired into this path in the subsequent block above.

## ModelOpt graph replay descriptor cache — 2026-10-09

The C17 ModelOpt graph owner now retains the last context-bucket numerical
binding for each row/parity pair and reuses it on matching graph replays.
Changing bucket or operand owner rebinds once. All binding metadata is
reserved and charged at graph construction. Strict C17 syntax passes locally;
CUDA graph/eager equality and measured performance remain open.

## ModelOpt serial callback stop — 2026-10-09

The C17 serial request owner now accepts an early client stop after `take`
and before the next forward. It matches the original callback position and
does not submit a surplus decode row. Local strict syntax is the current
verification; CUDA execution and full request acceptance remain open.

## ModelOpt serial context reserve — 2026-10-09

The serial request owner now matches the original prompt/reply limit before
starting prefill: it reserves `depth+1` positions and caps emitted tokens to
the remaining room. Serial ABI is 2. Local strict C17 syntax passed; this is
source conversion, not a CUDA/model capacity qualification.
The later serial request path also preserves Python `_limit`'s one-token
minimum when the requested count is zero.

## ModelOpt automatic startup warm — 2026-10-09

The ModelOpt C17 model owner now withholds `ready=1` until the original
ordered graph warm and synthetic prefill/reset complete. It keeps consumers
inaccessible during the warm phase and reports ready only after reset
completion retires. The retained-point requirement recorded here was removed
when the pinned patched `decode.py::warm` source was reconciled below.
Model ABI is 8. CUDA build, numerical equality and matched throughput remain
open.

## ModelOpt graph warm source — 2026-10-09

The model warm sequence now drives C17 decode graph warm across widths
`1..depth+1` at both recurrent parities, observes each forward/fault
completion, discards it without a State commit, restores HOST bank values,
then runs the existing synthetic prefill/reset. Graph warm uses the same
reactive flow and bounded PLE table admission; no thread or stream was added.
Decode ABI is 3 and model ABI is 7. Strict local C17 syntax passed; SDK
compilation, original-weight numerical equality and performance remain open.
Startup captures only the initial context bucket.

## ModelOpt synthetic warm — 2026-10-09

The ModelOpt model owner now follows the pinned patched `decode.py::warm`:
`min(prefill_rows + 18, capacity)` zero tokens, ordinary full prefill and
first-token sampling, then State reset on the shared CUDA queue. It no longer
requires or allocates a kept point for warmup. It polls reset through the
existing completion bridge before consumer loans become available. Source
syntax, graph capture, original-weight execution and numerical/performance
parity remain unverified.

## ModelOpt decode graph source — 2026-10-09

The C17 ModelOpt decode owner now uses the shared CUDA graph context by
default. It keys captures by row count, uniform recurrent-bank parity and the
original context bucket. New keys eager-warm the full GPU forward, capture
that numerical body on the thread-local/private-pool stream, then replay on
the compute queue; prior keys replay without fresh CUDA layer launches.
Staging, fault collection, sampling and commit remain outside capture. Decode
ABI is 2, step ABI is 4 and model ABI is 6. Local C17 syntax only has passed;
SDK build, graph/eager equality, warm-all-keys and GPU performance remain open.

## ModelOpt text kept point and interior Cut — 2026-10-09

The ModelOpt prefill now accepts one text `keep_at` point and retains a
same-State snapshot. A generic CUDA GDN Cut primitive runs one full front,
then prefix chain/back, copies the prefix recurrent bank and convolution
window, shifts that retained window, and runs suffix chain/back into the old
bank before the main full-chunk shift. The ModelOpt binder selects this path
only for an interior point. After compute but before the full prompt commit,
the step clones and shifts the PLE tail and records the prefix n-gram history;
at a chunk boundary it clones the selected bank/windows after commit. The
prefill exposes the snapshot only after a completed zero-fault window and can
restore bank 0, State windows/history/position to prefill a suffix on the same
queue. The retained attention prefix stays in the same State, following the
original `State.snapshot/restore` requirement. GDN ABI is 2, step ABI is 3,
prefill ABI is 2, and model ABI is 4.

The next source increment reserves an exact HOST copy of the kept token prefix
inside the metadata budget and rejects a divergent same-State resume. It also
selects sorted, deduplicated stop points from caller-retained positions,
truncates chunks according to the original `decode.py::prefill` rule and calls
the keeper only after each stopped chunk has completed. An optional stable
`keep_at` snapshot and a separate callback scratch preserve both lifetimes;
the callback must enqueue any durable copy on the same CUDA queue. A resumed
branch can schedule later stops without overwriting its original kept point.
The CUDA kept-point module now offers an explicit clone into caller-owned
device spans and HOST history on the same queue; KV cache-prefix rows are
still separate and are not cloned by this helper. A shared C17 cache-prefix
operation now copies only accepted K/V, quantized scales, index rows and
complete pooled blocks. The ModelOpt resource wrapper requires two distinct
exclusive State tickets on the same model/allocator/queue and restores the
point after those copies. Full cache manager and original-weight validation
remain open.

This is source integration, not proven 1:1 numerical parity. Durable multi-point
cache ownership, MTP tail length/absorption, cross-State KV-prefix
copy, grammar, probability capture, vision, graphs and serving integration
remain open. Strict local C17 syntax passed; CUDA compilation and original
weight tests remain deferred under the source-first instruction.

## ModelOpt serial autoregressive request control — 2026-10-09

The C17 model owner now also creates a text-only serial request controller.
It composes fresh prefill with the sampled one-row decode consumer, applies
the original count/EOS termination rule, and releases one token at a time
only when the client takes the prior token. It submits no extra GPU work while
the client holds an emitted token. Direct prefill/decode loans and the
composite request loan are mutually exclusive. Model ABI was 3 at this
checkpoint and is now 4 with the retained prompt point. This source covers the
unconstrained `serial_decode` loop; MTP, grammar/probabilities, cancellation,
kept prefixes, OpenAI rendering and numerical parity remain unimplemented.
Strict C17 syntax passes locally; original-weight tests remain deferred.

## ModelOpt fresh serial prefill — 2026-10-09

The C17 model owner now creates a serial prompt consumer alongside decode.
It resets the independent State in place using ordered CUDA memset submissions,
while retaining old attention cache allocations exactly as TensorFold's
`State.reset` does. It accepts caller-retained prompt IDs, commits full chunks
through the same reactive table/compute/completion flow, requests mapped
n-gram read-ahead for the next chunk and samples the last chunk's final row at
the absolute prompt length. The decode consumer now borrows the resource ticket
per active window so prompt and decode can alternate. Model ABI was 2 at this
checkpoint and is now 4 with retained prompt points.

At this earlier checkpoint, interior `Cut` snapshots, resume and stops/keep
were still missing; the newer entry above records their source integration.
MTP tail absorption, vision rows, grammar and probability capture remain open.
Strict local C17 syntax and diff checks passed; no CUDA
link, original-weight inference, numerical parity or benchmark was run.

## ModelOpt cold-to-decode model owner — 2026-10-09

The C17 `lie_cuda_modelopt_model` now connects ModelOpt table bindings,
deferred mapped startup, cold GPU weight loading, serial State/Buffers,
same-queue initialization completion and the sampled decode consumer.
Table reads and GPU initialization advance through explicit reactive phases;
the client can borrow the decoder only when both have retired. Optional
post-State table page locking uses the supplied capacity estimate. The
catalogue, generic memory/direct-I/O/wake infrastructure, prompt/request
controller, MTP/vision and graph warm remain external. Local strict C17
syntax passed; no target CUDA/model or benchmark run was made.


## ModelOpt serial sampled window consumer — 2026-10-09

A new C17 core consumer connects owned ModelOpt State/Buffers, the reactive
CUDA forward, shared original `sample_rows` selection and accepted-prefix
commit for one serial text window. It uses the original per-row positions,
first-mismatch draft verification and EOS stop rule, with no HTTP dependency
or additional inference worker. The MTP draft producer, first-token prompt
sampling, grammar/probability consumers and full request loop remain open.
Strict local C17 source syntax passes. GPU numerical and throughput tests
remain deferred under the owner's source-first instruction.


## ModelOpt deferred sampled decode commit — 2026-10-09

The C17 serial flow now has the original decode boundary: a zero-keep decode
submits CUDA forward and fault collection, exposes completed logits for the
sampler, then accepts or discards the candidate. Accepted prefixes are replayed
and committed on the same queue with a second observed completion before the
next window. Prompt remains full-chunk commit. This removes the earlier
premature State update from decode control. Sampling, MTP verification,
prompt cuts, multi-window requests and original-weight CUDA parity remain
open. Strict local C17 source syntax passed; no benchmark was run.


## ModelOpt serial resource ownership — 2026-10-09

The C17 `lie_cuda_modelopt_resources` owner now plans and allocates the
original independent State, decode and prompt Buffers, both ModelOpt numerical
scratch roles, and the retained fault collector on one shared CUDA queue.
It admits device and pinned bytes before allocation, exposes one exclusive
window ticket, and binds that window directly to the existing serial step.
It prepares GDN, window-shift and grouped-expert numerical launches once on
the creator's CUDA device using the shared setup registry.
The public State loan now exposes mutable HOST bank/history fields to the
commit without a const cast; its binary layout is unchanged. Cold weights,
mapped tables, completion and client admission
still belong to the outer model. Strict local C17 source syntax passes; no
original-weight CUDA run, numerical parity or benchmark has been claimed.


## ModelOpt reactive serial window control — 2026-10-09

A C17 flow owner now admits one serial text window, observes the reactive
n-gram row ticket, retries staging only when its pinned copy is free, submits
the existing ModelOpt compute/commit/status sequence and observes the CUDA
completion before exposing output. It owns no second inference thread.
Failures poison the flow and checked close drains its queue or waits for its
own row ticket. Cold-loaded weights, State/Buffers and request admission are
still external; no original-weight CUDA model or performance result exists
for this path. Strict C17 syntax passed locally.

## ModelOpt completed fault boundary — 2026-10-09

The ModelOpt single-window submission now requires preflighted status
workspace and queues one shared CUDA status reduction plus pinned diagnostic
copy after compute and commit. It includes the retained fault from every MoE
layer and the sticky fault from prompt attention tiles. Later PLE layers now
inherit the previous MoE fault directly; layer-zero PLE starts from zero.
The outer owner must still allocate and retain this workspace, observe the
completion bridge, reject nonzero diagnostics and poison/drain on partial
errors. Scratch ABI 4 now budgets and owns distinct PLE/attention fault spans
for every ordinal, and the serial binder borrows them directly, so a later
layer cannot overwrite an earlier diagnostic. The collector's pinned/device
descriptor workspace now has a generic C17 owner on the shared memory queue;
the outer model still creates it and owns the completion bridge. Strict C17
syntax passed locally; CUDA/model execution is deferred.
The same budgeted scratch now supplies prompt GDN's full-row intermediate
arrays, removing another external buffer hook from the serial binding path.

## ModelOpt per-layer MoE fault retention — 2026-10-09

Each ModelOpt decoder layer now retains its own aligned grouped-expert
counts/fault cell in the scratch owner. The numerical plan still uses the
same kernels and resets only its own cell, preserving errors from earlier
layers for completion checks. The step now queues their collection; completed
result enforcement remains with the outer owner. Strict C17 syntax passes;
no CUDA/model test ran.

## ModelOpt prompt attention tile context — 2026-10-09

Corrected a source parity issue in prompt attention: the C17 serial binder
now derives the context from the State's actual HOST position and the prompt
rows, as Python does per tile. Decode keeps its optional graph-bucket bound.
The submission entry checks that binding and commit use one State position.
Strict C17 syntax passes; no CUDA/model run or benchmark was performed.

## ModelOpt single-window source submission — 2026-10-09

A new C17 entry now connects ModelOpt ordered binding, nonblocking token and
ready mapped-PLE staging, complete GPU compute and a known accepted-prefix
commit on one queue. C17 row helpers preserve the original n-gram IDs and
submit shared reactive gather/prefetch futures. The entry returns a borrowed
compute descriptor after submission.
The outer model owner, reactive table-future admission, GPU fault retirement,
speculative acceptance and client routing remain open. Strict local C17
syntax passes; no CUDA build, original-weight model test or benchmark ran.

## ModelOpt serial accepted-prefix commit source — 2026-10-09

The C17 commit source now queues decode GDN replay for a short accepted
prefix, bank flips and convolution shift, then the PLE tail shift and a
shared GPU position write. It updates HOST n-gram history/position after
successful submission. Prompt GDN is already committed layer by layer during
compute. This source is not yet called by an outer ModelOpt model owner.
The same owner must handle device fault retirement and poison partial
submissions. A local C17 syntax error for a nonexistent State-capacity field
was corrected; final strict syntax passes. No CUDA/model test or benchmark ran.

## ModelOpt ordered TP1 serial binding source — 2026-10-09

A C17 constructor now binds the complete ordered text decoder array from
resident weights and borrowed State/buffer/scratch resources, followed by
embedding and finish. It checks the attention/PLE status capacities, uses
the resident global RoPE array, and keeps the pinned 0.0 routed-expert limit.
It submits no GPU work. Prompt GDN now queues the original per-layer State
window shift and flips the bound bank; accepted-prefix decode commit,
multi-segment and serving ownership remain to be implemented before the
deferred original-weight comparison. Strict local C17 syntax passed; no
target CUDA build or benchmark was run.

## ModelOpt token and n-gram row staging source — 2026-10-09

A C17/CUDA staging component now follows `forward.py::stage` and
`stage_ple_rows`: it checks the previous staging event without a GPU wait,
copies token IDs and completed mapped-table rows through pinned HOST
buffers, enqueues H2D copies in the original plane order, and records the
event before reuse. Row offsets allow separate segments. The outer ModelOpt
owner still needs to construct windows, gather each PLE table, schedule HOST
copies off the reactor and bind State/cache through completed forward. Strict local C17
syntax passed with the declaration stub; no target CUDA build/model test ran.

## ModelOpt mapped-table cold and reactive row path — 2026-10-09

The shared C17 PLE I/O pipeline now admits ModelOpt's ordered mapped tables.
The ModelOpt cold owner binds the checked GPU hash bytes to each table,
maps it before optional scalar reads, starts prefetch afterward, and seals
startup after the complete load. Sparse row futures and page-read retirement
reuse the existing reactive path. The outer model still needs GPU row staging,
State/buffer ownership and request completion. Strict local syntax passed;
target CUDA/numerical tests remain deferred.

## ModelOpt mapped n-gram table binding — 2026-10-09

The ModelOpt PLE catalogue now binds to the shared C17 mapped table reader
with checked shard components and borrowed n-gram geometry. This removes the
MLX-only metadata assumption in the row reader. Cold-load map/prefetch and
reactive sparse row staging still need to consume the binding. Strict local
syntax passed; GPU and numerical qualification remain deferred.

## ModelOpt serial State GDN and dense attention — 2026-10-09

The C17 binder now derives one decode GDN descriptor directly from the
original State's linear index, active/replacement recurrent banks,
convolution history and scratch arrays. It leaves State commit with the
outer owner. A no-cut prompt GDN segment binds the same State with separate
prompt-sized Q/K/V/gate/beta/Y and convolution-tail candidate loans, without
reusing decode-sized State scratch. At capacities no greater than
2048, ModelOpt attention accepts
the original absent QSA score buffer and uses the capacity-sized partial
layout. Prompt attention binds the full-row result; decode binds the compact
scratch result. A text-only single-segment attention binder maps the State
position/cache planes, resident scales and caller-owned device fault words.
Attention ABI 2 separates fixed scratch capacity from current physical
State cache extent for incremental growth.
Image/multi-segment attention, interior prompt GDN cuts, outer
staging/completion and original-weight CUDA qualification remain open.
Local strict syntax passed; no GPU/model benchmark ran.

## ModelOpt independent decode/MoE modes — 2026-10-09

Corrected a concrete source-parity blocker: TensorFold main decode uses
`moe_prefill=True`, retaining BF16 routed/shared pair outputs. Native ModelOpt
had incorrectly tied MoE pair dtype to decode/prefill and refused that path.
Scratch, face binders, MoE routing and deferred HC writeback now track the
independent original choice. Local strict C17 syntax passes; CUDA/numerical
qualification remains deferred until the full path is bound.

## ModelOpt shared buffer binding source — 2026-10-09

The C17 ModelOpt binder now connects shared Qwen buffer views and the
numerical scratch owner to embedding, BF16 HC, native faces, both shared MoE
forms, PLE, GDN/attention branch faces and final mixer/head on the same CUDA
queue. The MoE plan now owns
three distinct shared output arrays absent from the previous scratch layout.
It validates row limits and prompt head capacity. PLE still requires the
caller to stage table rows and supply State tail/status words. Decoder
GDN/attention State/cache descriptors and completed fault handling
are still unbound. Strict local C17 syntax passes; no CUDA build, original
model output or benchmark has been qualified.
The compute assembler joins the resource-bound embedding and final step to
an ordered decoder array without a redundant whole-chain check before
submission.

## ModelOpt numerical scratch owner — 2026-10-09

A C17 planner and checked CUDA owner now account for the extra BF16 HC F32
down output, split-K and separate MoE face/PLE partial banks, three shared
MoE result arrays, prompt end-row
selection and device fault words. It complements the existing Qwen
State/Buffers; decoder and State binding remain open. Local strict source
syntax passes, without a target CUDA build or model run.

## ModelOpt text compute source — 2026-10-09

The source now has one C17 call from staged token IDs through BF16 embedding,
catalogue-ordered decoder/PLE layers and final mixer/head, using the native
ModelOpt resident weight catalogue. State/cache allocation, PLE staging,
completion checks and serving admission are still missing. Local strict C17
syntax passes; no CUDA/model/performance result is claimed.

## ModelOpt final mixer and head source — 2026-10-09

The pinned final writeback, prompt end-row selection, BF16 mixer and
native-format head have a C17/CUDA source composition. A generic GPU row
gather preserves BF16/F32 bits for multiple prompt ends and reports invalid
indices after completion. The outer State/buffer binder is still missing;
this has local C17 syntax only, no CUDA build or inference result.

## ModelOpt single-segment decoder order — 2026-10-09

The C17 ModelOpt decoder now composes previous deferred MoE writeback,
optional PLE, the two BF16 HC readouts, selected GDN/attention branch and
native routed/shared NVFP4 MoE in pinned source order. It is still one
segment without the outer State/buffer binder, final mixer/head or model
serving. Only local source checks have run; no CUDA or model result is claimed.

## ModelOpt cold-load resource owner — 2026-10-09

A C17 owner now connects Reader, two-layer ReadAhead, GPU weight source,
persistent arrays, the complete text preparation call order and checked
retirement. PLE table map/prefetch now has an attached pipeline path. Outer forward,
serving admission and CUDA qualification are still open; this is local source
conversion, not a successful original-weight inference run.

## Shared CUDA resident array owner — 2026-10-09

A generic C17 persistent GPU array store now supplies the ModelOpt
preparation callbacks and tracks partial allocation ownership through checked
close. It is not yet connected to the full ModelOpt cold owner. Local source
checks only; no CUDA build or inference test ran.

## Shared CUDA direct Reader backend — 2026-10-09

The original two-slot Reader has a model-independent CUDA backend bound to
the shared memory stream, with event retirement and checked close. It is
ready for the ModelOpt cold owner, which is still unimplemented. Local C17
syntax passed against declaration-only CUDA headers; no GPU upload ran.

## ModelOpt text weight source composition — 2026-10-09

The complete text weight call order now exists as one C17 composition:
GPU norm calibration, embedding, every decoder and attached PLE, final
mixer/head, draft hook and RoPE. Mandatory callbacks delimit two-layer
read-ahead, post-layer release and PLE map/startup. The actual ModelOpt
Reader/resident store and serving binder remain open; source syntax passes,
but this is not a GPU or model-serving result.
The shared Reader.layer_names enumerator now also queues ModelOpt current and
next decoder groups in checkpoint order, excluding mapped n-gram shards.

## ModelOpt attention branch forward source — 2026-10-09

A C17 single-sequence composition now connects prepared dense ModelOpt
faces to the existing GPU attention prep, QSA, attention and gate stages.
Prefill preserves one pool then 256-row windows; decode keeps its one-step
sequence. The outer ModelOpt owner, segment/cache binding and completed
status check are still open. Strict local C17 syntax passed; no CUDA build,
numerical comparison or performance test ran.

## ModelOpt GDN branch forward source — 2026-10-09

An additive C17 composition now connects prepared dense input/output faces
around the pinned GPU GDN numerical chain for one segment. It keeps decode
convolution commit separate. The outer ModelOpt owner and full forward remain
open. The later serial source now uses
the original per-layer shift and bank flip instead of a deferred candidate
tail. Local strict C17 syntax passed;
CUDA compilation, model output and benchmarks remain deferred.

## ModelOpt BF16 PLE forward source — 2026-10-09

The PLE forward composition now submits selected-row embed, two BF16
matmuls, gate and convolution on one GPU stream, using the existing PLE and
BF16 numerical kernels. Its C17 contract checks split-K scratch and buffer
lifetimes, including in-place residual semantics. The outer model owner,
table staging and segment dispatch still need wiring; this is source-only,
with strict local C17 syntax and no CUDA build or GPU benchmark.

## ModelOpt PLE cold GPU source — 2026-10-09

The preparation scope now checks ModelOpt n-gram hash vectors through the
original three GPU-to-HOST retirements, reads both optional table scale
scalars, and prepares BF16 convolution/key/value plus F32 norms in the
original source order. The same checked PLE view is required throughout.
The table mapping/staging and outer ModelOpt model owner remain open; the
separate BF16 PLE forward source exists but is not bound. Strict local C17 syntax passes with a declaration-only CUDA
stub; no GPU qualification or benchmark ran.

## ModelOpt global embedding/mixer/head source — 2026-10-09

The native preparation scope now supports the original BF16 embedding
ownership or F16/F32 GPU cast before layers, and final mixer/head loading
after layers. RoPE remains separately callable after any draft-head phase.
The full ModelOpt model owner, PLE and branch forward are still open. Local
C17 syntax passes with a declaration-only CUDA stub; this is not CUDA or
model-serving evidence.

## ModelOpt GPU norm classification source — 2026-10-09

The ModelOpt preparation scope now casts each decoder attention HC norm to
F32 on GPU, reduces its mean, retires one host scalar per layer and uses the
existing original median/fraction classifier. It covers BF16/F16/F32 source
norms and leaves MLX calibration unchanged. The outer ModelOpt owner must
invoke this before loading the text weights. Local C17 syntax passed with a
declaration-only CUDA stub; no CUDA numerical or model test ran.

## ModelOpt GDN/attention resident source — 2026-10-09

The prepared ModelOpt dense face route now serves ordinary GDN and attention
projections as well as shared experts. C17 branch preparation retains their
original single-rank read order and GPU storage kinds. Parameter conversions
cover BF16/F16/F32 checkpoint sources. GDN now executes the original GPU
q/k/v index construction and convolution `index_select`, including the
single-rank identity case. The outer ModelOpt model owner and
branch forward remain open. One decoder layer now composes both HCs, its
branch and selected MoE resident route in source order; PLE follows later.
Local C17 syntax passed with a declaration-only
CUDA runtime stub; no CUDA compiler or GPU model run qualified this source.

## ModelOpt BF16 HC resident source — 2026-10-09

The preparation owner now loads and converts ModelOpt HC down, optional
injection, up and norm tensors on its creator GPU stream, retaining original
row order and F32 cscale semantics for BF16/F16/F32 checkpoint norms.
Persistent outputs are ready for the separate BF16 HC forward composition.
The outer ModelOpt model owner still does not call either path. Strict local
C17 syntax passed with a declaration-only CUDA runtime stub; CUDA compilation
and model numerical parity remain open.

## ModelOpt BF16 HC forward source — 2026-10-09

The C17 forward now composes the entire ModelOpt BF16 hyper-connection
read-out using GPU norm, F32-output BF16 down matmul, activation, BF16 up
matmul and mix in the original order. The resident HC loader is present but
the outer model dispatcher remains open. This source passed strict C17 syntax,
without a CUDA build or GPU qualification.

## ModelOpt mixed-face MoE source — 2026-10-09

The native CUDA composition now covers shared MXFP8 and mixed block-FP8/BF16
faces in the original MoE stage order. Decode widens the shared BF16 down
result when assigning the F32 pair slot; prompt keeps BF16. MXFP8 prefill now
has the original exponent predicate and tile-4 prompt/lane dispatch, with an
explicit unresolved state until the outer model owner performs the
first-prompt read. This is source conversion, not a running ModelOpt model:
the serving binder still rejects ModelOpt, and CUDA build, numerical equality
and performance have not been qualified. Local strict C17 syntax passed.

## ModelOpt BF16 embedding source — 2026-10-09

The original one-table BF16 embedding path now has a C17/CUDA primitive that
copies a selected GPU row into each HC stream. It keeps a checked device
fault flag for invalid token IDs. Source syntax passes; the outer ModelOpt
forward has not selected it, and CUDA/model/performance checks remain open.
[Parity scope](ALGORITHM-PARITY.md#modelopt-bf16-embedding-source--2026-10-09).

## ModelOpt mixed shared-face forward — 2026-10-09

The C17 core now consumes prepared plain BF16, MXFP8 and block-FP8 face
runs. It dispatches each original numerical kernel in run order and places
mixed-run BF16 results into their final columns on the same GPU stream. Source
contract syntax passes. The model-level loader/forward does not call it yet;
CUDA build, numerical parity and performance remain open.
[Parity scope](ALGORITHM-PARITY.md#modelopt-mixed-shared-face-forward-source--2026-10-09).

## Plain ModelOpt NVFP4 MoE composition — 2026-10-09

The C17 core now queues the original router/select/route, routed NVFP4
gate/up and down, shared BF16-table FP4 gate/up and down, intermediate BF16
SiLU and shared-slot copies in source order on one GPU stream. It yields
pair outputs and weights for the existing downstream HC path. The enlarged
contract checks stage identity and buffer ownership. Strict C17 syntax passes;
CUDA build, numerical output and throughput remain unverified. The ModelOpt
loader/outer forward still rejects this path, and MXFP8/block-FP8 shared
faces are separate work.
[Parity scope](ALGORITHM-PARITY.md#plain-modelopt-nvfp4-moe-source-composition--2026-10-09).

## Shared FP4 numerical translation — 2026-10-09

The original shared-expert Triton `_fp4mm` arithmetic now has a CUDA source
translation with the same FP4/BF16 table indexing, 16-input BF16 dot, per-block
F32 scaling, shape-only split-K and ordered reduction. Its separate activation
keeps the intermediate BF16 SiLU round. C17 shape/loan syntax passes locally.
The CUDA translation still needs build and numerical parity checks, and its
shared-memory staging is not yet the original asynchronous pipeline. ModelOpt
MoE composition and model dispatch are not wired, so this is not yet an
inference or performance result.
[Parity scope](ALGORITHM-PARITY.md#shared-fp4-triton-arithmetic-translated-to-cuda--2026-10-09).

## NVFP4 grouped expert numerical source — 2026-10-09

The complete pinned CUDA numerical body for grouped NVFP4 gate/up and down
experts is now present behind a checked C ABI. Source identity covers the
5,730-byte numerical region; the Torch/ATen launcher is replaced with a CUDA
stream launch and precomputed occupancy bound. The shared route plan now admits
the original NVFP4 prefill tile of 16 while retaining tile 64 for other
prefill consumers. The GPU remains the executor for these calculations. The
ModelOpt outer forward still does not call this target. Local C17 syntax passes;
CUDA build, numerical parity and performance are deferred until source closure
and coordinated GPU access.
The original shared expert uses the separate Triton `_fp4mm` block-FP4 path;
neither the new routed kernel nor `qmmf` replaces it. Its conversion and
the ModelOpt dispatch remain open source work.
[Parity scope](ALGORITHM-PARITY.md#nvfp4-grouped-expert-numerical-source--2026-10-09).

## NVFP4/FP8 prompt GEMM source — 2026-10-09

The original `cuda/nvfp4/prompt.cu` numerical kernel is now a Torch-free CUDA
target with a C17 ABI. It keeps BF16 operand staging, complete ordered K
accumulation, the original six prompt tiles and FP4/FP8/MXFP8 scale handling.
A local source comparison found its numerical region byte-identical to the
frozen TensorFold pin. The ABI checks GPU spans and launch geometry before
enqueue. This is a CUDA source block; the model forward has not selected it,
and no CUDA build, model test or performance comparison has run.
[Parity scope](ALGORITHM-PARITY.md#nvfp4fp8-prompt-gemm-source--2026-10-09).

## NVFP4/FP8 lane matmul source — 2026-10-09

The later ModelOpt face audit corrected this contract's split-K choice to
the actual `cuda/kernels/qmm.py` rule used by `nvfp4/linear.py`: 64-input
groups, target 192 and at most eight slices. The earlier group-32/target-160
rule belonged to a different Qwen affine4 path. Numerical parity is pending.

The complete numerical `qmmf.cu` lane kernel and `stage_fp4_kernel` from the
pinned TensorFold v0.6.1 source are now in LIE's CUDA target without Torch or
ATen dependencies. A C17 C-ABI contract validates the original fragment
weights, scale planes, BF16 input, shape-only split-K, SM90 cluster versus
ordered F32 partial reduction, output precision and stream loans. The host
launcher preserves the source kernel specializations and 4-stage pipeline;
the numerical kernel bodies match the pinned source byte-for-byte in a local
source comparison. This is an uncalled primitive: the separate original prompt
GEMM is now source-ported above, while grouped NVFP4 MoE forward, mixed-face `Concat` and outer ModelOpt model
dispatch still remain. No SSH/GPU build or benchmark occurred.
[Parity scope](ALGORITHM-PARITY.md#nvfp4fp8-lane-matmul-source--2026-10-09).

## ModelOpt mixed shared face source — 2026-10-09

The pinned CUDA preparation owner now consumes the binder's consecutive
`face` runs. Pure MXFP8 stays one E4M3/E8M0 packed run. When block-FP8 is
present, each consecutive block run keeps its packed E4M3/F32 representation,
and each plain run keeps contiguous BF16 rows. Run offsets, row counts and
original ordering are returned for the eventual `Concat` forward. The shared
gate/up and down faces are prepared after the router and before the routed
NVFP4 expert arrays. This closes source representation for the metadata
formats admitted by the single-rank shared-face binder; it does not implement
the mixed forward or connect the outer ModelOpt loader. Source syntax and diff
checks passed locally; CUDA/model/performance gates remain deferred.
[Parity scope](ALGORITHM-PARITY.md#modelopt-mixed-shared-face-source--2026-10-09).

## ModelOpt block-FP8 shared face source — 2026-10-09

The resident CUDA source now follows `Fp8BlockLinear.column_scales` and
`from_rows` for a pure block-FP8 shared face. Each projection's checkpoint
scale-inverse grid `[ceil(N/128),K/128]` is converted to F32 and repeated
into `[N,K/64]`; its weight and expanded scales are concatenated with the
other projection in original row order. The final pack uses the same E4M3
fragment byte mapping as MXFP8 and F32 scale tiles
`[Npad/64,K/64,64]`, with unit scales in padded rows. The router and routed
NVFP4 phases remain composed in original order. A later source increment above
adds mixed block-FP8/BF16 preparation; its forward kernels and the outer ModelOpt loader still remain. C17 syntax
and diff checks passed locally; CUDA/model/performance checks remain deferred.
[Parity scope](ALGORITHM-PARITY.md#modelopt-block-fp8-shared-face-source--2026-10-09).

## ModelOpt MXFP8 shared face source — 2026-10-09

The C-ABI CUDA weight path now mirrors `linear.py::_fragment_order` and
`Mx8Linear.from_checkpoint`: E4M3 bytes are permuted to the 64-row/64-input
fragment order; E8M0 per-32-input scales are tiled with exponent 127 in padded
rows. The pinned source preparation loads the shared gate/up face parts in
checkpoint order, concatenates their weight and scale rows, then packs the
result. The one-part down face follows. Router/shared-before-routed composition
is provided for plain-BF16, pure-MXFP8 and pure-block-FP8 shared MoE. A mixed
block-FP8/BF16 face still refuses explicitly. No outer ModelOpt loader or forward calls this
preparation; numerical equivalence and performance are unverified. Strict
local C17 syntax and diff checks passed; no SSH or CUDA build occurred.
[Parity scope](ALGORITHM-PARITY.md#modelopt-mxfp8-shared-face-source--2026-10-09).

## ModelOpt router and plain shared source — 2026-10-09

The resident CUDA preparation owner now follows the original main MoE's first
two phases: device BF16 conversion of the routed router and shared gate,
concatenation into `[E+1,D]`, then BF16 gate/up/down loading for the plain
shared expert. It concatenates gate before up and maps the unchanged BF16 bits
into the original `[N/64,K/64,64,64]` FP4-style table. Separate F32 unit arrays
are materialized for the transposed per-16-input scale grid and per-row scale2.
All work uses the pinned source and one borrowed compute queue. Unsupported
MXFP8 shared faces refuse explicitly before output allocation. The main MoE
routed pack now reads each projection's complete code array, then block-scale
array, then tensor-scale array before packing any projection. A composed
plain-MoE weight function preserves router/shared-before-routed order. No
outer ModelOpt loader or grouped forward
calls these blocks; ModelOpt serving and performance parity remain open.
Strict local C17 syntax passed; CUDA compiler, model and benchmarks were not
run. [Parity scope](ALGORITHM-PARITY.md#modelopt-router-and-plain-shared-source--2026-10-09).

## ModelOpt NVFP4 GPU pack source — 2026-10-09

The C-ABI weight-preparation library now has checked CUDA operations for the
original routed NVFP4 layout. The first writes the `[E,N/32,K/32,144]` block
array from resident U8 codes and E4M3 scale bytes. The second interlaces
separately packed gate and up into `[E,N/32,K/32,2,144]`, preserving the
original `pack` then `torch.stack` order; down stays single-slot. Sources and
outputs remain creator-owned loans on one stream. The preparation owner now
obtains every routed expert's checkpoint tensors from the pinned source,
stacks the code/scale arrays on the GPU, packs gate and up before interlacing
them, packs down, and publishes separate F32 global scale arrays. A failed
preparation poisons the scope and retains outstanding loans for checked close.
The complete ModelOpt loader, router, shared expert and grouped forward remain
disconnected. There is no local `nvcc`, CUDA build or model run; the CPU byte
permutation remains a layout reference, not the selected GPU loading route.
[Parity scope](ALGORITHM-PARITY.md#modelopt-nvfp4-gpu-pack-source--2026-10-09).

## ModelOpt text catalogue source — 2026-10-09

A new C17 metadata owner now selects the ModelOpt text-backbone sources across
embedding and head, global mixer, every decoder's HC and DeltaNet/attention
face, routed/shared MoE and configured PLE. The PLE owner resolves flat or
nested shard keys, preserves the original affine4/BF16/FP8/NVFP4 format
priority and validates derived row geometry. It owns only metadata allocations
and borrowed pinned-index descriptors; partial failure closes all completed
bindings. MTP and vision remain with the other fork.

The existing serving catalogue still deliberately returns `LIE_UNSUPPORTED`
for ModelOpt. This source increment has no resident GPU allocation, payload
conversion, forward dispatch or performance claim. Strict local C17 syntax
passed; model and CUDA checks remain deferred until the remaining source
conversion is connected.
[Parity scope](ALGORITHM-PARITY.md#modelopt-text-catalogue-source--2026-10-09).

## ModelOpt NVFP4 expert source — 2026-10-09

The C17 core now packs routed NVFP4 expert codes `[N,K/2]` and E4M3
per-16-input scales `[N,K/16]` into the original 144-word per-32x32 block
layout. Gate and up occupy two adjacent slots, down one slot; source bytes are
permuted without host dequantization. The model-specific single-rank MoE
catalogue binds every gate/up/down checkpoint triple, its global per-expert
scale, router, shared gate and the original shared BF16/FP8 branch. This source
is not yet consumed by the resident CUDA loader or grouped MoE forward, so it
does not admit ModelOpt serving. Strict C17 syntax passed locally; source-to-
source numeric, CUDA, model and performance gates remain deferred.
[Parity scope](ALGORITHM-PARITY.md#modelopt-nvfp4-expert-source--2026-10-09).

## ModelOpt dense binding source — 2026-10-09

The C17 source now binds complete single-rank ModelOpt dense matrices from the
pinned Safetensors index. It selects plain BF16/F16/F32, MXFP8 E4M3 plus U8
per-32 scale, or block FP8 E4M3 plus the original 128x128 scale-inverse grid,
with the latter taking precedence. A face binds its parts in order, rejects
incompatible MXFP8 mixes and records adjacent block/BF16 runs. This is
metadata-only and does not yet feed the model loader, device packing or forward;
TP row/column slices and routed experts remain open. Local strict C17 syntax
passed; model/CUDA tests and benchmarks remain deferred.
[Parity scope](ALGORITHM-PARITY.md#modelopt-dense-binding-source--2026-10-09).

## ModelOpt configuration metadata source — 2026-10-09

The C17 config parser now recognizes the original `quant_method=modelopt`
branch independently of strict MLX affine4 admission. It records the checkpoint
quantization/group, original `Config.read` defaults for omitted ModelOpt text
fields, layer/PLE selection and rotary metadata. The optional generation JSON
sidecar is read through the pinned weight index; an absent sidecar succeeds only
on `ENOENT`, while other I/O errors still fail. The model catalogue explicitly
returns `LIE_UNSUPPORTED` for ModelOpt until its non-affine weight binder and
forward path exist. MTP and vision remain separately owned. This is metadata
source progress only; no parser test, sanitizer, CUDA build, model load or GPU
run was performed. [Parity scope](ALGORITHM-PARITY.md#modelopt-config-metadata-source--2026-10-09).

## ModelOpt BF16 matrix primitive source — 2026-10-09

The first non-affine ModelOpt numerical primitive now has a C17 metadata/
resource contract and a CUDA BF16 tensor-core implementation. It follows the
pinned `bf16.py` shape-only split-K selection (BN64/BK64, target160, up to32
automatic slices), BM16 for at most128 rows and BM128 otherwise, ordered K
accumulation in F32, and a separate slice-order F32 reduction before final
BF16 or F32 output. Explicit split-K is retained when requested. The kernel
uses four warps and the original grid axes; its current WMMA/shared staging is
not yet the original three-stage Triton lowering. It is a source-only primitive,
not wired into the model binder or executor. ModelOpt checkpoint admission,
BF16 embedding/head, MXFP8/block-FP8 and NVFP4 experts still remain. No CUDA
build, numerical comparison, model load or benchmark was performed.
[Parity scope](ALGORITHM-PARITY.md#modelopt-bf16-matmul-source-port--2026-10-09).

## E4M3 PLE scalar GPU cast — 2026-10-09

The original `weights.py::table_scale` performs `.float()` on the GPU, then
reads the one F32 value on the host. The native affine4/BF16 PLE scale path now
accepts F8_E4M3 and dispatches it through the existing pinned pointwise copy
worklet with an exact finite E4M3FN-to-F32 source cast. The extractor regenerates
the CUDA facade and records this extension apart from the original PyTorch
DynamicCast body. FP8/NVFP4 table formats retain their selected-row host
conversion. This is source-only; CUDA build and numeric checks are deferred.

## Checkpoint key prefix source conversion — 2026-10-09

The C17 weight binder now repeats the pinned `weights.py::load` key probes:
`language_model.model.embed_tokens.weight` chooses the outer prefix, while
`model.language_model.embed_tokens.weight` independently chooses the layer/mixer
base. The selected names reach IO, HC, DeltaNet, attention, MoE, PLE, MTP,
norm calibration, read-ahead and the CUDA fallback-size plan. The MLX embedding
retains the original `prefix + model.embed_tokens` name; ModelOpt's BF16
embedding, alternative linears and full admission still require G5 work.
This is a source checkpoint only: no build, tests or GPU run were performed.
[Operation mapping](ALGORITHM-PARITY.md#checkpoint-key-prefix-source-conversion--2026-10-09).

## Original router compiler evidence — 2026-10-09

Existing SM121 TensorFold TTIR/TTGIR/PTX on `.158` verifies all four selected
router tile shapes, original MMAv2 warp grids, vec8/perPhase1/maxPhase8 shared
swizzle, x4 matrix-load instruction, pending-group waits and shared-byte
declarations. The cached `moe.py` hash matches the pinned reference. Native
`moe.cu` already selects these shapes/layouts in source; its **current compiled**
address/register/barrier schedule and numerical correspondence remain open.
No build, GPU execution, model read or benchmark occurred.
[Receipt](benchmarks/2026-10-09/router-original-ttgir-ptx-readonly.json).

## Original RoPE compiler evidence — 2026-10-09

Read-only inspection of existing SM121 TensorFold PTX on the dedicated `.158`
finds libdevice `__nv_cosf`/`__nv_sinf` code, including argument reduction, in
cached attention-preparation and QSA-pool specializations. No direct
`sin.approx`/`cos.approx` instruction appears in those inspected files. The
native helper already calls `sinf/cosf`; its **current generated binary** and
FTZ/numerical correspondence still require comparison. This eliminates the
source-only rationale for substituting approximate SFU trig. No build, GPU
execution, model read or benchmark occurred.
[Receipt](benchmarks/2026-10-09/rope-original-ptx-readonly.json).

## Selected MLX parity recheck — 2026-10-09

An updated source-bound review confirms where serial and collective next-piece
PLE read-ahead correspond to the pinned original for the installed affine4
checkpoint. It also isolates the remaining RoPE generated trig correspondence:
the current source names alone do not identify the installed PTX/SASS operation
or FTZ/range behavior. Unused alternative checkpoint formats are tracked
separately from this model's parity gate. No build, test, model, GPU run or
benchmark was performed. [Receipt](benchmarks/2026-10-09/selected-mlx-source-recheck.json).

## FP8/NVFP4 PLE selected-row source conversion — 2026-10-09

The pinned TensorFold table-format branch now has C17 metadata selection,
per-shard mapped code and block-scale owners, original shard-group row gather,
FP8 E4M3-to-BF16 LUT, NVFP4 E2M1/block E4M3/global-F32-to-BF16 conversion,
and actual serial/collective GPU staging through ABI3. NVFP4 cold lock is
omitted as in `NVFP4Table.lock`. Source and final staged bytes are reported
separately; format counts distinguish BF16, FP8 and NVFP4.

This is source only: no configure, build, CTest, sanitizer, GPU run or benchmark
has qualified it. G4 EXL3 table dispatch, G5 ModelOpt/BF16 linears and full
checkpoint admission, G6 TP2/broader geometry and numerical/source correspondence remain
open. The current affine4-only model admission cannot load a complete ModelOpt
checkpoint. The installed MLX checkpoint's benchmark waits for its selected
source and correctness gates; other formats need their own parity gate before
their performance comparison.
[Operation mapping](ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

## BF16 PLE source conversion — 2026-10-09

The BF16 subset of G4 now has actual source wiring from metadata binding through
the shared mapped-row pipeline to serial/collective staging and GPU embedding.
BF16 shards in the same file remain separate gather groups. Selected rows keep
order and duplicates; a single HOST values plane precedes its DEVICE copy for
each stream segment. The GPU branch preserves optional F32 scaling followed by
BF16 rounding, BF16 output and F32 sums over 32 final values before the existing
key/value projections. PLE primitive ABI3 selects the table format explicitly.

Requested storage and effective row access are distinct: original `open_table`
keeps BF16 mapped, with no read-ahead method, while the original engine still
skips cold prefetch/lock when SSD is requested. Both decisions are retained.
Actual client reports identify the effective format/storage and forecast route.
C17 bounded queues, lifecycle, resource owners and completion remain shared;
there is no new HTTP or model-family scheduler.

Focused synthetic row, pipeline lifecycle, staging, ABI and report fixtures are
prepared but not run. No configure, build, sanitizer, GPU, model or benchmark
has run for this increment. G4 is partial: FP8/NVFP4/EXL3 tables remain absent;
G5/G6 and the remaining numerical correspondence remain open. BF16 PLE support
does not admit an entirely BF16 model checkpoint. The installed affine4 model
continues to select its affine4 branch. [Operation mapping](ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

## PLE storage and segment source conversion — 2026-10-09

G1–G3 from the preceding source audit now have implementation and actual
caller wiring. The shared C17 SSD reader sorts/deduplicates global rows,
constructs component-major contiguous runs capped at 1 MiB, dispatches the
original `reads[i::batches]` partition over at most 16 workers and restores
the requested order/duplicates after reads finish. The PLE binding owns a
separate buffered RANDOM descriptor for each checkpoint file. Deferred cold
startup opens descriptors after constant checks, preserves the optional scale
step, and performs no whole-table read or page lock.

The pipeline now selects SSD or mapped RAM explicitly. Serial, collective
and legacy-session callers omit future lookup/hash work for mapped RAM while
retaining asynchronous current gathers. Collective batches gather each stream
segment separately, upload IDs first, fill all three HOST planes before their
DEVICE copies and preserve per-segment offsets. Pending segments remain owned
through actual I/O and GPU retirement. No worker or HTTP scheduling layer is
added by the staging change.

`synapse-lie-bench --ple-on-ssd` wires storage through resource planning, cold
loading and runtime construction; SSD requires 16 I/O workers. Mapped RAM is
the existing default. Recipe comparison must explicitly select SSD and its
2048-row chunk; the flag does not change chunk size or KV-cache storage.
Reports distinguish storage, forecast selection and unique versus copied row
bytes. Focused synthetic byte/lifetime/staging/report fixtures are prepared.
No configure, compilation, test, sanitizer, remote job or benchmark is run for
this increment, following the owner's implementation-first/test-deferral
instruction. G4–G6 and the numerical correspondence items remain open.
[Source mapping and deferred gates](ALGORITHM-PARITY.md#ple-storage-and-segment-source-conversion--2026-10-09).

## Current implementation gap audit — 2026-10-08

Direct comparison at `a3464f18` finds concrete remaining differences in the
Qwen inference path: the actual PLE pipeline has no original SSDTable selection,
RAM prefill schedules lookups that the original only schedules for SSD, and
collective PLE staging joins stream segments and reorders copies. Dedicated
serial staging already retains the original IDs-first and HOST-plane order.
These findings concern operations/dispatch and do not use measured timings or
equal output tokens as an equivalence criterion.

The upstream family's non-affine4 PLE/checkpoint formats, TP2 and broader
geometry remain absent from the native path. They are separately identified
from the installed affine4 single-Spark model. Raw-logprob LSE bundle and
XGrammar availability are artifact/build limits; open HC/attention/math
correspondence checks are not automatically missing code. KV4 and optional
affine4 PLE scale remain implemented with their deferred validation unchanged.
The [current gap matrix](ALGORITHM-PARITY.md#current-remaining-implementation-gaps--2026-10-08)
supersedes interpreting historical unchecked acceptance lists as current
implementation omissions. This is an audit/documentation checkpoint, with no
new inference conversion, build, test, GPU work or performance claim.

## Original PLE scale and loading sequence — 2026-10-08

Implementation comparison found that native affine4 PLE silently assumed a
unit table scale. Pinned v0.6.1 reads optional `ngram_embedding.weight_scale`
and applies it after the first BF16 rounding. Native source now binds its
single-element metadata, preserves the original GPU `.float()` then HOST
scalar read, and passes the value through resident weights to the actual
serial/collective and graph PLE descriptors. The kernel retains both BF16
boundaries and computes projection sums from the final rounded values.
The unit specialization omits the second multiply/rounding, as the original
constexpr branch does. Finite zero/negative scales are admitted explicitly.

The cold table pipeline now exposes mapping separately from prefetch: verified
constants -> original maps -> scale -> prefetch -> conv/key/value/norms.
Failed scalar copies retain their HOST destination, device loans and maps
until actual retirement/close. Shared C17 reactive serving ownership remains.
Original flat `shard_N` preference and nested `shards.N` fallback are also
implemented. Legacy staging consumers receive the same scalar metadata.

Existing fixtures are prepared for scalar binding/read failure, absent-scale
default, ABI rejection, finite scales, and mapped startup failure before any
read starts. Original pointwise source is regenerated with the admitted scalar
dtype domain; its 63 extracted numerical definitions remain unchanged. No
build, CTest, sanitizer, SDK, GPU/model run or benchmark is performed in this
increment. These acceptance checks remain deferred. Earlier KV4 build and KV8
runtime evidence do not qualify this new source.
[Source correspondence and outstanding gates](ALGORITHM-PARITY.md#ple-table-scale-source-conversion).

## Original KV4 numerical path and client source wiring — 2026-10-08

The four-bit execution branch identified in `c34f8abf` now has native source
bodies and actual caller selection. Shared CUDA `quant_scale/quant4` preserves
the original H32 stages, absmax/epsilon, IEEE reciprocal, ordered quantizer,
FP16 scale and low-nibble-first packing. Preparation dispatches BITS4 for scalar,
guarded, multistream and actual-capacity paths. Attention reads the packed cache,
unpacks unsigned codes and explicitly computes `(q-7.5)*scale*.125` before BF16
rounding and the existing ordered QK/softmax/PV/merge operations. Guards remain.

C17 State, primitive and cohort contracts now account for the actual packed
planes. K/V each use 256 bytes per position instead of the int8 branch's 512;
F16 scale, index and pooled layouts retain their original shapes. Dynamic
accounting uses 832 bytes per position plus the pooled plane. The existing
reactive owner, queue, retention, commit and teardown paths are preserved.
The benchmark's `--kv-bits 4` propagates to session, serial and collective
options. The session's existing CLI16-to-core0 BF16 mapping is also corrected.

Existing contract, State byte-lifecycle and CLI fixtures are extended for KV4;
the retired-slot original-byte oracle now covers BF16/int4/int8. These are
prepared controls, not executed results. One integrated engine/benchmark build
on the dedicated `.158` completes with exit 0 (`r18`, GCC 13.3 / CUDA 13.3,
SM121, Release, two build jobs, GPU hidden). Independent collection matches
all 89 changed source files against the local capsule delta and the new binary
SHA256 `5d26edeffbe0a2e29cdb275ea577a9f0cf98b4bd732d95c5942dc51bba6f76a2`.
The owned container and recorded processes are absent; the original lease is
free and no GPU client remains. No test, GPU/model run or new performance
measurement occurs. Focused CTest/ASan/UBSan and original-model numerical
validation remain deferred acceptance work.
[Source/build receipt](benchmarks/2026-10-08/kv4-source/checkpoint.json).
[Implementation mapping and remaining gates](ALGORITHM-PARITY.md#four-bit-kv-source-conversion)
keep the native transport mapping explicit and the complete goal open.

## Implementation-first parity and missing KV4 branch — 2026-10-08

The owner corrects the acceptance order: compare the implementations to establish
the same algorithms, then measure performance. The completed native AR runs and
their exact generated IDs are scoped runtime evidence; they do not prove whole
engine algorithmic correspondence. The proposed attention synchronization fold
was withdrawn before build or execution. No new model test or benchmark follows
this correction, and the shared C17 reactive core remains unchanged.

Direct source comparison identifies a concrete unconverted branch. Pinned
TensorFold v0.6.1 has `quant_groups_4`/`dequant_group_4`, four-bit preparation and
attention dispatch. Native numerical preparation/attention and State admission
currently support BF16/int8 only. Capacity/slot metadata already describing
four-bit sizes is not a working four-bit inference path. This omission is now
an explicit unchecked implementation requirement in the
[parity checklist](ALGORITHM-PARITY.md#implementation-correspondence-comes-first).
The int8 reference recipe remains fixed; KV4 absence is not an explanation for
the observed int8 performance difference. Next work follows source dependencies:
original quantization/packing, packed cache consumers and State/client wiring,
with grouped validation after integration.

## Matched native/original AR at 64k — 2026-10-08

The unchanged `12692f38` executable now completes a physical 65536-token prompt
and 2048 generated tokens, with every generated ID equal to the original.
This extends the integrated port's whole-request output evidence beyond 8k.
The first-three full-logit comparison remains scoped to the 8k observation;
the 64k request compares the complete generated sequence, not all State/logit
elements or task quality.

Earlier retained 64k C-entry controls used MTP depth 6. They cannot qualify the
current AR/depth-0 path, so r20 obtains one new original control for this new
point. Both entries use the same retained `context_65536_t0` token file, physical
65536 / logical 262144 / output cap 2048, chunk 2048, C1, int8 KV, fresh prefix,
temperature 1, top-k 20, top-p .95 and seed 1234. Drafting and vision are off.
All imported original module hashes equal the retained 8k original control;
the original source/recipe pins and production native executable are unchanged.
No build or source conversion occurs for this extension.

| Metric | Native C/CUDA | Original TensorFold |
| --- | ---: | ---: |
| Actual generated tokens | 2048 | 2048 |
| Prefill, s | 27.2280 | 25.8713 |
| Prefill, tok/s | 2406.93 | 2533.15 |
| Decode/inter-output, s | 72.3176 | 64.8066 |
| Inter-output throughput, tok/s | 28.31 | 31.59 |
| First output, s | 27.4146 | 26.0513 |

In this one native-first pair, native prefill is 4.98% lower and decode is
10.39% lower. The previously faster observed 8k prefill does not establish
general prefill parity. Reported loading takes 32.5781 s native and 16.6733 s
original, with native setup separately reporting 1.1764 s. These are the
entries' emitted loading/setup windows, not a matched cold/warm loading
qualification; OS page cache is uncontrolled. Original prefill seconds retain
their four-decimal reporting precision, while native times retain raw values.
No repeated performance, 128k/256k/1M fit or quality conclusion follows.

Both applications and the controller exit 0. Independent collection verifies
owned identities absent, no GPU clients and original `.158` lease free, with
model statistics and stopped reference configuration preserved.
[Complete 64k timings, input/source identities and closure](benchmarks/2026-10-08/native-original-64k/comparison.json)
retain the first AR reference for later reuse; raw evidence is under
`evidence/native-original-530a5a66-r1/r20/`. Remaining work includes the measured
performance gaps, intermediate/longer context points and broader optional
branch/fault/repeated-run acceptance. The overall goal remains open.

## HC down single-row register transport — 2026-10-08

The selected one-row tiled HC down path now transports operands within each
warp. The original ten ordered PSS additions, inverse-RMS helper, two activation
multiplications and BF16 rounding stay. Eight lanes retain four adjacent values
and the original `sum32_four` 4/2/1 butterfly. Warp shuffles move those rounded
words into the same MMA registers; inactive rows remain zero. Group32 order,
four-group lookahead, both k16 MMAs, scale/bias FMAs, split32 partials, grid and
four warps remain. One warp in the first N tile writes each normalized element
once. Multiple rows retain shared staging. No public ABI, State/KV layout,
precision, guard, C17 reactive ownership or CPU worker changes.

Incremental build r15 recompiles the HC CUDA unit and relinks in 9.4 seconds.
Production binary SHA256 is
`ad995f910848fe8edec1af1492dfa133264f1080fcc2402cb452ca9fa1cd3d95`.
A separate r18 observer verifies the complete 2048-ID output and all 248320 BF16
logits at positions 8192, 8193 and 8194 against the retained original. Every bit
matches. Its bounded trace reuses the original r13 trace and previous native r16:

| Cost per observed decode interval | Previous native | Current native | Original |
| --- | ---: | ---: | ---: |
| HC down GPU time, ms | 2.096 | 1.881 | 1.765 |
| Total GPU kernel activity, ms | 27.625 | 27.408 | 25.204 |
| Interval without traced GPU activity, ms | 5.154 | 4.498 | 2.619 |
| Separate memset activities | 115 | 55 | 2 |

Each trace contains 31 complete intervals. The preceding status-reset change
is included in the current native trace, so the overall interval change cannot
be attributed solely to HC down. Uncovered time is not an isolated reactive
penalty. HC down uses 123 registers/thread and no shared memory, versus the
previous 56 registers and 9856 shared bytes; reported local memory/thread is
zero. The original uses 80 registers and 12800 dynamic shared bytes. The new
trace also verifies the previously source-counted reduction of 60 memsets/token.

Uninstrumented r19 separately tests the production executable with physical
8192 input / 2048 output, logical 262144, chunk 2048, int8 KV, C1, AR/depth 0,
fresh prefix and the same sampling. It again matches all 2048 original IDs.

| Observation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Retained original r3 | 2208.44 | 33.03 |
| Previous native r17 | 2306.30 | 29.45 |
| Current native r19 | 2475.85 | 29.50 |

Current prefill takes 3.3088 s, decode 69.3861 s, and first output 3.5003 s.
The 0.16% decode difference from r17 does not establish a sustained throughput
gain; the remaining observed original/native gap is 10.68%. The HC down kernel
improvement is 10.25%. These observations do not establish a prefill gain caused
by the one-row change, long-context acceptance or overall performance parity.
No original rerun, per-block microbenchmark or additional generated-code audit
occurs. Both requests and independent collections finish successfully, with no
live owned identities or GPU clients and the original `.158` lease free.
[Exact outputs, source identities, trace resources and complete timings](benchmarks/2026-10-08/native-original-8k/hc-down-registers.json)
retain the scoped evidence; the remaining acceptance checklist stays open.

## Single-CTA status initialization — 2026-10-08

Two concrete launch-path changes fold resets into existing plan kernels.
Small expert routing uses a sole CTA: thread 0 clears the error flag before
the existing barrier, and the ordered scan overwrites both other counts before
downstream kernels execute. Wide routing retains its separate ordered reset.
Single-row storage attention likewise has a sole plan CTA and writes the full
status, including zero, before same-stream chunks and merge. Multiple-row
attention retains its reset and atomic aggregation. Invalid picks, position,
selection, upstream and numerical fault checks remain; arithmetic, precision,
State/KV layout, ABI, C17 reactive ownership and worker counts are unchanged.

For this model's one-row decode, source accounting removes 48 routing and
12 attention `cudaMemsetAsync` submissions per step. No new trace was collected
to claim a measured launch count. The device-hidden incremental build completes
in 12.9 seconds, recompiling only the two CUDA translation units and relinking.
Production binary SHA256 is
`ea1107bab79130b9cc45f2b1ac5c1f9fbb4b608019bdb506369a0d7a9ad2a083`.

One complete uninstrumented r17 request reuses the original r3 result. Physical
8192 input / 2048 output, logical 262144, chunk 2048, int8 KV, C1, AR/depth 0,
fresh prefix and sampling remain fixed. All 2048 output IDs match exactly.

| Observation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Retained original r3 | 2208.44 | 33.03 |
| Previous native r15 | 2289.60 | 29.20 |
| Native initialization correction r17 | 2306.30 | 29.45 |

Native r17 prefill takes 3.5520 s, decode 69.4993 s, and first output 4.0184 s.
Decode is 0.86% above native r15 and 10.82% below the retained original in these
single observations; neither a sustained gain nor full performance parity is
established. No original rerun, microbenchmark, new full-logit trace or fault
injection occurs. The prior complete first-three-logit evidence retains its
`7a3e599a` scope. This whole-request result does not extend physical-context,
optional-branch or failure qualification.

All exits are zero. Independent collection verifies no live owned identities,
no GPU clients and the original `.158` lease free; model statistics and the
stopped reference configuration remain unchanged. Remaining work is decode
parity and the [current acceptance checklist](ALGORITHM-PARITY.md#current-acceptance-checklist),
including longer physically occupied prompts and broader branch coverage.
[Source identities, exact output and timings](benchmarks/2026-10-08/native-original-8k/status-initialization.json)
are retained with raw local evidence under
`evidence/native-original-530a5a66-r1/r17/`.

## Focused decode corrections preserve exact outputs — 2026-10-08

The measured decode gap now has two targeted numerical implementation changes.
KV8 attention removes redundant finite checks after both FP16 scale planes have
passed their collective finite/nonnegative admission. For int8 codes,
`abs(code + 0.5) <= 127.5`, and finite FP16 scales are at most 65504. Even the
intermediate product before division by 128 is below `2^24`; F32 multiplication
and the final BF16 cast cannot overflow. The arithmetic expressions, initial
scale checks, score/output checks and shared-reader retirement remain intact.

HC upmix now loads single-row operands directly into the same MMA registers,
with the existing four-group lookahead. It preserves the original group32
order, paired k16 MMAs, scale/bias FMAs, per-stream BF16 boundaries, sigmoid and
ordered stream accumulation. The `(1,80,1)` grid and 128-thread blocks remain.
The final mixed tensor/group-sum exchange still has its CTA barrier; multiple
rows retain shared staging. No ABI, State/KV format, reactive owner, worker,
precision or model formula changes. Provenance remains the frozen original
`qmm.py::_qmm_upmix` at `17c73e189f5e6a5304cda7ea37f086f9c49b4788`;
operand transport and the redundant-check proof are native implementation work.

All complete requests still match the retained original's 2048 generated IDs.
Uninstrumented observations use the same physical 8192-token prompt, logical
262144 window, chunk 2048, int8 KV, C1, AR/depth 0 and seed/sampling:

| Native observation | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Previous corrected engine, r12 | 2391.6 | 28.58 |
| KV8 check cleanup, r14 | 2435.4 | 28.37 |
| KV8 cleanup and HC transport, r15 | 2289.6 | 29.20 |
| Retained original r3 | 2208.4 | 33.03 |

The newest decode observation is 2.2% above native r12 and 11.6% below the
original; these single observations do not establish a sustained gain.
The original is not rerun. A separate native-only r16 observation compares
all 248320 BF16 logits at positions 8192, 8193 and 8194 with retained original
r5: every bit matches. It also preserves the complete 2048-ID sequence.

The bounded r16 trace reuses the original r13 trace. For 31 complete decode
intervals, HC upmix GPU cost falls from 2.892 to 2.666 ms/token and attention
chunks from 1.232 to 1.141 ms/token. Original values remain 1.944 and 0.526 ms.
QMM/expert totals stay close across traces. Total native kernel activity falls
from 27.985 to 27.625 ms/token, while the observed wall interval increases from
32.620 to 32.838 ms because uncovered intervals are longer. This distinguishes
the kernel improvement from unproven overall or reactive performance claims.

Incremental builds take 13.1 and 8.3 seconds; current production binary SHA256
is `b79ba9a404f671f70c1f1dac9b89bd16b2ac7dff5dcde14b1e91ccd2c7a67c9b`.
The changes touch only attention and HC CUDA sources. The focused GPU requests,
observer link and trace collection finish successfully; independent closure
finds no owned jobs or GPU clients, the original lease free, and model/reference
state preserved. Remaining work is the measured HC/attention and launch cost,
followed by wider context/concurrency qualification.
[Receipts, exact-logit hashes and trace costs](benchmarks/2026-10-08/native-original-8k/decode-corrections.json)
retain every observation, including the KV8-only run with no throughput gain.

## Decode gap localized by paired whole-engine tracing — 2026-10-08

The corrected `724e85c6` engine and unchanged original both complete the same
8192-token prompt / 2048-output request under a bounded Nsight observation.
Every generated ID still equals the retained uninstrumented original r3.
Only positions 8208 through 8239 are captured; 31 complete embedding-to-embedding
intervals provide the comparison below. These are instrumented diagnostics,
not replacement throughput results or repeated performance qualification.

| Observed cost per decode step | Native | Original |
| --- | ---: | ---: |
| Embedding-to-embedding interval, ms | 32.620 | 27.831 |
| Union of GPU kernel activity, ms | 27.985 | 25.204 |
| Time without traced kernel/copy/memset activity, ms | 4.579 | 2.619 |
| Kernel launches | 999 | 875 |
| Device memset activities | 115 | 2 |
| HC upmix GPU time, ms | 2.892 | 1.944 |
| HC down GPU time, ms | 2.115 | 1.765 |
| Attention chunks GPU time, ms | 1.232 | 0.526 |

The major identified kernel differences are HC upmix/down and attention chunks;
each has the same observed grid/block geometry as its original counterpart.
Grouped QMM and expert GPU totals are close. The extra uncovered interval is
not an isolated cost of reactive scheduling: it can include host execution,
launch gaps and synchronization. Both observed AR paths remain eager. Preserve
the C17 resource/reactive owner and finite/fault propagation while addressing
the measured kernel staging and excess launch/initialization costs.

Production source and executable are unchanged. The native observer links
existing objects into a separate executable; the original observer surrounds
unchanged calls with profiler start/stop. Existing Nsight is mounted read-only,
no dependency is installed, and no full CUDA rebuild occurs. The fresh original
run supplies its missing execution trace, rather than repeating the previous
throughput comparison. All child exits are zero; independent collection confirms
owned process trees gone, GPU empty and original lease free. Model statistics
and the stopped reference configuration are preserved.

[Trace receipt and grouped costs](benchmarks/2026-10-08/native-original-8k/decode-profile.json)
retain binary, profiler and trace hashes. Raw receipts, the full kernel/API
report and collection diagnostics are in `evidence/native-original-530a5a66-r1/r13/`;
the two small SQLite traces remain in that persistent directory on `.158`.
The first report reader rejected a historical embedding-axis assumption;
the corrected reader uses the observed common grid `(1,80,1)`, with no new GPU run.
The remaining acceptance is unchanged: improve decode, then extend physical
context/concurrency coverage. The uninstrumented 8k result below remains the
current scoped throughput evidence.

## KV8 attention corrections restore the observed logits — 2026-10-08

The current complete native engine produces exactly the original 248320 BF16
logits after the retained 8192-token prompt and at both following decode steps.
All three selected IDs now match, including the formerly differing third ID
4087. This is a real whole-model result on `.158`, with a 262144-token logical
window, chunk 2048, int8 KV, AR/depth 0, C1 and the same seed/sampling. It is not
an extended-context or repeated performance qualification.

The subsequent uninstrumented r12 request also matches **all 2048 generated
IDs** from the retained original r3, both with process exit 0. The unchanged
original was not rerun. In this single case:

| Metric | Corrected native C/CUDA | Retained original TensorFold |
| --- | ---: | ---: |
| Physical prompt / generated IDs | 8192 / 2048 | 8192 / 2048 |
| Prefill, s | 3.4253 | 3.7094 |
| Prefill, tok/s | 2391.6 | 2208.4 |
| Inter-output throughput, tok/s | 28.58 | 33.03 |
| First output, s | 3.6213 | 3.8967 |

These equivalent-output observations put native prefill 8.3% above this
reference and decode 13.5% below it; broader performance acceptance remains
open. [Corrected comparison](benchmarks/2026-10-08/native-original-8k/corrected-comparison.json)
retains original/native evidence identities and the exact-sequence result.

The first defect was the native KV8 V transpose's word/byte selection: some
codes came from different key rows than their probabilities and scales.
Correcting it reduced the first observed attention residual mismatch from
6949 to 18 of 20480 elements, and full post-prefill logit RMS error from 1.09259
to 0.134979. The complete r8 request still diverged and is retained as a failure.
The next observation found all 122880 captured F32 partial outputs exact; the
remaining difference was in merge normalization. Restoring the original
reciprocal multiply/first-H32 FMA rounding removes the observed logit difference.
No model algorithm, precision, cache format or reactive owner is replaced.

Only `kernels/cuda/attention.cu` changes production computation. Incremental
production builds r10/r11 each complete in about 14 seconds, reusing other objects.
The current executable SHA256 is
`b06507baeafdefd8485bdc23b3a23a5c06b834af3c6b9d88e46fb9a51cd12524`.
Read-only observers use separate executables linked from production objects;
their timings are invalid. Later corrected-native observations reuse retained
original traces rather than rerunning the unchanged original.
[Diagnosis and scoped receipts](benchmarks/2026-10-08/native-original-8k/forward-diagnosis.json)
retain failed runs and all source/binary identities. Raw evidence is under
`evidence/native-original-530a5a66-r1/`; r11 independent closure confirms no
owned jobs/GPU clients and a free original lease. The same independent closure
holds for r12. Remaining work is the decode gap and extended physical-context,
concurrency and feature qualification; this result covers the stated AR case.

## First complete native/original request compared — 2026-10-08

Both engines finish the same retained occupied-context input on dedicated
`.158`: physical prompt 8192, logical window 262144, chunk 2048, int8 KV,
one request/slot, graphs configured, AR/depth 0, vision off, seed 1234, temperature 1,
top-k 20/top-p 0.95, fresh prefix and 2048 actual generated tokens. This is the
existing context extension, not an original recipe smoke text or the five-slot
MTP headline configuration. No model download, full CUDA rebuild or per-block
test campaign was needed.

| Metric | Native C/CUDA | Original TensorFold v0.6.1 |
| --- | ---: | ---: |
| Process exit | 0 | 0 |
| Prefill reported, s | 3.3758 | 3.7094 |
| Prefill, tok/s | 2426.7 | 2208.4 |
| First output, s | 3.5547 | 3.8967 |
| Inter-output throughput, tok/s | 29.01 | 33.03 |
| Actual outputs | 2048 | 2048 |

The native weight load takes 32.086 s, followed by 1.184 s of engine setup;
the original reports 29.615 s for engine construction. These startup fields
have different scopes and are retained separately from request timing.

The first two generated IDs match; token index 2 differs (native 310,
original 4087). These are single-run observations with different decode
sequences, **not numerical parity or an equivalent-output performance pass**.
The next work is to resolve that first divergence before extending performance
runs. [Machine-readable comparison](benchmarks/2026-10-08/native-original-8k/comparison.json)
retains geometry, hashes and closure; raw logs/IDs/telemetry remain under
`evidence/native-original-530a5a66-r1/r3/`.

Read-only observation of the first three output positions (r5) localizes the
difference before sampling: the original Python sampler selects all three
native IDs when replayed on the captured native candidates. The first full
post-prefill logits already differ (732/248320 BF16 elements equal, maximum
absolute difference 7.75). The remaining correction is in the model forward;
matching the first two sampled IDs was not numerical parity. Both AR requests
use the original draft-disabled serial twin, whose graphs are absent: primary
graph configuration does not imply replay on this path. The observer reuses
production objects in a separate executable, leaves original calls unchanged,
and produces no valid performance measurement. Raw logits/candidates, sampler
replay, failed r4 observer link and completed r5 closure are retained under
`evidence/native-original-530a5a66-r1/`.

The complete run found and corrected two integration errors: a one-million-row
limit rejected the original flattened 512-expert down table (1310720 rows), and
the serial n-gram owner confused heads per order with total heads, including
its current/forecast allocation. Four C files changed; the existing CUDA
objects were reused. Incremental r8/r9 builds exit 0 in roughly 8 seconds each.
The tested r9 executable SHA-256 is
`03273205e0aa2ed30662f9b3bd0ce9c77d53c9275811e5dd999a7e3bd9aaefa9`.
The r1/r2 failures and their real child exits remain recorded. Final independent
collection confirms both owned process trees gone, no GPU clients and the
original lease free; model file stats and the stopped reference are preserved.

## Complete native build linked — 2026-10-08

The actual CMake `synapse-lie-bench` target now compiles and links on dedicated
`.158`: GCC 13.3, CUDA 13.3, Release/SM121, two jobs, `BUILD_TESTING=OFF`, native
loading enabled and the embedded Python path disabled. Both r6 and r7 exit 0;
r7 emits no warnings and preserves the r6 executable SHA-256
`2641190b5154509ad537b2c157bc68e1b3ad1a41ba9c48a5bca89db5080c0bdd`.
The ARM64 ELF needs CUDA, the C/C++ runtime and libm; no Python/Torch dependency
appears in its direct dynamic dependency list. This is build evidence only.

Integration fixes add missing C17 CUDA enum/struct tags, imported assertion and
launch/type declarations, original dtype-aware cast overloads, valid macro and
extended-lambda syntax, and internal linkage for the non-template top-k kernel
shared by top-k/sort translation units. Numerical function bodies remain intact;
compiler-diagnosed C statement layouts are split without changing expressions
or their order. Extraction scripts and their generated metadata stay together.

Raw logs/exits are in `evidence/native-integrated-ecf60aaf-r1/`; the initial
through r5 failures and connection failures are retained. To collect all layout
diagnostics in one build, r5-r7 use `-Wno-error=misleading-indentation`; all
reported layout warnings are fixed by r7. Numerical compiler options stay.
Changing global C flags invalidated mixed C/CUDA Makefile targets, so subsequent
corrections retain one configuration and reuse unchanged objects. There is one
persistent source/build tree, no model payload read, no GPU device exposed and
no test execution. The next step is the grouped original/native comparison on
the frozen profile and identical prepared IDs; numerical/performance acceptance
remains open. No per-block test or further source-audit campaign is added.

## Conversion closure priority corrected — 2026-10-08

The owner identified excessive delay: source audits, refactoring and generated
instruction acceptance had become interleaved with functional conversion.
Recent audit checkpoints are not newly converted code blocks. Freeze the
implemented numerical source and original recipe; close one coherent actual
engine/benchmark build and fix concrete integration defects. Keep frontend/Jinja,
further optimization and universal PTX/SASS identity out of source-closure work.
Tests remain postponed until functional integration is complete, followed by
one grouped original/native correctness/performance campaign. No build or test
ran in this priority correction; current binary/parity/performance remain
unproven. [Closure order](ALGORITHM-PARITY.md#conversion-closure-priority).

## Selected QMM/expert and forward source review — 2026-10-08

At `0fbe2ed3`, direct source diffs show original QMM decode/prefill and expert
numerical helpers/kernel bodies are present, with the listed native fault guards
and invalid-ID checks. Current actual serial bindings keep MoE-prefill arithmetic
and original selected tile/declared build options. The group64 grouped QMM path
is not selected by this group32 model. These findings narrow the next source
review to remaining mappings; no numerical body is rewritten or requalified.
No build/test/compiler/SDK/GPU/model/remote action ran. Installed generated code,
whole-model parity and repeated matched PP/TG remain deferred.
[Exact source scope](CUDA-QMM-EXPERT-SOURCE-AUDIT.md).

## Shared FP32 normalization extraction — 2026-10-08

Following `50c9cca7`, HC/RMS, PLE, attention preparation and QSA pooling
share private FP32 root/division/inverse-norm helpers. Existing fused and
separate mean sequences remain explicit; reduction order, BF16 boundaries,
dimensions and reactive resource ownership stay. This is source extraction,
not a measured improvement or newly accepted generated-math equivalence.
Historical cache paths were unavailable locally; no new build/test/compiler/
GPU/model/remote execution ran. Source and installed acceptance remain distinct.
[Scope](CUDA-TRITON-F32-SOURCE.md#shared-normalization-extraction).

## Shared Triton FP32 numerical source — 2026-10-08

Following `b2097e06`, separate, fragment-fused and selected paired tiled HC
now use the pinned Triton-derived FP32 exp/full-div/sigmoid/SiLU operations
instead of HC `__expf` and ordinary denominator division. The private reusable
helper also supplies existing HC prefill, attention, PLE and router exp/div
wrappers. Original BF16 boundaries, selected S4 scaling, H32 reciprocal/FMA
specialization and original CUDA GDN/expert `expf` arithmetic stay.

This advances inference source correspondence. Native Jinja/template/text
frontend work is explicitly excluded from prepared-ID inference completion.
C17 ABI, State/resources/reactive scheduling/workers and numerical launch
geometry stay. No build, test, preparation, SDK, GPU, model or remote activity
ran; actual generated/numerical/performance acceptance remains postponed.
[Exact scope](CUDA-TRITON-F32-SOURCE.md),
[conversion checklist](ALGORITHM-PARITY.md#remaining-inference-source-work-before-the-grouped-test-campaign).

## HC paired raw-input prefetch source — 2026-10-08

Following `6a21b77d`, actual tiled HC guarded/unguarded launch wrappers select
the paired raw-input executor. The retained direct-load compiler policy gives
distance2 outer iterations with GPI2: four distinct raw group slots. Down now
prefetches H/SCALE/words and normalizes on current-group consumption. Up/mix
prefetches ACT/words per stream. Complete B/A registers retire each slot before
g+4 refill; actual tail groups decrease wait allowance3/2/1/0 and fully drain.

Original selected dimensions, grids, arithmetic/BF16 order and C17 reactive
State/resources/credits/workers stay. SCALE's admitted four-byte alignment
retains a bitwise cp4 fallback. Declared shared-array sums are9856/down and
6144/up bytes; no compiled footprint or performance gain is claimed. Shared
MIT transport/ring helpers remain private numerical components. Source is
uncompiled/unrun; installed scheduling/layout/math/resources and whole-model
matched performance are still deferred. No build, test, preparation, SDK, GPU,
model or remote activity ran. [Exact scope](CUDA-HC-DECODE-PAIRED-SOURCE.md).

## HC decode operand/register and parameter source — 2026-10-08

Following `d921ce85`, selected HC decode now produces complete raw four-word
columns and both B/A k16 register tiles before ordered MMAs. Down follows the
retained MMAv2 N-first warp/register repetition, consistently across operands,
parameters and output writers. Original launch coordinates are restored.

Parameters and up/mix XS feed post-dot affine operations; they now load directly
into registers, with N324 pair masks and zero padded rows, rather than joining
the native dot staging. Selected declared shared arenas become6400/down and
4608/up bytes; this is not compiled footprint or a measured gain. C17 reactive
State/resources/workers and the extended ABI stay. Source is uncompiled/unrun.
The remaining native group-ring versus original GPI2 outer-loop scheduling
and actual compiler-layout/math/resource acceptance are explicit. Builds and
tests remain postponed. [Exact scope](CUDA-HC-DECODE-STAGING-SOURCE.md).

## Original tiled HC decode selection — 2026-10-08

Following `27f29b7b`, eligible original decode now binds already resident tiled
HC down/up weights and unpadded group-major parameters instead of the legacy
fragment layout. Shared C17 admission accounts exact tiled extents; raw adjacent
nibble operands and N324's eight-byte parameter stride/final mask are explicit
in the numerical source. Original internal XS/UP no longer write extra global
intermediates in this branch. Graph/serial/collective and final-mixer bindings
are present; the appended HC source layout requires all consumers to rebuild.
Reactive ownership, State, streams, guards and stage arenas stay. Source is
uncompiled/unrun; staging/register/generated/model/performance acceptance remains.
[Exact scope](CUDA-HC-DECODE-TILED-SOURCE.md).

The owner clarified that Jinja/tokenizer frontend completion is separate from
inference with prepared physical IDs. Newly started, uncompiled BPE WIP and
official reference text were preserved under local ignored
`evidence/tokenizer-bpe-source-r1/deferred-frontend`; they are not selected or
committed as engine conversion. The engine operation/dispatch conversion has
priority. Builds and all tests remain postponed; no host/model operation ran.

## Shared original prompt normalization and JSON extraction — 2026-10-08

Following `195f6eb6`, shared C17 `lie_prompt_messages` now has original leading
instruction merge, later-role mapping, text/visual-part guards and metadata
preservation bodies. Original tool-argument JSON object conversion follows the
message transformation. Exact five-message late-system probe body uses the
render callback with generation prompt false and original user fallback.

The existing bounded native JSON parser/serializer is extracted from grammar
request ownership into one shared component. Grammar readers and the new
normalizer use original duplicate order, counted Unicode and existing CPython
C number operations; grammar admission and request precedence stay. One bounded
prompt arena copies input, owns all projections and retires numerical scratch
before publication. Future native rendering borrows the normalized graph directly;
optional JSON export is materialized only on explicit get and can be disabled.
No serialization/reparse phase is forced into original rendering. No interpreter/JSON-C/HTTP/CUDA dependency or worker/model
State change is introduced. Derived source retains capsule Apache-2.0 notices.

No configure/build/preparation/test/sanitizer/SDK/GPU/model/remote execution ran;
all checks remain postponed. Source is uncompiled and actual template/encoder/
model/client/HTTP selection remains open; no full frontend or performance
acceptance is claimed. [Source and remaining gates](PROMPT-MESSAGES-SOURCE.md).

## Shared native output decoder, streaming and stopping source — 2026-10-08

Following `c27ed22b`, a shared C17 BPE/ByteLevel decoder now reads actual
tokenizer vocabulary/added IDs into an immutable bounded HOST owner. Original
UTF8 token strings are retained; each decode converts the whole token-byte
vector before UTF8 loss, with whole-token literal fallback and no cold byte cache;
unknown IDs are omitted and specials retained. Counted values/output preserve
NUL. The additive counted JSON helper leaves existing metadata names NUL-free.
Original StreamDecoder before/after windows, Unicode suffix slicing, EOS filtering
and final snapshot now have shared C17 bodies. StopStrings physical tail/filter/
decode and full/partial visibility preserve the original token-by-token rule.
History/text/stop storage is admitted upfront; hot work is caller-loaned and
allocation-free. Core-only/shared core source binding is present, without an
HTTP/Rust/Python dependency. Scheduling/resources/workers, existing ABI and State stay.

Official Tokenizers0.23.1 source/license was independently fetched at
`7f1623b90b5adfb9bc327d4c3468d2f70bbce262` for derivation. No configure/build/
preparation/test/sanitizer/SDK/GPU/model/remote-host execution ran. Tests remain
postponed. Actual model tokenizer selection, template/full
prompt encoding and real client/HTTP integration remain; source is uncompiled/
unselected and gives no model/performance acceptance.
[Decoder scope](TOKENIZER-DECODE-SOURCE.md),
[streaming/stop source](TOKENIZER-STREAM-SOURCE.md).

## Complete HC decode producers — 2026-10-08

Following `657606b1`, fused decode down now has complete vector4 normalized
producers shared by NORMED/MMA/group sums. Selected down/up retain original
GPI2/ten-group loops. Complete rounded UP/NORMED producers precede gate and
ordered stream arithmetic; final raw BF16 replaces the preceding F32 scratch
conversion before vector group sums. Padded inverse computes from epsilon;
masked activation-group sums now use zero instead of copying the last row.

Grids/shared declarations/barriers, eligibility/fallback, ABI/State and C17
reactive/resource ownership stay. No configuration/build/preparation/test/
sanitizer/SDK/GPU/model/remote execution ran. Tests remain postponed. Source
producer conversion advances; actual original/native packing/staging/register
and generated/resource/math correspondence, whole-model integration/parity
and matched performance remain open.
[Scope](CUDA-HC-DECODE-PRODUCERS-SOURCE.md).

## Complete HC producer phases and BF16 retention — 2026-10-08

Following `e148180a`, fused write/norm now completes each original PAD-wide
partial/slot/H/scale producer before its consumers. All residual stores precede
square sums; all normalized stores precede group sums. Separate HC and prefill
output retain their rounded BF16 values directly for stores and F32 consumers,
avoiding repeated conversion through the opaque packing path. Original ordered
arithmetic, grids/shared arrays/barriers, ABI and C17 reactive owners stay.

Retained original five-mode TTGIR declarations, selected PTX0..3 and SASS0
passages were read in memory. They identify scalar HC normalization, raw BF16
stores and the existing fused inverse boundary. The historical fixture remains
rows7/D2560/S4/slots9/parts3, not model-specialization or current qualification.
No configuration/build/preparation/test/sanitizer/SDK/GPU/model/remote execution
ran. Tests remain postponed. Registers/spills, generated/numerical identity,
whole-model integration and matched performance remain open.
[Scope](CUDA-HC-PHASES-SOURCE.md).

## Complete fused HC source — 2026-10-08

Following `7fe93b1a`, prefill upmix restores the original full MMA→BF16→blocked
conversion before gate/mix. Complete four-channel NORMED/optional-UP/MIXED
producers and direct vector group32 sums replace the preceding final F32
scratch exchange. The retired stage arena is reused with publication/reader
retirement barriers; its existing declared size stays. Stream loops and
selected D2560/S4/LOW320 become constant source dispatch.

Fused write/norm now has complete four-channel branch/partial/slot/H/scale and
packed output producers, retaining ordered math/PSS/inverse/group sums. Decode
down/up also retains selected original dimensions/streams/low/SK32/injection
constants and explicit rounded F32 boundaries. Existing numerical stage/MMA
order, eligibility, startup byte gate/fallback and C17 reactive ownership stay.
Public ABI/State, workers and separate MTP/vision integration stay.

No configuration/build/preparation/test/sanitizer/SDK/GPU/model/remote execution
ran; tests remain postponed. Source layout correspondence advances conversion;
actual original generated HC layout, resources/hazards/math, complete-model
parity and matched performance remain open. [Scope](CUDA-HC-FUSED-SOURCE.md).

## Complete HC/RMS/stream-add producer source — 2026-10-08

Following `4205d00e`, separate HC writeback/norm512/act320/mix now use complete
four-channel input/output producers while retaining ordered per-channel math,
BF16 residual FMA, PSS and group sums. Shared RMS reads complete eight-channel
BF16 and four-channel F32 producers, uses original paired F32 normalization
and packed BF16 output. Stream addition now uses the retained original
`add.bf16x2` lowering. Alignment fallbacks preserve two-byte BF16 loans and
odd RMS input strides. Actual HC text-model callers reach these private bodies;
RMS/add currently serve existing MTP input primitives, not an AR prefill claim.

C17 reactive/worker/resource ownership, grids, source shared declarations,
public ABI/State and separate MTP/vision integration stay. No configuration/
build/preparation/test/sanitizer/SDK/GPU/model/remote execution ran; tests remain
postponed. Original RMS/add compiler text guides this source increment;
generated HC identity, resource/math acceptance, full-model parity and matched
performance remain open. [Source scope](CUDA-HC-RMS-PRODUCERS-SOURCE.md).

## QSA original parallel integer selection source — 2026-10-08

Following `276f3c1d`, tiled QSA selects each radix byte with the original
parallel histogram total/inclusive-prefix/maximum/above-count formula. This
replaces the preceding single-thread descending histogram scan. Cutoff bytes
remain at their original key positions and later passes compare full leading
prefixes. Common integer sum/prefix/max use parallel cross-warp trees instead
of serial per-thread traversal of warp totals. Small and tiled callers share
these helpers. Stable IDs/ties/signed zeros, tail, TOP stop, launch grids and
the existing shared declaration stay.

C17 reactive/resource ownership, worker counts, stream/status/span loans,
public ABI and persisted State stay. No configuration/build/preparation/test/
sanitizer/SDK/GPU/model/remote execution ran; tests remain postponed. Current
generated integer/layout/resource/race acceptance, full-model parity and matched
performance remain unaccepted. [Source scope](CUDA-QSA-SELECTION-SOURCE.md).

## Complete current attention merge source — 2026-10-08

Following `770bb2ea`, actual serial storage and multistream now share the
original merge producer/register pipeline: warp+4*j heads, eight channels per
lane, independent metadata and paired F32 accumulation. Shared denominator
conversion precedes explicit division; KV8 restores the full local/shared/
matrix H32 sequence and paired scale/BF16 output. Current grids were already
`(rows,2)`/128 threads and stay. The legacy standalone merge remains separate.
Historical KV8 compiler text supplies source mapping, not current v0.6.1
generated acceptance. Native guards, unique denominator writers and aligned4
fallback remain explicit additions. Declared shared bytes are64 BF16/4096 KV8;
no compiled allocation or performance result is established.

Public ABI/State, C17 reactive composition, workers and allocation/event/stream
owners stay. No configuration/build/preparation/test/sanitizer/SDK/GPU/model/
remote execution ran; tests remain postponed by the owner's instruction.
Generated layout/math/resources, full-model parity and matched performance
remain unaccepted. [Source scope](CUDA-ATTENTION-MERGE-SOURCE.md).

## Original preparation and QSA partner producers — 2026-10-08

Following `54760ef5`, preparation and pooling restore the original explicit
partner producer before RoPE. Preparation rereads projected partner channels
and weights; pooling rereads/averages all four partner cache rows. Both apply
the same reciprocal norm with an independent weight/BF16 boundary, replacing
the preceding normalized-channel shuffle. Four-channel preparation/pool vectors,
eight-channel score vectors and the pooled output preserve public aligned4
loans. Existing RMS/score arithmetic, shared rotary helper, BITS/MODE dispatch,
kernel grids/shared arrays and fault publication stay.

Actual serial/storage/multi callers reach these shared private bodies through
the same C17 reactive block composition. Ownership, workers, allocations,
streams, public ABI and separate MTP/vision integration stay. No
configuration/build/preparation/test/sanitizer/SDK/GPU/model/remote process ran;
all tests remain postponed. Current access packing/math/FTZ/resources, full-model
numerical parity and repeated matched performance remain unaccepted.
[Complete source scope](CUDA-ROTARY-PRODUCERS-SOURCE.md). Earlier receipts retain
their recorded identities.

## Attention KV8 complete raw producer source — 2026-10-08

Following `7cea2b50`, KV8 converts complete raw-code and F16-scale tiles into
the original operand layouts before dequantization. Both K and V use the
original separate FP32x2 add/multiplies and packed RN BF16 conversion; V's full
raw byte transpose precedes QK. Q/P restore original vector shared reads and
vec16 sectors. P matrix stores use packed BF16 conversion and reuse raw shared
space after all readers retire. The KV8 shared arena declaration shrinks from
43008 to24576 bytes; explicit448-byte reduction/softmax arrays stay. This18432
byte source reduction has no accepted compiled/performance result.

Current serial storage, multi and standalone KV8 share this private producer.
Numerical order, chunk/tile/grids, public ABI, C17 reactive ownership, workers
and model/state/stream/event allocation owners stay. Legacy BF16 retains its
preceding producer. Retained historical KV8 TTGIR/PTX provides source mapping;
installed current v0.6.1 KV8 specialization still requires acceptance.

No build/preparation/test/sanitizer/SDK/GPU/model/remote process ran; all tests
remain postponed. Current generated layout/math/resources, whole-model parity
and matched prefill/decode performance remain unaccepted. Historical receipts
remain unchanged. [Current scope](CUDA-ATTENTION-MATRIX-SOURCE.md) and
[source derivation](../third_party/tensorfold-attention-kv8-source-audit.json).

## Attention BF16 global and shared producers — 2026-10-08

Following `31fd24d5`, BF16 Q/K/V global producers now retain original
eight-channel vectors in warp+4*i rows. Original PTX shows K conversion uses
two N32 shared exchanges, correcting the earlier direct/register interpretation.
Source restores both exchanges, vector stores and eight x4 reads per pass,
borrowing the existing KV shared tile. Softmax accumulator rescale precedes
P conversion/store and denominator update follows PV. Public ABI, source shared
sizes, C17 reactive ownership and workers stay. KV8 producers remain separate.

No build/preparation/test/sanitizer/SDK/GPU/model/remote process ran; all tests
remain postponed. Actual current serial specialization, addresses/registers,
resource footprint, whole-model parity and performance remain unaccepted.
Earlier source/qualification receipts retain their identities.
[Current source scope](CUDA-ATTENTION-MATRIX-SOURCE.md).

## Attention complete matrix-input source — 2026-10-08

Following `ef68d536`, shared attention chunk source retains complete K inputs
before reusing its existing shared tile for V. V loads/dequantization now precede
QK as in the original. Q/P use complete x4 matrix-load fragments; current BF16
storage/multi restores original vec8 shared sectors, matrix P stores and
transposed V loads. KV8/legacy packed K order stays, with complete retained V
pairs. Same MMA/softmax/rounding, chunk/tile/grids, shared-array sizes and public
ABI; C17 reactive ownership and HOST workers stay. An explicit CTA read frontier
precedes K/V reuse; V fault detection moves earlier.

Original retained TTGIR/PTX supplies instruction/layout evidence, not current
qualification. No configuration/build/preparation/test/sanitizer/SDK/GPU/model/
remote execution ran; all tests remain postponed. Complete register lifetimes
and installed footprint/packing require later acceptance. K conversion/native
shared staging and generated whole-pipeline/numerical/performance gates remain
open. Historical receipts stay unchanged.
[Matrix source and remaining gates](CUDA-ATTENTION-MATRIX-SOURCE.md).

## Shared C17 grouped-decode capacity queries — 2026-10-08

Following `02b961bd`, exact grouped-decode kernel capacities are now queried
once per matching memory parent rather than every owner preparation. Shared C17
metadata retains an immutable launch parameter/result; the common CUDA C17
binding preserves 128 block threads, zero shared bytes and original
`max(1,occupancy)*SM` capacity. Existing `min(need,capacity)` launch, numerical
bodies, public layouts, device checking, reactive ownership and workers stay.
NULL/direct preparation keeps fresh queries. No query moves into enqueue/replay.

The combined envelope is 81 of 128 keys. Private entries add a U64 parameter;
the existing core/memory plans admit the resulting HOST metadata increase.
Original process-static/lazy setup still differs from native parent/eager setup.
Original GDN tree uses a per-launch variable-size setter and is left unchanged.

Only local source edits/manual reads/text metadata/Git ran; no configuration,
build/preparation/test/sanitizer/SDK/GPU/model/remote process executed. Tests remain
postponed. Query failure/alias/lifetime/budget and installed SDK/model/performance
gates remain open. Historical qualification receipts remain unchanged.
[Shared contract and remaining gates](KERNEL-SETUP.md).

## Shared C17 CUDA setup and grouped-expert control — 2026-10-08

Following `6a81cbd8`, the SDK shared-memory setter moves into one common C17
binding for QMM, router and grouped prefill. Grouped-expert prepare/admission,
device checks and dispatch move from the C++ API wrapper to C17; numerical
bodies and launch order/geometry stay. Actual collective/serial and pinned
graph constructors lend the already owned memory-parent registry. The three
grouped-prefill symbols bring the conservative envelope to 79 of 128 entries,
without increasing reserved metadata. Public layouts, reactive ownership and
HOST/GPU workers stay; legacy NULL setup remains available.

Existing eager preparation and per-prepare occupancy queries remain explicit
differences from original lazy/static setup. No configuration/build/preparation,
test/sanitizer/SDK/GPU/model/remote process ran. All tests remain postponed;
current source/linkage, installed identity, whole-model numerical and performance
acceptance remain open. Historical receipts stay unchanged.
[Shared control and deferred gates](KERNEL-SETUP.md),
[expert source scope](CUDA-EXPERTS.md#current-source-increment--2026-10-08).

## Shared rotary numerical source — 2026-10-08

Following `30153086`, preparation and QSA pooling use the same private CUDA
RoPE helper. The existing F32 position/frequency multiply, partner sine
multiply, signed cosine FMA and caller-owned BF16 conversion are preserved.
Native sinf/cosf binding, axes/text/offset selection, guards, launches, memory
and C17 reactive completion/HOST workers stay. Public ABI is unchanged.

Official pinned compiler text traces Triton math through IR/LLVM attributes;
LLVM's direct approximate trig patterns require the approximate-function flag.
The original generated math binding, range/FTZ behavior and numerical identity
therefore remain an explicit acceptance gate. Unused investigation references
are removed before checkpoint; retained references are source text only.
No configuration/build/preparation/test/sanitizer/SDK/GPU/model/remote execution
occurred. Tests remain postponed; no performance gain is claimed.
[Shared source and remaining gates](CUDA-ROPE-SOURCE.md).

## Router shared-layout and matrix-load source conversion — 2026-10-08

Following `cb011295`, official pinned compiler text supplies the direct BF16
dot layout and operand register order. Native router source replaces row-major
shared/scalar pairs with inferred vec8/perPhase1/maxPhase8 sectors and complete
A M16/K16 and B N8/K32 x4 matrix loads. The same swizzle maps async copy and
register read addresses. Per-output MMA order, warp grid, stage buffers/bytes,
barriers, waits, guards, C17 setup/reactive ownership and HOST workers stay.
Selected D2560/NE513 now retains the original compile-time parameters; generic
admitted shapes keep their fallback. The guarded/unguarded selected/generic
BM16 symbols require at most four setup entries, bringing the audited QMM/MoE
envelope to 76 of the existing 128 entries. Public ABI layouts stay.

Only local source edits/manual reads/Git metadata and bounded official public
text retrieval occurred. No configuration/build/preparation/test/sanitizer/SDK,
GPU/model/remote process ran. All tests remain postponed. Actual original
specialization layout/packing/waits, installed wheel, whole-model numerical and
performance acceptance remain open; historical receipts stay unchanged.
[Source conversion and remaining gates](CUDA-ROUTER-PIPELINE.md).

## Embedding and residual constant source conversion — 2026-10-08

Following `41ff8722`, embedding now restores original one-group/one-warp grid
and constant copy counts, with D2560 selected. Separate and fused HC writeback
specialize mode, selected D2560/S4/slots11 and power-of-two partial counts,
retaining ordered FMA/add/BF16 and PSS. No-branch exact-alias writeback omits
the redundant H store; distinct HOUT retains the required copy. RMS G2560/G10240
and stream-add D2560 now carry original constants. Gate source was reviewed
unchanged. Actual shared model callers already bind these numerical entries.

No configuration/build/preparation/test/sanitizer/SDK/GPU/model/remote action
ran. Only local source edits/manual reads/text identities/Git metadata occurred.
All tests remain postponed. Public ABI, C17 reactive ownership and HOST workers
stay; separate MTP integration is not accepted here. Generated code/complete
numerical/performance gates remain open and historical receipts stay unchanged.
[Source changes and limits](CUDA-EMBEDDING-HC-SOURCE.md).

## PLE and attention constant source conversion — 2026-10-08

Following `539423be`, selected PLE now carries original heads16/DH160 word and
separate store/sum faces, D2560/S4 gate constants and taps4/dilation3 vector
convolution. Attention preparation and QSA pooling specialize cache/rotary
constants; selection specializes ratio4/top512/IDW2052. Actual serial storage
now selects the shared current BF16 chunk operand order already used by multi.
KV8, legacy standalone order, numerical candidate ownership and HOST workers
stay. Complete-head nonfinite rejection is an explicit PLE guard difference.

Only local source edits/manual reads/text identities/Git metadata were used.
No configuration, build, preparation, sanitizer, SDK, GPU, model or remote
execution ran. All tests remain explicitly postponed. Current serial generated
layout and whole-model parity/performance remain unqualified; historical
receipts stay unchanged. [Source changes and limits](CUDA-PLE-ATTN-SOURCE.md),
[updated checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).

## Router warp and prefetch source conversion — 2026-10-08

Following `4b2b95a6`, official pinned compiler source inspection identifies
MMAv2 WM2/WN2 for BM64/128 rather than all four warps on N. Native router source
now uses that grid, the original stages4/3, inferred three/two shared-buffer
distance, separate A/B commit groups and complete register tiles before ordered
MMA. Speculative copies are drained at the end. The BM16 dynamic shared opt-in
uses the existing bounded C17 setup owner, borrowed by real serial/collective
and graph MoE builders. MoE ABI1 and containing structures grow; coherent
rebuilds are required. HTTP/State/reactive ownership and HOST workers stay.

The source-only mapping does not establish actual original generated swizzle,
ldmatrix, wait optimization, registers or instruction correspondence. Complete
pipeline and whole-engine performance acceptance remain open. Only local source
edits/manual reads/Git metadata and fixed official text-source retrieval occurred.
No configure/build/preparation/test/sanitizer/SDK/GPU/model/remote execution ran;
all tests remain explicitly postponed. Historical receipts remain untouched.
[Source mapping and remaining gates](CUDA-ROUTER-PIPELINE.md),
[updated checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).

## GDN review and selected MoE source conversion — 2026-10-08

Following `b901541a`, complete GDN serial/pre-fill/tree/multi-IO source diffs
show original numerical bodies retained with immutable guards and C wrappers.
Selected group32 expert header/decode/prefill arithmetic also remains original;
checked routing faults and bounded preparation differ explicitly from ATen.

MoE selected routing now retains original NE512/TOPK10 compile-time iterations
and parallel weight normalization after its existing final barrier. Standalone
combination restores512/128 vector4 geometry and S11 specialization. Shared
serial/collective model callers select the new top-k without an HTTP change;
their deferred HC blend remains. Router and grouped numerical bodies, public
ABI, reactive ownership and HOST workers stay. Apache/MIT provenance is updated.

Source is uncompiled/unrun. No configure/build/preparation/test/sanitizer/SDK/
GPU/model/remote action occurred; all tests remain deferred. Original router
stages4/3 versus native two-buffer generated pipeline is still an open source
correspondence item. Complete numerical and repeated performance acceptance
remain open. [Changes and limits](CUDA-MOE.md).

## Separate HC geometry source conversion — 2026-10-08

Following `f04684d0`, manual original/native review found separate normalization
and mix using 256 GPU threads rather than the original128/64. Normalization now
uses the original512-value block; mix uses256 values. Selected LOW320 activation
uses four adjacent components per lane and ordered compile-time SK32 reduction.
The shared group32 helper keeps adjacent-four accumulation and eight-lane order;
selected D2560/S4 constants and ordered stream specializations are retained.
The obsolete normalization fallback is removed under the existing D%512 contract.

Public ABI, span/guard lifetime, fused HC bodies, HOST worker count, HTTP and
reactive submission ownership stay. Current Apache/MIT derivation is recorded;
historical evidence is not extended. No configuration, build, preparation,
test, sanitizer, SDK, GPU, model or remote action ran. Generated instruction,
whole-model numerical and performance acceptance remain deferred by the owner.
[Source changes and remaining gates](CUDA-HC.md).

## Original QMM decode and complete helper source — 2026-10-08

Following `74de8835`, original/native whole-file comparison shows the selected
group32 decode arithmetic already matches v0.6.1 apart from LIE guards and raw
launch ownership. The common header still reflected its older numerical basis.
It now retains the complete original helper body, including LaneTile, ldmatrix2,
pair architecture branches and dependency helpers. Decode uses that same
LaneTile and restores the original pre-SM90 cluster guard. Selected SM121
arithmetic, dispatch, slice policy, queue/reactive ownership and public ABI stay.

The numerical derivation retains v0.6.1 Apache/MIT notices and a current source
receipt. Restored architecture branches do not qualify other platforms; generic
unknown-shape/reduced fallback and standalone Triton sum equivalence remain
separate. Source review does not prove generated code or performance. No
configuration/build/preparation/test/sanitizer/SDK/GPU/model/remote action ran;
the owner's postponement remains in force. [Reviewed scope](CUDA-QMM-DECODE-V061.md).

## Shared QMM kernel setup source — 2026-10-08

Following `683e314c`, group32 prefill/decode setup now uses a shared creator-owned
C17 registry instead of repeating the SDK setter at every launch. The CUDA memory
parent owns/charges a finite 128-entry registry; serial primary/twin, MTP,
collective and shared-memory graph projection/HC source bindings borrow it under
their existing parent pins. Matching calls skip the SDK setup callback. Numerical
bodies, tile0, queue/capture/replay policy and reactive completion stay unchanged.

Native context/module lifetime belongs to the pinned parent, rather than an
upstream process-wide static boolean. Unique CUcontext identity is not probed.
Changed values/reentry refuse; failed setup retains its attempt and poisons the
registry. Partial owners remain closable. QMM/HC ABI1 arguments and containing
contracts grow, so all consumers need a coherent rebuild; HTTP and persisted
State formats stay. Snapshots include finite setup ownership/counters, not
measured acceleration. No configure/build/preparation/test/sanitizer/SDK/GPU/model
or remote action was performed. Tests remain postponed until functional conversion
is complete. Whole source/installed numerical and matched performance acceptance
remain open. [Contract and remaining gates](KERNEL-SETUP.md).

## Original group32 prefill variants source completion — 2026-10-08

Following `d4d50d28`, original/native launch review found the numerical QMM port
still admitted only five prefill variants from its earlier source basis. The
shared operator now admits/dispatches all twelve original v0.6.1 variants with
the original wide-final-block bounds for weight/scales/biases copies. Default
model tile0, numerical chain, queue/resource ownership and ABI layouts stay.
Original MIT/Apache notices and current derivation identity are recorded.

Existing contract/GPU control sources are adapted to the expanded range but
uncompiled/unrun. No configure/build/preparation/test/sanitizer/SDK/GPU/model/
remote command was executed; tests remain postponed. This completes selected
group32 explicit variants, not installed numerical or performance acceptance.
At this checkpoint the wrapper's repeated shared-memory attribute setup remained
a known difference; the subsequent source increment above supplies the bounded
shared setup registry. [Exact source scope](CUDA-QMM-PREFILL-V061.md).

## Original serial source audit and graph envelope correction — 2026-10-08

Following `af7f12ef`, source review found the engine's graph metadata plan used
`depth+1`, whereas original Engine construction and actual native graph attachment
use `max(8,depth+1)`. Planning now selects the admitted resource maximum. Explicit
startup warm remains `depth+1`; no kernel, capture policy or thread is changed.
This corrects known HOST table accounting, not numerical or performance evidence.

The audit records original/native storage, startup, prefill, prefix reuse,
primary/lazy-twin requests and AR/MTP output/timing correspondence. Whole numerical
operation/launch review remains open. Original installed artifact preparation,
C text frontend/HTTP model integration and other separately owned model branches
are not completed by these source checkpoints. The physical-ID client remains
the selected comparison path. No configuration, build, preparation, test,
sanitizer, SDK/GPU/model access or remote operation was performed; the owner's
test deferral remains in force. [Exact source audit](ORIGINAL-SERIAL-SOURCE-AUDIT.md).

## Original artifact input source integration — 2026-10-08

Following `f4075f83`, shared C17 `lie_original_artifacts` now consumes original
markers, serialized HF/XGrammar TokenizerInfo and unchanged generated LSE cubins.
Serial/collective client source selects them before weight loading and retains
the owner through consumer close, including failed retirement. Model metadata,
versions, vocabulary/stops, image digests and launch descriptors are checked in
source. Partial startup is closable. The marker tool's nonexistent family-local
ChatTemplate import is corrected to the actual shared CUDA module. The bounded
JSON parser becomes reusable; original numerical/scheduling algorithms stay.

No preparation tool, configure/build/test/sanitizer/SDK/GPU/model/remote command
was executed. Matching installed artifacts are not claimed. Dependency/artifact,
digest/parser/lifetime, SDK/model and repeated matched performance acceptance
remain deferred. Physical prompts still use original rendering/tokenization
preparation; this increment does not implement a C text frontend.
[Data/lifetime/resource contract](ORIGINAL-ARTIFACTS.md).

## Original graph context and private pools source — 2026-10-08

Following `57c2bb25`, shared C17 graph context/private-domain ownership now
selects the complete outer/runtime capture sequence. Official PyTorch graph
references were independently fetched at the existing numerical pin with
license/byte/hash provenance; they are references, not compiled dependencies.
The actual serial main/MTP cache shares one private identity and lazy capture
queue. Original outer/context pre-barriers, cache empty, thread-local capture,
original instantiate flags, keep_graph=False raw destruction and post-barrier
precede replay on the ordinary compute queue. Graph warm selects its final
device barrier. Capturable bindings, including dedicated serial GDN, restore
on failure; warm layer progression and its existing reactive frontier remain.

Native cached allocation now isolates default/private queue/size domains under
one finite parent budget. Graph references retain private high-water segments;
capture defers event polling/free insertion and later retires prior stream uses.
Creator retirement follows recorded origin, including transferred upload cuts.
Failed capture/instantiation/destruction retains exact handles, references and
parent pins. Source metadata plans and actual ownership snapshots include the
new context/entries/queue registry; HTTP/persisted State formats are unchanged.

No configure, compile, CTest, sanitizer, remote/GPU/model run or model hash was
performed. Build/test deferral remains in force; source wiring is unqualified.
Installed tokenizer/template, Triton LSE and XGrammar integration remain before
grouped lifetime/SDK/numerical and matched long-context performance acceptance.
[Runtime contract](CUDA-GRAPH-CONTEXT.md),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).

## Original resident array ownership source — 2026-10-08

Following `b581f9c7`, native weight loading no longer allocates group GPU arenas.
It retains independent embedding/packed planes, norms and branch/MoE/PLE/MTP/
draft arrays in one admitted C17 registry, acquired at their original operations.
Raw GDN norm and PLE conv transfer actual direct/named ReadAhead allocations
without an additional D2D copy. Source packets exclude transferred cuts from
cleanup while the complete store keeps their shared memory/queue parent pinned.

Global RoPE transfers to the store after its completed original upload and is
shared by every decoder/MTP attention. Actual serial GDN/replay, graph,
attention/index and collective PLE consumers select these independent arrays.
Router preparation selects original GPU cat; norm validators permit distinct
cast/add acquisition and source-retirement phases. Failed startup/close retains
concrete arrays and handles; registry snapshots distinguish live arrays/bytes,
failed slots and frequency aliases. Existing HTTP/persisted State formats and
inference thread/queue policy are unchanged.

This is source conversion and integration only, uncompiled and untested. No
configuration, build, CTest, sanitizer, SDK/GPU/remote run or model access was
performed. Tests remain deferred by the owner's explicit repeated direction.
Installed capture/private pools and tokenizer/Triton LSE/XGrammar integration
remain functional work before grouped resource/numerical/performance checks.
[Ownership/ABI/accounting](CUDA-RESIDENT-ARRAYS.md),
[source conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).

## Original GB10 idle workspace source selection — 2026-10-08

Following capacity checkpoint `51b58d87`, shared C17 model metadata now supplies
the original prefill row parser and `prompt_plan.choose` branch. Native serial
rows default to 2048; the exact SM12.1/world1/text/BF16/affine4-group32 model
shape can use 4096 when the original startup/serving maximum fits spare budget.
Explicit `--chunk` takes precedence; original `TENSORFOLD_PREFILL_ROWS` fixes
256..16384 rows when supplied. Legacy fixture behavior remains historical.

The actual SDK client source observes capability only for automatic selection.
An accepted expansion replans serial prompt/control/warm/graph and PLE forecast
envelopes before resource construction, then restores original baseline
capacity/page-retention/restart decisions and publishes the enlarged receipt.
The logical context is preserved; State/twin and actual prefill/read-ahead use
the selected prompt buffers. No new worker, queue or reactor policy is added.
Initial metadata plans mark the decision pending and never query a device;
observed receipts report selected rows, workspace and expansion state.

This is source conversion and integration, uncompiled and untested. No configure,
build, CTest, sanitizer, remote/GPU run or model payload access occurred. The
owner's repeated test deferral remains in effect. Remaining functional work is
GPU parameter/shared-frequency ownership and installed capture/private pools
and tokenizer/Triton LSE/XGrammar integration, followed by grouped correctness
and matched performance acceptance. [Capacity/idle source contract](CUDA-CAPACITY.md),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).

## Original capacity formulas and native admission source — 2026-10-08

Following `c8253a19`, shared C17 capacity policy now implements original
binary-search fit, startup refusal, mapped-page/default-context selection,
explicit native/nonfit refusal, rank setting agreement and fitting/largest
minimums. Qwen metadata supplies indexed world1 header transforms, exact
64-row/F32/duplicate-head estimates and original numeric group keys, plus
serial keep5/64-row and indexed multi keep8/first256 geometry coefficients.
Resident plus max(loading,cache/workspace) is distinct from reclaimable mapped
table payload. No payload/hash/map/GPU operation occurs during these plans.

The SDK native serial client source selects this original model estimate for
context admission and post-State/pre-graph table lock room. All-run owner
bounds remain finite diagnostics rather than model-capacity refusal. Before
loading, execution source applies declared/observed budget minimum, original
unified page room and discrete host staging reserve, then supplies that effective
budget to the shared pool. The exact receipt reaches the shared serial engine
without subtracting transient table-reader bytes. No extra inference worker,
compute queue or reactive-speedup claim is introduced.

Native serial `--context` now denotes the logical prompt/reply window; the
actual State and estimator both add depth+1 reserve slots, including depth0.
Legacy fixture flows keep their historical convention. JSONL reports original
weight/loading/cache/startup/serving/total/mapped estimates, restart/resident
windows and whether memory was observed; conservative owner bounds are separate.
Generic policy and Qwen geometry are reusable by HTTP and other clients.

These changes are source only and remain uncompiled/untested. No configure,
build, CTest, sanitizer, GPU/remote run or model access occurred. Tests remain
deferred by the owner's repeated instruction. GPU array/frequency ownership,
automatic idle prompt workspace, SDK capture/private pools and installed
artifacts remain before the grouped acceptance/performance campaign.
[Capacity source contract](CUDA-CAPACITY.md),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).

## Original separate table mappings and lock rollback source — 2026-10-08

Following `93e40168`, the native deferred PLE path selects three distinct
read-only shared mappings per shard, words then scales then biases, followed
by that shard's first-use whole-file gather mapping. Components use the POSIX
allocation-granularity floor and the exact leading-prefix-plus-payload length.
Whole-file gather, repeated-row order and the default sixteen lazy gather
workers are unchanged. Startup page reads/locks now borrow the component views.
Buffered reads translate each view pointer back to its absolute pinned-file
offset; no model payload is read during plans or map construction.

Shared C17 mapping plans/owners, retained partial construction, checked unmap
and physical lock helpers remain independent of model and HTTP. Rollback and
unlock now follow the original forward array order. Successful unlock advances
the retained interval; failure preserves its exact remaining suffix and all
mapping/file parents for retry. The public zero-initialized lock set appends
`first`; all consumers must rebuild together. Mapping snapshots count actual
retained mmap lengths, including component page prefixes and partial failures,
not physical RAM or page-cache residency. Deferred pipeline and SDK serial
client admission include every new mapping owner.

This source block is uncompiled and untested. No configuration, build, HOST,
sanitizer, CUDA/model test or remote operation was started; tests remain deferred
by the owner's repeated instruction. Exact original capacity formulas, GPU
parameter/shared-frequency ownership, SDK capture/private pools and installed
artifacts remain functional work before the grouped acceptance campaign.
[Current native contract](CUDA-NATIVE-WEIGHT-LOADING.md),
[source conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).

## Complete native cold loader/client wiring — 2026-10-08

Following `82badd35`, one C17 coordinator now connects GPU norm calibration,
raw original Reader embedding, independent current/next ReadAhead calls,
two-layer event ownership, every typed GPU preparation, attached PLE constant
checks/map/startup, final mixer/head/draft, global RoPE and configured MTP.
The SDK serial benchmark source selects this path and queued shared memory.
Legacy preparation cannot be selected on a native store; group readiness is
published only after complete checked cold-resource retirement and acceptance
of the actual GPU calibration/PLE checks. No CPU weight packing is introduced.

Shared shard advice uses owned pinned FDs, original whole-file DONTNEED and
best-effort OS refusals, with ordinary identity checks. Queue names mark shards
before their independent calls; successful named/direct gets mark them too.
Unused current keys, nonblocking source retirement and every-eighth/final native
empty-cache points are connected. Successful recorded-layer event destruction
adds no whole-compute fence; uncertain failures retain strict checked closure.
Failed internal takes retire before ReadAhead joins and source unpins, breaking
the cleanup cycle. The shared notice outlives every cold worker on failed close.

Deferred PLE construction admits metadata/queues without mapping table payloads.
Each startup point requires its GPU constants already checked, then maps and
starts the original page readers before PLE conv/projection preparation.
Mapping snapshots count actual retained mappings, including partial failures.
No new inference thread is created: eight lazy cold-read workers are separate
from the existing inference owner and are not reactive speedup evidence.

Metadata admission includes every original layer-domain run, complete direct
fallback and preparation bounds. Client accounting takes the maximum of cold
and serving scopes with common storage charged once. The cold bound deliberately
sums all read-run lifetimes; exact original capacity formulas and separate-array
mapping/partial locks remain functional work, along with installed artifacts
and SDK capture semantics. No configure, build, test, sanitizer, GPU/remote run
or model access occurred. Tests remain deferred as explicitly directed.
[Native loading contract](CUDA-NATIVE-WEIGHT-LOADING.md).

## Original GDN channels, calibration, RoPE and loading window source — 2026-10-08

Following `acb47984`, GDN preparation creates distinct GPU q/v arange, scalar
v/k sums and original cat, then selects qkv words/scales/biases and conv through
the retained original GPU row kernels, even at TP1. Original component order
and output packing last remain. Raw qkv/conv loans retire after their selectors;
q/v/channel locals remain through the component's final ordered retirement.

Norm calibration uses the original BF16-to-F32 operation, separate original
F32 MeanOps reduction, per-layer scalar HOST retirement and original double
fraction/median thresholds. The official ReduceMomentKernel.cu is independently
retained at the existing PyTorch pin with URL/bytes/hash/license. Global RoPE
has distinct CPU F64 stages, F32 conversion and blocking GPU upload with retained
embedded source bytes. Its scope-owned GPU loan survives component retirement.
Installed CPU pow dispatch and mapping equivalence remain acceptance work.

Shared C17 `cuda_weight_window` owns at most two layer events, waits the oldest
before a third, records after complete layer submission and retains failed
handles through checked close. Qwen current/next names now use separate original
queue calls/run domains. The logprob arange materializer selects the actual
NVIDIA branch; the prior branch selected ROCm128 despite the C17 CUDA64 plan.
Corrected source generation records actual exit0 and is not compilation/testing.

Complete native loader/client selection, unused-key/shard/cache retirement,
capacity/mapping/capture, installed artifacts and complete original-model and
matched performance acceptance remain. No configure, build, CTest, sanitizer,
GPU/remote run or model access is invoked; the owner's test deferral remains.
[Detailed source scope](CUDA-WEIGHT-READ-AHEAD.md).

## Typed GPU components and draft row selection source — 2026-10-08

Following `91b7a697`, all six typed components and complete decoder/MTP
composition have GPU preparation bodies. Attention output packing follows its
four norms; global RoPE binding is a separate outer phase. MoE builds router
first, concatenates full routed/shared gate/up/down once per projection, packs
the original arrays and stacks gate/up along dimension3. Shared-router F32
multiply, F32 add and BF16 cast are distinct stages without FMA. Norm cast
and scalar add use separate buffers/stages and original ordered retirement.

PLE checks three named I64 GPU tensors after their original GPU-to-HOST
retirement, then conv precedes key/value/norms. Constant-view checks avoid a
second payload read. Failed copies retain embedded HOST buffers until concrete
stream retirement. Snapshot counters expose this retained ownership.

Draft preparation rereads the full lm_head triple before GPU row selection and
packing. The BF16/U32 selector reuses retained PyTorch9186a08b2c SmallIndex and
generic/vectorized gather bodies, original <=16/32-bit selection and gather
fallback, metadata/eligibility and launch geometry. Split64 byte iterators
refuse. No vendor/model/remote artifact is changed. Complete native loader,
GDN channel-selection intermediates, calibration/global RoPE, capacity/mapping
and actual selection remain. All builds/tests remain explicitly deferred;
source is uncompiled/unselected and does not prove numerical/performance
parity. [Detailed scope](CUDA-WEIGHT-READ-AHEAD.md).

## Shared weight allocator and typed GPU consumers — 2026-10-08

Source following `12694687` adds native cached upload/compute stream keys,
512-byte request rounding, original segment sizing/splitting/coalescing and
best-fit ties by segment registration then address. Shared C17 metadata uses
a pool mutex, creator-held preparation-worker borrows and per-consumer event
FIFOs. record_stream retirement preserves actual readers; completed CUDA
events return to a bounded reusable pool and final close destroys them.

ReadAhead can now retire consumed cuts immediately after all compute consumers
are submitted, with actual event retention in the shared allocator. Whole
checkpoint/selected-plane projections are available for all six typed Qwen
bindings. The reusable CUDA source takes a named ReadAhead result or performs
the original direct Reader fallback; GPU tensors feed preparation directly.

GPU HC preparation fetches down/injection/up first, then tiled down/up, norm,
fragment down/up. Both stack calls preserve separate words/scales/biases cat
allocations. GDN prepares the input, conv, output triple, A_log/dt_bias/norm,
then packs output last. MTP prepares both norms before either FC. These are
source implementations with checked partial ownership, not selected loading
or numerical/performance evidence. Attention/MoE/PLE consumers, original RoPE,
draft reread/selection, loading event ring and complete native loader remain.

No configuration, build, CTest, sanitizer, model hash/conversion, remote build
or GPU run is invoked. The owner reiterated the existing instruction to defer
tests until functional blocks are completed. Whole-engine acceptance remains
open. [Detailed scope](CUDA-WEIGHT-READ-AHEAD.md).

## Original weight ReadAhead and GPU preparation source — 2026-10-08

`lie_weight_runs` preserves first-shard occurrence, stable physical offsets,
128 MiB runs/1 MiB gaps and standalone oversized tensors. Shared C17
`lie_weight_ahead` adds eight lazy independent read workers and individual
run futures, named take/poll/drop, complete host/packet admission, explicit
consumer loans and retained failed cleanup. Started reads survive drops and
other runs' failures. The existing FIFO I/O queue's helper workers are not
misrepresented as independent ReadAhead jobs.

The checkpoint index now retains original insertion ordinals while existing
name-sorted indices stay stable. Qwen metadata queues current/next decoder and
loaded MTP groups in that order, excluding `.ngram_embedding.` tables.
The CUDA backend source submits one H2D upload per run, individual GPU D2D
clones, one upload event and compute-stream waits without CPU readback. It
requires a genuinely shared native cached allocator; the creator-only
inference allocator cannot be called from its preparatory workers.

GPU preparation source adds raw plane concatenation, fragment/tiled bit
packing and the complete original expert packing kernel with group32/group64
launch geometry, followed by the original dimension3 expert stack. Fragment
packing retains 4096-row chunks; no numerical model forward runs on the CPU.
Native fragment/tiled kernels express the original bit mapping directly;
their CUDA launch/intermediate equivalence still needs SDK/model acceptance.

This is uncompiled, untested source and is not selected by the resident loader.
The owner explicitly reiterated that tests must wait until functional blocks
are completed; no configuration, build, CTest, sanitizer, remote or GPU run
is invoked for this block. That checkpoint left shared allocator/event
retention as functional work; the newer source block above implements it.
Actual loader/packing selection, two-layer retirement and fine component/RoPE
order remain. Original-weight numerical and repeated matched performance
acceptance remains open. [Detailed source contract](CUDA-WEIGHT-READ-AHEAD.md).

## Original Reader byte flow selects actual embedding — 2026-10-08

Shared C17 `lie_direct_reader` preserves host/device O_DIRECT alignment,
64 MiB pieces, exactly two lazy pinned slots, alternating previous-event waits,
new CUDA copy events and EINVAL-only sticky pageable fallback. Borrowed host
reads/loans and uncertain device work survive failed checked retirement.
Independent descriptor opens preserve already-owned checkpoint inode identity.

Actual `load_text_tables`/serial client now select `load_text_direct` for the
embedding's words/scales/biases. This eliminates the old full CPU embedding
staging and per-plane/global immediate drain. Its slots persist through cold
loading; shared metadata planning admits/reports slots and complete fallback.
Six focused strict Clang HOST tests pass, with actual synthetic O_DIRECT and
the real weight body/deferred CUDA copies, exact published-byte comparison,
slot/event sequence and copy/record/read/release/close fault retention.
The same six controls pass once in Debug ASan/UBSan with leak detection and
halt-on-error unchanged. The two existing build caches are reused after the
owner-authorized generated-file cleanup; no additional build tree is created.
No remote, installed CUDA SDK, original model or performance test follows.

Complete weight ReadAhead/current-next layer grouping, side-stream GPU cuts,
two-layer events, GPU packing, fine component/RoPE order, original capacity
estimate and equivalent physical partial-lock mapping remain. Whole-current-
model State/logit/token/grammar/probability/fault parity and repeated matched
long-context performance remain required. The owner-requested checklist is in
[ALGORITHM-PARITY.md](ALGORITHM-PARITY.md#conversion-checklist-2026-10-08).
Actual sources/commands/exits: `evidence/direct-reader-dev-r1`.

## Shared original whole-table startup selected — 2026-10-07

`lie_table_pages_io` owns temporary complete-table reads through the existing
future queue and shared wake. Generic page planning is reusable C17, without
model/HTTP/CUDA policy. It admits every 16 MiB reader buffer, descriptor, pool
metadata and 512 KiB reader stack before allocation or payload access. Queue
pressure refuses before submission. Named-ticket consumption preserves other
consumers and retains a borrowed result through a failed release/retry.

The PLE pipeline owns the mapped ranges and page operations. Each starts at its
actual PLE point through `lie_cuda_qwen_weights_load_text_tables`; started reads
survive loading failure. All reads, temporary buffers and pool workers retire
before successful State construction. `create_tables` then creates full State
and enters the distinct PAGES phase before graph warm. That phase applies the
original `budget-estimate >= all table bytes` lock predicate. Existing inference
queues, callbacks and threads remain; only temporary cold I/O readers are added.

Six strict Clang HOST controls and six Debug ASan/UBSan controls pass with leak/
halt settings unchanged. Actual mapped-file and original-order weight-loader
bodies are exercised over synthetic fixtures, including gated pending reads,
loading failure, page-read error, budget rejection, best-effort lock refusal,
failed rollback/close retry and borrowed-parent refusal. The final release-retry
control adds validation after the initial ordinary campaign; only the four
affected ordinary controls are repeated. Both existing build trees are reused.

This completes selection of the page-read/State/lock lifecycle, not the entire
original cold algorithm. Original O_DIRECT/two-piece pinned staging, weight
read-ahead, two-layer GPU overlap, fine-grained component/RoPE ordering and the
exact original capacity estimator remain. Whole-file map overlap during failed
partial unlock remains a physical pinning limitation. Installed SDK/original
model State/logit/token/grammar/failure and matched performance acceptance remain
required. No GPU/remote run or performance claim follows from these HOST checks.
`evidence/table-startup-dev-r1` preserves actual source, commands, exits and
checks; [loading contract and limits](CUDA-SERIAL-LOADING.md).

Earlier entries retain the scope of their historical checkpoints.

## Shared MTP load selection and outer text-loading order — 2026-10-07

`lie_qwen_model_weights_bind_load` owns explicit MTP selection without rewriting
the checkpoint config. Depth0 omits MTP/draft bindings and unused selection;
positive-depth AR still binds primary MTP. Runtime State/resource consumers use
the effective loaded config; the original checkpoint config remains available.

`lie_cuda_qwen_weights_load_text` now owns complete outer loading order in C17:
embedding, each decoder with its attached PLE, final mixer, head and optional
MTP. The serial bench selects this function. Global arena offsets and packed
bytes stay compatible; embedding remains unpublished until mixer/head complete.
Complete resident/staging admission precedes reads, and creator callbacks cannot
reenter loading, pin or close the owner. Failure retains unpublished arenas and
staging through checked retirement.

Seven affected controls pass in ordinary Clang and Debug ASan/UBSan with unchanged
leak/halt settings. Real synthetic-file pread traces verify outer order; deferred
HOST copies verify 98 base and 159 MTP resident spans against the existing group
loader. Thirty-nine stage cancellation/transfer/drain controls and failed-close
retry retain all concrete owners. The initial grouped CTest exit8 is preserved:
one older bench fixture assumed depth6 but left it zero. Setting the intended
depth explicitly fixes that fixture; only its affected ordinary test is repeated.
The sanitizer campaign passes all seven. No new build trees or remote GPU runs.

This does not complete cold loading: mapped PLE prefetch/retirement and locking
after State, original O_DIRECT/staging/read-ahead/two-layer GPU overlap and finer
component read/pack ordering still need integration. Full SDK/model State/logit/
token/grammar/failure parity and matched repeated performance remain required.
[Source and acceptance scope](CUDA-SERIAL-LOADING.md);
`evidence/text-loading-dev-r1` retains actual commands, failures and exits.

## Original table-page operations in the shared C core — 2026-10-07

The actual serial client and 18 grouped HOST/ASan/UBSan controls are checkpointed
at 6502e84f; the affected 24 constructor-failure controls also pass with unchanged
leak/halt settings. The next table-page block adds generic bounded buffered
prefetch, component-lock rollback/retry and checked mapping/PLE parent refusal,
with original 16 MiB spans and eight-reader policy. Four focused HOST and four
ASan/UBSan tests pass. Actual byte I/O uses synthetic files; page-lock syscalls
are deterministic fixture endpoints. No new build tree is created.

The full cold loader remains incomplete: bench weights still load before the
sparse PLE pipeline. This block does not establish overlapping load selection,
MTP load selection in the core, physical RAM locking/fit, SDK, original model
State/token/logit parity or PP/TG performance. See
[CUDA-SERIAL-LOADING.md](CUDA-SERIAL-LOADING.md) and local
`evidence/table-pages-dev-r1` for actual source/build/failure/test scope.

## Original serial client and grouped HOST controls — 2026-10-07

Actual `--gdn-flow serial` client now selects the shared whole C17 engine,
AR/MTP, original graphs/prefix policy and physical marker/grammar/probability
inputs. Known metadata admission includes the lazy fallback and actual report
storage. Genuine PLE dependency is distinct from runnable speculative read-ahead.
Reports retain raw original PP/TG windows, physical State position and returned/
committed/internal tokens, including MTP hidden suffixes/grouped callbacks.

All actual serial controller bodies and the client compile with strict Clang
C17. 18 focused ordinary HOST CTests and 18 ASan/UBSan CTests pass. Controls cover
actual cold startup/twin/request ownership and fabricated wire/metrics only;
hot-model lifetimes, SDK/numerics/performance remain unqualified. Initial GCC
indentation failure, Clang fixture/link failures, failed CTest and UBSan null-view
diagnosis remain with actual exits. The fixture now inspects owned State before
compute-view borrowing. GCC acceptance remains separate. No remote/GPU/model
activity or whole-engine performance result occurred.
[Current client and remaining full acceptance](CUDA-SERIAL-BENCH.md).

## Original serial startup and full request source — 2026-10-07

Actual shared C17 now connects the original complete State constructor, optional
graphs/synthetic warm/reset, primary cached prefill/first token/AR-MTP selection,
and lazy independent no-draft twin. Longest strict prefix lookup precedes the
prefill timer; branch invalidation precedes markers. First callback/EOS/count1
returns before decode. Waiting reply holds and actual profile/decoder/cache/twin
cleanup are explicit. Fully submitted final main-buffer absorb can transfer to
the model without another explicit sync; a sticky guard/readback at the next
actual consumer preserves faults across fresh reset and twin requests.

All new serial source is uncompiled/unrun. No test/SAN/SDK/GPU/model payload or
performance activity occurred. Source-only sealing/local commit preserves the
checkpoint. Actual bench/client selection and original artifacts precede ONE
grouped coherent focused controller CTest/ASan/UBSan and actual SDK/weight full
State/logit/token/grammar/failure parity plus repeated matched performance.
[Current contracts and gates](CUDA-SERIAL-REQUEST.md). Historical scopes follow.

## Original serial/MTP outer decode — source WIP, 2026-10-07

Shared C17 now connects actual initial draft even for EOS/count1, main verification,
serial append-before-advance versus MTP counters/advance/full output, bounded
callback stop and returned/committed prefixes. Original global start/end sync and
monotonic clock order are explicit; final unused MTP absorb follows the end clock.
Same-queue HOST scratch eligibility can retire while actual source allocations
remain pending. Decode/main/draft holds, source loans and callback reentry refusal
are explicit. All new serial source is uncompiled/unrun. Startup/request/fallback
source is now connected above; actual client selection remains before ONE
grouped campaign; no new GPU/performance result. [Scope](CUDA-SERIAL-DECODE.md).

## Owner-authorized local storage cleanup — 2026-10-07

Removed 251 obsolete generated build trees, retaining four reference/control
trees (178 MiB total). Configuration/build instructions and test/failure logs
were archived and read back against their per-file manifest before removal.
Removed 2,480 duplicate binary fixtures only after fully verifying eight retained
original archives and comparing corresponding extracted bytes. Original reports,
failed/negative results, manifests and archives remain; packet reconstructions
are recoverable from the retained original packets. Net reclaimed space was
22.2 GiB. Dirty source hashes were identical before and after cleanup. Actual
cleanup exit0; initial overbroad open-log reference refusal/exit125 is preserved.
Local receipts: `evidence/local-cleanup-r1/summary.json`, `result.json` and README.
No compilation, test campaign, model inference or remote action was performed.

## Original serial absorb/chained draft — source WIP, 2026-10-07

Shared C17 now selects actual kept IDs/prefill-or-main residuals, drafted rewind,
MTP absorb, mapped/ALL confidence0 and original confidence packet/full top_k0,
lazy once-per-engine map readback and first/later low-confidence distinction.
Further head residual/position/drafted ordering is original. Count0 runs the
original unused head without added hot readback/fence, retaining sources through
actual completion/cold drain. Main/profile/source holds and family reservations
are explicit. No new worker/queue/event; all new serial source is uncompiled/unrun.
Outer decode source is now connected as described above; fallback/startup/client
remain before ONE grouped campaign.
[Scope](CUDA-SERIAL-DRAFT.md). Earlier checkpoints follow.

## Original serial first/main consumers — source WIP, 2026-10-07

Shared C17 source now selects actual prefill/cache and main forward, original
sample_rows single ordering/positions, mask/direct raw capture, keep/EOS, commit
and full grammar advance. First advance precedes final same-object remember.
Actual consumer/family reservations, completion retirement and retained failure/
close are explicit. No new queue/event/worker. All new serial source is uncompiled/
unrun. Full draft/decode/last-absorb/timing, fallback, synthetic warm and client
selection remain before ONE grouped campaign. No new GPU/performance result.
[Scope and gates](CUDA-SERIAL-SAMPLE.md). Earlier checkpoint scopes follow.

## Original serial request prefix cache — source WIP, 2026-10-07

Shared C17 source now selects longest strict physical-token prefix, removes
overwritten branches before prefill, preserves original four-key/duplicate
replacement and marker/MIN_GAP decisions, and drives new reactive prefill/kept
callbacks. Final remember preserves the same object/order after first-token
consumers. Cache/resume/final pins, deferred evicted resume and exact family
reservations remain owned; no KV clone/new inference worker/queue/event.

Prepared original tokenizer/template marker extraction is build-only/unrun.
Prepared18 metadata shapes/key/marker cases and all new serial additions remain
uncompiled/unrun; no SDK/GPU/model payload/performance activity. Actual request
sampler/grammar/logprob/draft/decode, serial fallback, synthetic warm and client
selection remain before the grouped campaign. [Source/gates](CUDA-SERIAL-CACHE.md).

## Original complete serial prompt loop — source WIP, 2026-10-07

Shared C17 prefill now drives fresh reset or same-State restore/resume-tail MTP,
sorted unique stops/original chunk shortening, read-ahead, final-only head,
logits/last-residual/point clone order, shifted MTP before full main commit and
Cut/boundary snapshot finalization. Kept callbacks transfer handles into a future
request cache; resume/final pins protect references. Actual original +18+1 warm
tail decisions are preserved. No new worker/queue/event or per-piece HOST wait.

Final queued clones stop before actual grammar/first-sample/capture/advance.
One final guard readback uses the original sampler's later completion. Finite
reservations and partial-close/fault lifetimes remain in the shared owner.
Prepared36 metadata shapes/seven piece traces are uncompiled/unrun; no SDK/GPU/
model payload/performance activity. Request cache/consumers, synthetic full warm
and real client/default selection remain before the grouped campaign.
[Contracts, provenance, remaining gates and receipt](CUDA-SERIAL-PREFILL.md).

## Original serial Cut/snapshot/restore/prefix copy — source WIP, 2026-10-07

C17 now owns one kept point per prompt piece, original lazy rec/conv snapshots,
point residual and PLE prefix clones before MTP, boundary State copies after
full commit, bank0 restore and accepted main/MTP KV/scales/index prefix copy.
Complete pooled blocks use FLOOR. Queued views/ordered eligibility, finite whole
family reservations, sticky copy faults and partial-close retention stay in the
shared engine. No new inference worker/queue/event or intermediate HOST wait.

Prepared metadata controls cover 45 valid shapes, not arithmetic/lifetime evidence.
All new/inherited serial source is uncompiled/unrun. Full prefill/stops/kept-cache/
resume/request/sampling/grammar, synthetic warm/reset and client selection remain
before one grouped campaign. No build/test/SDK/GPU/model payload/performance run.
[ABI, State, provenance and source receipt](CUDA-SERIAL-KEPT.md).

## Original serial MTP and graph warm — source WIP, 2026-10-07

C17 now owns original MTP stage/compute/graph dispatch, drafted-row rewind,
prefill/absorb/draft cache-length order and separate immutable IDs. Final prefill
can retire its original views after queued clones before MTP/commit, with copies
held through the later original sampler; no new intermediate HOST wait.

Graphs.warm runs all main windows at both cur parities, restores cur, then all
MTP windows without position changes. The existing final completion retires
scratch; no new queue/event/thread. State remains dirty. Complete serial prefill/
kept-state/request, synthetic prompt warm/reset and client selection precede
grouped checks. All additions remain uncompiled/unrun; no SDK/GPU/model/performance
activity. [Current contracts and source receipt](CUDA-SERIAL-MTP-WARM.md).

## Original serial graph cache/capture/replay — source WIP, 2026-10-07

Shared C17 source now supplies exact original main/MTP keys and context buckets,
finite family HOST admission, same-queue eager warm/capture/replay, and graph/exec
retention/destruction before releasing buffers or model pins. Main serial decode
selects an attached cache after original staging; private MTP compute supports
the same cache. Bucket launches read advancing DEVICE positions. Cached replay
adds no HOST frontier, event, queue or inference worker. Actual SDK differences
from Torch's global barriers/pool/capture-stream context remain unqualified.

Original all-window/both-parity/MTP startup warm, complete serial MTP/prefill/
kept-state/request/sampling/grammar adoption and real client/default selection
remain before the grouped build/focused controller and graph lifetime/CTest/
ASan/UBSan campaign, installed SDK and original-weight parity/performance. All
new/inherited serial additions are uncompiled/unrun. Prepared graph metadata
controls cover 36 shapes only; no build/test/SDK/GPU/model/performance run here.
[Contracts, boundaries and source receipt](CUDA-SERIAL-GRAPHS.md).

## Dedicated serial reactive owner and original staging — source WIP, 2026-10-07

Public shared C17 source now owns original serial resources and finite controls,
temporary peak, immutable IDs, pinned diagnostics and independent twin State.
Whole family reservations include controller costs before child State requests
and retain partial construction/cleanup failures. Actual weights/allocator/
pipeline are pinned; completion and model queue remain borrowed. Prompt future
read-ahead uses exact history after the current piece and precedes stage/gather.
Original staged-event observation protects shared pinned buffers, IDs transfer
before current PLE gather, then exact raw words/scales/biases staging/record.

Bounded embed/layer/head advances use the original serial numerical path from
27a6787c. Queued outputs retain every source through checked later original
sampling generations; intermediate no-logits prefill can retire HOST eligibility
by same-queue ordering while actual resources stay retained. No per-layer host
wait or new completion/event/queue/inference thread. Uniform session diagnostics
preserve prior asynchronous faults across intermediate pieces. Original commit
precedes next forward; final existing completion/drain retires scratch. Reset
does not clear KV. Own-I/O cancellation and teardown retain failed consumers.

All new/inherited additions remain uncompiled/unrun/unqualified. Prepared CPU
plan controls cover 54 shapes and finite admission; existing collective HOST
fixtures explicitly refuse every unselected serial numerical endpoint. Those
are not controller runtime, arithmetic or performance qualification. Full serial
prefill/kept-state/request/sampling/grammar adoption, exact graphs/warmup/startup
and real client selection still precede the grouped build/focused lifetime/
CTest/ASan/UBSan campaign, installed original SDK/tokenizer, actual original-
weight parity and matched repeated performance. No build/test/SDK/GPU/model
payload/performance run here; Terminal Bench remains last.
[Source, ABI, lifecycle and remaining gates](CUDA-SERIAL-CONTROLLER.md).

## Original serial numerical forward and accepted-prefix commit — source WIP, 2026-10-07

Private C17 binding now connects the original shared compute helpers to the
dedicated full-capacity State and main/prompt buffers from 543e6140. Decode
uses actual serial GDN chain and main serial prep/pool/score/select/attention;
prefill retains its original front/chain/back and interior cut order. HC,
MoE and final mixer/head reuse the original common numerical path, including
logits=False. Accepted-prefix commit replays only shorter windows, flips banks,
shifts all convolution layers in one original launch, then PLE history/tail and
position. The serial shift passes contiguous State/source strides and keep by
value; it allocates no concurrent tables and submits no table-fill kernels.

This is private numerical source, without an actual dedicated reactive owner
or client selection yet. Exact staging/read-ahead, checked lifetimes/retirement,
prefill/kept-state/request adoption, graphs and startup still remain. New and
inherited additions remain uncompiled/unrun/unqualified. Prepared serial window
admission controls are not arithmetic evidence. No build/test/SAN/SDK/GPU/model
payload/performance run occurs. Finish functional source before the grouped
coherent checks, original-weight parity and matched repeated performance.
[Source, loans, algorithm order and remaining gates](CUDA-SERIAL-FORWARD.md).

## Dedicated serial Engine/State/twin and original GDN — source WIP, 2026-10-07

Shared C17 source now constructs original max(8,depth+1) buf/mbuf plus pbuf,
then an independent State at full initial cache capacity, with no MultiDecoder
Scratch. A twin shares actual main/prompt buffers and weights but owns a full
independent State and no mbuf. Finite family reservations, exclusive scratch
tickets and partial-failure/checked-close lifetimes are implemented in source.
Original serial chain/replay bind real recurrent banks and saved K/V/G/beta;
they omit the older convenience tail submission and skip full-window replay.
CUDA numerical bodies and existing compute queue/allocator remain unchanged.

All additions and prepared CPU lifetime/order controls remain uncompiled/unrun.
No build/test/sanitizer/SDK/GPU/model payload/performance run occurs here.
Complete serial forward/accepted-prefix commit, prefill/request integration,
graphs and remaining constructor settings, then one grouped coherent focused
build/CTest/ASan/UBSan campaign followed by installed original SDK/tokenizer/
artifacts, full original-weight parity and matched repeated performance.
Terminal Bench remains last; whole-engine1:1 is incomplete.
[Source, ABI, resources and remaining gates](CUDA-SERIAL-RESOURCES.md).

## Original configurable draft head and MTP depth — source WIP, 2026-10-07

Shared C17 source now selects exact default, integer prefix, sorted unique file
IDs or ALL. Mapped selections gather original affine4 byte planes; ALL borrows
the resident main head without a second head or ID map. Initial confidence0
preserves the original unmapped sample_rows route through the existing main
sampler/queue/completion. Startup/reconfiguration, catalogue/CUDA ownership,
actual metadata accounting and benchmark options are connected in source.
The benchmark accepts depth0..15; zero omits MTP catalogue loading.

Prepared ID-table/catalogue controls remain uncompiled/unrun. No build/test/
sanitizer/SDK/GPU/model payload/performance run occurs in this source increment.
Original dedicated SingleEngine/twin and remaining constructor/startup branches
precede one grouped focused build/CTest/sanitizer campaign, then installed
original SDK/tokenizer/artifacts, full original-weight parity and matched
repeated performance; Terminal Bench last. Whole-engine1:1 remains open.
[Source, ABI, resources, provenance and explicit input boundaries](CUDA-DRAFT-SELECTION.md).

## Original grammar request/refusal and JSON normalization — source WIP, 2026-10-07

Shared C17 request admission now preserves original response_format/guided_*/
structured_outputs precedence, schema/choice readers, duplicate-key order and
required/named-tool refusal. The actual benchmark consumes --grammar-fields;
core compiler preflight caches the same original compilation without a matcher,
and actual reply creation reuses it. Counted UTF8/NUL, large integer digits and
original JSON whitespace are preserved within finite explicit admission bounds.
Ten exact official CPython3.12.3 files/licenses are independently retained;
whole original dtoa and unchanged shortest-formatting definitions are bound to
finite C17 request storage without a Python interpreter. Model arithmetic and
existing queue/event/worker/reactive scheduling are unchanged.

Source materialization exits0, preserving original file/slice hashes. All new
source remains uncompiled/unrun/unqualified; prepared CPU controls are not
runtime evidence. No SDK/GPU/model payload/build/conversion or performance run.
Remaining configuration/single-engine branches precede one grouped focused
build/CTest/sanitizer campaign, installed original SDK/tokenizer qualification,
full original-weight parity and matched repeated performance; Terminal Bench last.
[Source, ABI, metrics, provenance and limits](GRAMMAR-REQUEST.md).

## Original grammar core/controller/client binding — source WIP, 2026-10-07

Actual shared C17 source now prepares/prunes decode windows before forward,
applies original per-slot CUDA masks before main/serial-prompt sampling, captures
masked target probabilities, then advances after commit. Model compiler reuse is
lazy; per-reply owners/budgets/lifetimes and reset are core-owned. No new queue,
event or inference worker. Bench structured options, request isolation and
resource/counter projections are connected in source.

Checkpoint7ebc17b5 preserved original mask operators; this next block is still
uncompiled/unrun/unqualified, as are preceding prerequisites. No recurring
CPU/GPU campaign: complete wire specs/refusal and remaining configuration/
single-engine branches, then grouped checks, installed original SDK/tokenizer,
original-weight full parity and matched repeated performance; Terminal Bench last.
[Current source/acceptance boundaries](GRAMMAR-CONTROLLER.md).

Earlier source checkpoints below retain their original completion boundaries.

## Original Torch CUDA grammar mask — source WIP, 2026-10-07

Adds separate original U8 arange/shift/AND, bool conversion/padding/inversion,
BF16 clone/masked fill and original advanced index gather/scatter. C17 owns
exact iterator/alignment/launch policy and the finite shared-queue mask owner.
The original bits/index HOST transfer frontiers use the existing completion;
parent sampling's checked later generation retires final mask work, without
a new final mask event. Actual allocations/submissions/completions stay distinct.
Four official fixed-pin files/licenses are independently retained;16 new and63
inherited numerical definitions preserve original bodies/guards. First failed
materialization1 and corrected0 are retained. No compile/test/SAN/SDK/GPU/model/
performance occurs. Controller/client/spec/compiler reuse/configuration/single
engine and all grouped qualification remain. [Scope](CUDA-GRAMMAR-MASK.md).

## Original grammar constraint/window control — source WIP, 2026-10-07

Adds shared C17 compiler ownership, original DFS/rollback/reindex/think-end/
advance control and concrete Stream draft pruning before forward. The actual
original optional XGrammar compiler/matcher is isolated behind a C ABI; all271
official original files and37 exact DLPack gitlink files/licenses are imported
independently. Candidate version0.2.8 is not installed reference identity.
Counted choice JSON preserves original quoted alternatives and escaped NUL.
First-party fixed scratch is budgeted; opaque external bytes are explicitly
unknown rather than invented exact fit. No inference worker/event/queue/wait.

Only source/provenance/format/archive/checkpoint work occurs; no compile/test/
SAN/SDK/GPU/model/performance. Prepared real-library CPU fixture and original
HF tokenizer artifact builder remain unrun. CUDA original Torch mask,
controller/client admission, request specs/compiler reuse, configuration/
single-engine and grouped qualification still remain.
[Current scope and remaining full path](GRAMMAR-CONSTRAINT.md).

## Original wider selected-row gather fallback — source WIP, 2026-10-07

Concrete capture now selects original gather_out for>16 indices or non32-bit
SmallIndex source/result extents, preserving original chunks. Exact original
vectorized16 kernel/eligibility/load/store methods and generic128x8 scatter/
gather are connected; launch/iterator policy is C17 and hardware metadata is
admitted once. SDK profile metadata is bounded by the real chunk rather than16.
Two official fixed-pin files are independently fetched; frozen capsules stay
unchanged. Only source materialization/identity/format/archive/checkpoint, no
build/test/SAN/SDK/GPU/model/performance run. Grammar/window/configuration/
single-engine and grouped verification remain.
[Current coverage and qualification boundary](CUDA-LOGPROB-ROW-GATHER.md).

## Concrete raw logprob capture and core/bench binding — source WIP, 2026-10-07

Adds the C17 bounded capture owner, exact original chunk/order and separate
chosen/scores/I64 IDs HOST frontiers on the EXISTING completion. Every selected
collector completes before GDN keep/State commit, grammar advance or emission.
Core registry/slot holds/reset/forget/checked close account profiles and preserve
failed loans. Actual collective benchmark adds --logprobs N, emitted-token
checks, JSONL rows and explicit profile/collector resource/counter scopes.

No build/test/SAN/SDK/GPU/model/performance run; original LSE builder is still
unexecuted. Refusing HOST fixture endpoints do not qualify capture. Wider
selected-row gather, grammar/window/configuration/single-engine branches and
grouped integrated qualification remain. [Current source](CUDA-LOGPROB-CAPTURE.md).

## Raw logprob numerical path — source WIP, 2026-10-07

Adds C17 ownership/launch for the unchanged original Triton FP32 raw-LSE build
artifacts, BF16 last-dimension gather, original SmallIndex selected rows and the
complete fourteen-operation key expression. Typed original PyTorch worklets,
literal creation, dtype/view/broadcast/order and lifetime admission are retained.
Ten official fixed-pin files are independently retained; no existing vendor
bytes change. Complete capture owner/three HOST frontiers/commit binding still
remain. No compile/test/sanitizer/SDK/GPU/model/performance run; build-only LSE
generator is not executed. [Scope and remaining integration](CUDA-LOGPROB-NUMERICAL.md).

## Logprob integer selection and shared collector — source WIP, 2026-10-07

Adds signed-I64 original top-k/sort bindings: integer radix/eight passes, typed
SDK queries, small/medium/backup ordering and integer padding. No F64 conversion
or full-key-sort shortcut. Shared C17 probabilities owns completed finite rows
by absolute position, checks strict pairs/replay/emitted tokens and preserves
earlier rows on later failure, with bounded storage/provider holds.

No compile/test/sanitizer/SDK/GPU/model/performance run. These components do not
yet select a complete capture provider. Original raw Triton LSE, key/gather
operations, three HOST frontiers and capture-before-commit remain, alongside
grammar/window/configuration blocks before grouped checks.
[Scope and provenance](CUDA-LOGPROB-COMPONENTS.md).

## Original indexed copy drafting — source WIP, 2026-10-07

Shared C17 CopyIndex owns frozen keys and chronological occurrences, with
original longest/latest selection and incremental indexing that does not
rewind. Stream owns admitted storage and temporary accepted-token extension;
max(room,8) precedes clipping. Actual request control queries after first MTP
enqueue/length update, before remaining head row selection. Copied peers still
perform initial absorption; no extra worker, queue, event or synchronization.

Startup configuration retains default0. Warmup and actual collective bench
prepare/retire indexes; --mtp-copy and original environment select the option.
Plans/resources/JSONL expose metadata. Source is uncompiled/untested: no build/
test/sanitizer/SDK/model/GPU/performance run. Logprob/grammar/window/configuration
blocks remain before grouped checks and integrated qualification.
[Scope, memory reservation and remaining gates](CUDA-COPY-DRAFTING.md).

## Accepted GDN operands while waiting — source WIP, 2026-10-07

Adds model/device-independent replay ownership metadata to the shared C17 core
and actual same-queue capture/restore binding for original GDN K/V/G/beta planes.
A waiting context retains exact accepted operands while peer rounds flip/write
shared banks. Rejoining restores packed held rows in original decode order;
all resident sources are captured before any overlapping bank destination is
written. The original tree/recurrence and actual acceptance frontier remain.
Normal all-selected and prompt-only passes add no preservation DEVICE work.

This replaces the model's full-pending-cohort refusal with explicit retained
ownership; the generic core's resident completeness guard remains. Pure budget
refusals precede mutation; partial submissions poison and retain loans through
own-queue drain. State reset, prefix restore, finished requests and checked close
retire them. Bench records snapshot observation, current/peak loans and submitted
copy counters. New lifetime/control fixture source is prepared but uncompiled/
untested; no build/test/sanitizer/SDK/model/GPU/performance run occurs here.

The extension preserves numerical operands rather than imitating a potential
unmodified upstream waiting-bank overwrite. Ordinary algorithm trace, actual
bit preservation, pressure fit/faults and comparative performance still need
qualification. Concrete optional providers/configuration branches remain before
grouped checks. [Detailed scope and receipt](CUDA-PENDING-PRESERVATION.md).

## Original startup, sampling configuration and statistics — source WIP, 2026-10-07

Adds a shared nonblocking C17 MultiDecoder.warm controller over the actual
collective owners: zero IDs, absent sampling, original full/partial prefill,
kept-point cut, serial prompt joining/initial drafting and at most one live
round, followed by forgetting and FIRST256 reset. MTP warms even for a following
AR workload; count clipping/EOS can skip decode. Temporary sampling configuration
restores coherent original per-Stream profiles. Reconfiguration re-admits only
private producers, preserving model/State/buffers/cache room/queue/completion.
Partial resource failures remain poisoned and attached for checked close.

Original Stream.stats now rounds binary64 durations to four decimal places,
rounds before continued() carry, and preserves original counter/cache/min_rows
rules. Prompt durations are caller-supplied, including original spent/piece
accounting. The bench records warmup metadata separately, reports original_stats
and moves decode timing before serial prompt joining as in MultiDecoder.round.
No compile/test/sanitizer/SDK/model/GPU/performance run occurs in this block;
source work precedes the owner's grouped checks. Pressure-State operands,
concrete optional providers/configurations and coherent acceptance remain open.
[Detailed scope and receipt](CUDA-ORIGINAL-WARM.md).

## Original text prefix/cut/State resume — source WIP, 2026-10-07

The shared C17 collective now owns eight remembered prefixes, original
longest-match/busy-or-longer-State copy fallback and LIFO order, and registers
actual kept references with the existing cache policy. Interior prefill cuts
keep complete projection/front, separate prefix/suffix chains and backs, lazy
rec/conv snapshot allocation and bank parity. PLE/history/tail snapshots follow
original absorb/commit order. Cache copies use floor complete pooled blocks
and separate MTP lengths. State restore and saved-tail MTP use the existing
queue/completion with appended resume phases. Finished streams discard held
rows even when a prompt State is retained. The device bench selects admit_text
and reports cached_tokens.

This advances functional1:1 conversion without new qualification: no compile,
test, sanitizer, SDK, model/GPU or performance execution. Per owner instruction,
startup/warmup, pressure-State suspension and remaining providers/configuration/
statistics precede grouped checks and integrated GPU acceptance. Historical
evidence retains its recorded scope. [Boundary](CUDA-PREFIX-STATE.md).

## Serial prompt/initial MTP and shared bench requests — source WIP, 2026-10-07

Connects per-prompt sample/capture/advance/start/first-take/initial-draft order
to the shared C17 core. First emission precedes initial drafting; the next
prompt samples only after that chain retires. Initial MTP selects serial
attention without collective tables. Absorbing one-token endings save their
last residual despite zero shifted rows. Positive confidence selects the prior
initial packet owner. Confidence0 now has a separate original mapped-sample
owner: BF16 argmax/device mapping/physical IDs, or F32 unsorted topk/values
retirement/device mapping/physical IDs/HOST choose_rows. Map IDs are the
resident original I64 weights map. Owners borrow the same completion/queue.

The actual device collective bench adopts shared Stream/request control for
AR and optional MTP, including original pending+draft windows and speculative
verification. `--mode ar|mtp` defaults AR; MTP requires collective/device.
`--mtp-confidence` defaults the original0.7 and admits0..1. Core Stream output
preserves EOS; HOST comparison retains its older separately labelled path.
Client callbacks/Streams remain owned through checked failure retirement.

Official IndexKernel.cu is retained byte-for-byte at the existing PyTorch pin;
the selected vector-index CUDA translation keeps128x4/opaque8/negative indexing
and an always-active device assertion, with an additive uniform guard.
No existing numerical source is changed. The sole new executed command fetches
this19,557-byte source (exit0); no build/test/SDK/GPU/model/performance run is
claimed. Per owner instruction, remaining functional source precedes grouped
checks. New source is unqualified, not evidence of full1:1/performance parity.
Providers/configuration/statistics, constructor warm/cut/reset, remembered
prefix/restore, waiting-State pressure and integrated acceptance remain.
[Detailed current boundary](CUDA-PROMPT-JOIN.md).

## Original initial-draft candidate sampling — 2026-10-07

Added the shared world1 Engine.sample_draft producer and HOST consumer. LSE
runs before first-max or unsorted top-k; greedy submits no top-k, and positive
top_k0 submits the full vocabulary. Serial packets are exactly3 or2*k+1 F32
values plus the separate LIE fault suffix, with one D2H and caller-retired
completion. Immutable per-slot settings/map and admission/storage budgets
remain shared; no hot allocation/query/extra event/queue/worker is added.
Existing collective _picks source behavior and65 numerical files are unchanged.

Ten existing/current Debug controls plus the new focused initial-packet check
pass; sanitizer11 pass. Unchanged original sample_draft AST matches8 branches,
physical tokens and confidence bits over explicit completed numerical endpoints,
including37/79591-column top_k0, greedy, clipping, min-p and physical maps.
LSE-only/max-index dispatch controls and HOST-only CUDA source syntax pass.
Two fixture failures, their source/artifacts and actual exits are retained.
No new CUDA SDK/GPU/math/model/performance evidence follows. Prompt serial
first-take/draft orchestration, distinct serial MTP attention/confidence0 mapped
sample branches, providers/configuration/warm/cut/prefix/pressure and integrated
acceptance remain. [Current source contract](CUDA-INITIAL-PACKET.md).

## Original decode request completion and MTP input correction — 2026-10-07

Shared C17 Stream/request control now connects completed main picks to capture
before partial commit, checked State publication, committed-prefix/counted
metadata, grammar advance, all eligible original MTP chains and emission.
No extra queue/event/worker or controller allocation is added; borrowed streams
survive DONE/checked failure close, and callback reentry/active mutation refuse.
Stream replay only emits unowed tokens and preserves original mismatch/stop/
EOS/count/error order. Backend/client/native numerical implementations remain.

Corrected an earlier algorithm error: `_draft_all` takes sampled physical token
IDs while `gdn_multi.keep` indices only feed held recurrent State. Current draft
begin requires checked verified tokens. The preceding HOST checker repeated
the mistaken caller binding; its failure/source and historical receipts are
preserved, and its assertions now distinguish both inputs.

Seven unaffected Debug collective controls plus two new current-source controls
pass; sanitizer9 pass, with changed two rerun after alias/error-mask hardening.
Unchanged original Stream matches8 cases/17 snapshots; full round AST matches6
scenarios/12 stream outcomes and physical-token absorb/order. Separate original
`_draft_all` matches16 corrected BF16/KV8 chain traces. Numerical/grammar/model
endpoints are inert/synthetic, not GPU or whole-engine acceptance. Bench remains
on its earlier AR completion loop. Prompt first-take/initial draft, actual
grammar/capture/copy providers/configuration, warm/cut/prefix/pressure and
integrated SDK/State/logit/performance remain. No remote action occurs.
[Current core contract, correction and receipt](CUDA-REQUEST-ROUND.md).

## Original main sampler selected by collective and bench — 2026-10-07

New shared C17 sampling owner composes actual numerical control, original
nucleus flow and complete-order HOST picker. Per-slot configs and every
reachable SDK shape are admitted before requests; bounded DEVICE/pinned/HOST
storage borrows the existing completion/queue without new event/thread. Nucleus
streams finish first; all other groups launch before DMA, IDs retire before
values, and prompt single-row sampling reverses that readback order after main
commit. Original whole-stream fallback reuses mass and an idle nucleus owner
rebinds to admitted row counts. Scalar-aligned borrowed reduction inputs now
follow preserved ReduceOp's actual vector-head handling; numerical files remain.

Collective READY→SAMPLING→SAMPLED connects actual BF16 logits and absolute State
positions. Completed producer picks feed original partial verification/commit;
prompt `_joined` sampling runs serially after checked commit. The default
collective bench now uses this core path, with explicit HOST comparison and
reported sampling resource bytes. It still selects AR requests.

Debug10 and ASan/UBSan/LeakSanitizer10 pass. Only the changed row-shape fixture
is rebuilt/retested afterward: nucleus3→2→1 remains passing. Unchanged Python
AST methods match24 cohorts/102 tokens/182 operation records at six widths,
including both real vocabulary widths, over explicit synthetic readbacks.
No numerical GPU/model/performance evidence follows. Initial alignment/SDK/
slice/oracle failures, their exits and source/binaries remain preserved.
Full request/config/mapped/copy/single/warm/cut/prefix/pressure and integrated
SDK/State/logit/performance acceptance remain; no remote action occurs.
[Contract, exact remaining scope and source-bound receipt](CUDA-MAIN-SAMPLER.md).

## Original complete candidate order selected by draft consumer — 2026-10-07

choose_rows.h ABI1 now preserves original I64-ID then F32-negative-value stable
indirect sort, ordered take/prefix/F64 scaling, keyed score before top_p/min_p
masks and first-index argmax. All -infinity candidates remain. Actual prepared
draft sampling selects it with I64 mapped IDs and complete budget accounting.
Original NumPy v2.4.3 numeric indirect sorts are mechanically translated to C17:
natural runs/insertion/gallop/powersort/merge decisions remain; preadmitted
scratch replaces allocator ownership. Raw official source/license/hash records
are retained. No production C++/Python/NumPy dependency or hot allocation.

Debug3/sanitizer3 and221 unchanged-original HOST cohorts/331 tokens pass.
Real local NumPy2.5.3 lexsort matches52 complete permutations/1,333,380 indices,
including both actual vocabularies. Selected draft picks match128 physical
tokens/128 confidence bits at0 ULP and8 original chain traces. Two original
reference failures preserve initial sources/binaries: Python mixed I64/U64
position-sequence F64 promotion and the upper-edge NumPy U64 saturating cast
are restored. A mistaken upstream header404 is retained. Existing65 numerical
hashes remain unchanged; no CUDA/math/model/remote/performance action occurs.
Original installed vendor/libm, main grouped/request binding and full acceptance
remain; bench stays AR. [Contract and receipt](CHOOSE-ROWS.md).

## Original nucleus controller reuses reactive completion — 2026-10-07

cuda_nucleus_flow.h ABI1 now connects the actual shared C17 mass, shares,
retired HOST view and draw implementations in one owner. It checks both initial
count1024 and whole-width SDK/workspace plans before mass submission. The
original constructor and packet frontiers each arm/observe/retire the existing
borrowed completion/event/queue. A notice or watchdog alone cannot advance the
flow. Uncovered rows retry the entire stream at completed HOST max(widths),
reuse scaled/mass and repeat both frontiers. No hot allocation, extra event,
stream or worker is added; staged picks do not publish accepted State/tokens.
Failure retains every queued loan for checked own-queue drain; failed drain
retains the owner. Dead mass GPU temporaries may be reused in queue order;
HOST writes cannot overlap queued mass operands.

Debug3 and ASan/UBSan/LeakSanitizer3 pass outside ptrace, including46 runtime/
numerical submission failure frontiers, SDK refusal before mass, stale/owner/
device/alias checks, suppressed notifications, checked guards and drain failure.
Unchanged original nucleus_rows/_draw/_stacked/one_rank and Sampling/_mix/uniform
AST over inert mass shapes and explicit synthetic packets match216 cohorts,
432 token/probability bit pairs,90 whole-stream retries and612 completion
frontiers; mass runs exactly once per cohort. Real NumPy evaluates the original
packet return views. The shares ledger/fixture extraction still matches360
cohorts/3384 operations and21 real NumPy bit/stride/alias cases. Initial strict
fixture compile and linker errors remain recorded; corrected builds/tests exit0.
Existing65 numerical file hashes remain unchanged. No CUDA compilation/math,
model/GPU/remote/performance action occurs. Main grouped/request selection,
copy-index/single/warm/cut/prefix/pressure and integrated acceptance remain;
bench remains AR. [Contract and receipt](CUDA-NUCLEUS-FLOW.md).

## Original one-rank nucleus shares composition — 2026-10-07

cuda_nucleus_shares.h ABI1 now queues original sorted F64 top-k, I64 offset
including ADD0, optional padding/fills/cats, original-column mass gather,
HOST8-byte shard copy, I64 sum and five-input packed cat/readback. Original
constructor and final HOST-copy frontiers remain explicit reactive queue phases.
Retired HOST values preserve original contiguous copy/rows1 borrowing; I64
planes stay strided. All future component/cross-stage loans validate before
prefix submission; only dead padding reuse is permitted. No new allocation/
query/event/worker/wait or State/token publication.

Debug1 and ASan/UBSan/LeakSanitizer1 pass outside ptrace, including every
submission failure, late refusal, private loan/producer retention and21 HOST
view bit-copy cases. Unchanged original AST methods match360 cohorts/3384
operation traces, including144 padding,228 whole-shard top-k and120 ADD0 cohorts.
The unchanged return expression with real NumPy matches21 HOST packet bit/
stride/offset/alias cases. Initial singleton stride canonicalization is corrected
before GPU compilation; initial narrower passing source/binaries remain preserved.
Four official files preserve constructor/zero/transfer provenance at the same
PyTorch pin. No tensor arithmetic, CUDA compile, model/GPU/remote/performance
action occurs. Bench remains AR. Draw/retry/main selection, mapped-ID indexing,
request/warm/cut/prefix/pressure and whole SDK/GPU/performance gates remain.
[Contract and receipt](CUDA-NUCLEUS-SHARES.md).

## Original sampling concatenation under C17 control — 2026-10-07

cuda_cat.h ABI1 supports original2-D BF16/F32/opaque8 domains on axis0/1,
including expanded shard widths, empty inputs and read-only input aliases.
Generated source retains17 original definitions and four guarded kernels.
Contiguous128-input/noncontiguous64-input metadata, vector16-byte, aligned
load16/8-byte, scalar and strided paths retain original grids and persistent
alignment/max-elements/offset state across batches. All loans validate before
any submission, including late-batch refusal. No hot allocation/query/readback/
event/worker/wait or accepted State publication is added.

Debug1 and ASan/UBSan/LeakSanitizer1 pass outside ptrace. Original HOST driver/
helpers/index predicate match4431 cases/5841 batches, including original capped
grids at actual full/reduced vocabularies and axis0 expanded-row inputs.
The initial leading-empty
recorder assertion1 is preserved; corrected oracle0. HOST template syntax0;
source regeneration/check0. Three official indexing files extend the same
pinned inventory. No CUDA compile, tensor arithmetic, model/remote/performance
action occurs. Shares/packet/main selection and request/warm/cut/prefix/pressure
precede later coherent SDK/GPU/performance acceptance; bench remains AR.
[Contract and receipt](CUDA-CAT.md).

## Original nucleus mass composed in shared C17 source — 2026-10-07

cuda_nucleus_mass.h ABI1 queues all ten original one-rank operations, including
BF16/F32/F64 conversions, HOST temperature clamp/reciprocal, both row/world
maximum reductions with discarded indices, subtraction/exp/MASS/floor and I64
conversion. Existing numerical bodies remain unchanged; no fusion or singleton
max shortcut is added. Every component and cross-stage consumed loan validates
before submission. Two explicit temporal bindings reuse dead full-vocabulary
planes; indices/reduction scratch reuse is ordered. Scaled/mass survive for
shares. No hot allocation/query/readback/event/worker/wait or State publication.

Debug1 and ASan/UBSan/LeakSanitizer1 pass outside ptrace, covering actual C17
composition and all ten failure frontiers. Unchanged original TensorFold AST
control matches240 HOST cohorts/2400 operation traces. Independently compiled
unchanged original TensorIterator reorder/coalesce matches65535 world-axis
layouts. Initial oracle negative-axis facade assertion1 remains; corrected
oracle0. All evidence is control/metadata only; no tensor arithmetic, GPU/model
or remote action occurs. Main selection remains unconnected and bench stays AR.
Shares/cat/packet/retry, request/warm/cut/prefix/pressure and current coherent
SDK/GPU/State/logit/stochastic/performance gates remain open.
[Contract and receipt](CUDA-NUCLEUS-MASS.md).

## Original sampling elementwise source and C17 control — 2026-10-07

Shared cuda_pointwise.h ABI1 supplies twelve original sampling-path operations,
including BF16/F32/F64/I64 casts, HOST double reciprocal followed by GPU
multiplication, row-broadcast ufunc add(alpha=-1), exp, floor and fills.
Generated source retains63 definitions from18 recorded original files; three
execution kernels gain uniform guards. Dynamic128x4, aligned vector128x8,
nocast vec1 fallback128x4 and legacy broadcast128x2 remain separate. Actual
pointer alignment, singleton byte metadata and32-bit indexing are checked;
used loans remain disjoint/private and unused inputs empty. No hot allocation,
query/readback/event/worker/wait or accepted State publication is added.

One Debug and one ASan/UBSan/LeakSanitizer CTest pass outside ptrace. HOST-only
template syntax passes over inert declarations; source is never linked/evaluated.
Regeneration/check0. Initial fixture compile2 and syntax-transform assertion1
are preserved. Conditional-brace over-extraction, the NVIDIA source anchor and
macro materialization are corrected before any CUDA compilation. Twenty-two
untouched official files extend the same pinned source inventory. No remote
job/build/lease/GPU/model/performance action occurs. New CUDA is uncompiled;
mass/shares/main producer selection, request/warm/cut/prefix/pressure and whole
algorithm/performance acceptance remain open. Bench stays AR.
[Contract and receipt](CUDA-POINTWISE.md).

## Original ordered top-k and last-axis I64 gather — 2026-10-07

Shared cuda_topk_order.h ABI1 composes original unsorted F32/F64 selection,
small/medium or backup sort, original existing-ID gather and separate ID/value
copies. Whole vocabulary still executes original top-k first. Independent
cuda_gather.h ABI1 preserves original TensorIterator operand/byte-stride order,
singleton coalescing, ineligible vectorized path and128x8 launch. Numerical
source retains10 original definitions with one uniform guard; no new production
Torch dependency, hot allocation/query/readback/event/worker/wait or accepted
State publication. All sampling loans remain private through retirement.

Cross-component metadata/SDK refusal precedes any submission. Used extents
are checked across selection/sort/gather; intentional producer bindings remain.
Four focused Debug and four ASan/UBSan/LeakSanitizer CTests pass outside ptrace.
Initial Debug8 and actual failing binaries remain; corrected fixtures compare
descriptor fields instead of unspecified struct padding. Independent unchanged
original metadata/control compiles over inert endpoints and matches408 gather
layouts,263 top-k orders and1224 original byte-offset probes. Regeneration0;
all55 earlier numerical files unchanged. Five original source files are added
at the recorded pin; partial extra-fetch1 is retained and both existing source
records verify. No remote job/build/lease/GPU/model/performance action occurs.

Main producer mass/shares/cast/cat/readback and request/output selection remain,
followed by warm/cut/prefix/pressure branches and current-source SDK/GPU/State/
logit/stochastic/performance acceptance. New CUDA is uncompiled; bench stays AR.
[Contract and receipt](CUDA-TOPK-ORDER.md).

## Original small and whole-shard backup sort under C17 control — 2026-10-07

After8df9bfab, the generator omits a space before original newline arguments.
Four added guard declarations are corrected; all21 original definition hashes,
C17/tests and prior numerical sources remain unchanged. Staged whitespace2 is
preserved; regeneration/check0 and current whitespace0 qualify this source-only
correction. No HOST/GPU suite is repeated. [Receipt](benchmarks/2026-10-07/sort-format/verification.json).

Independent ABI1 exposes bitonic/warp/block radix and three original stable
backup branches for admitted contiguous F32/F64 cohorts. C17 preserves separate
fill/per-row/global pair/segment-key/postprocess order, original OpaqueType<8>,
I64 segmented/key/count types, IntDivider and bit ranges. Unguarded original
kernels supply admission-only occupancy; SDK queries/loans are admitted once.
Execution adds no allocation/query/event/worker/readback/wait or accepted State.
Private workspace survives partial submission until retirement.

Two Debug and two ASan/UBSan/LeakSanitizer CTests pass outside ptrace. Original
small/medium methods over inert launch endpoints and unchanged large selector
match1470 metadata cases. Scratch extents are contract-tested, outside that
oracle. Generator retains21 original definitions, six uniform guards/two
unguarded occupancy kernels; all55 previous numerical files remain unchanged.
Six official files are independently fetched at the same pin; wrong SortKeys
header404/exit1 is preserved. No remote job/build/lease/model/GPU/performance
action occurs. Main sort/gather/copy/producer integration and the wider functional
branches precede later SDK/GPU/performance gates. [Contract and receipt](CUDA-SORT.md).

## Sampling numerical checker SDK and implementation-first sequencing — 2026-10-07

The standalone C17 checker compiles/links at exit0 against the preserved14 R5
numerical archives, all hash-verified/read-only. CUDA is not recompiled and no
GPU/model arithmetic runs. Invalid CLI commands return2 before admission. The
paired installed-original Torch driver prepares88 equal-byte cases over six
families, including six output-guard cases; none has run. Source capsule
a1e57d1686bffe51, actual ARM64 object/binary/commands and closure are preserved.
Supervisor1744694 and every recorded child are independently absent; container
f3c1bfa9 removed, original66306/35395086 lease free and no GPU clients observed
at2026-10-06T23:38:11.237649Z. Reference stays stopped/configuration preserved.

Following owner sequencing relayed by root, no new GPU/evaluation campaign is
admitted until remaining functional implementation is complete. Main producer/
request/warm/cut/prefix/pressure and whole algorithm/performance gates remain
open. No production ABI or numerical body changes. [SDK/checker receipt](CUDA-SAMPLING-SDK.md#remaining-acceptance).

## Current original sampling numerical SDK compiled — 2026-10-07

Dedicated .158 R5 compiles4 CUDA/21 C17 objects into14 archives at exit0,
with319 actual build artifacts preserved. Typed/F32 ReduceOp, F32/F64 top-k
with original medium sort and draft packet source compile. Original33/35
numerical definition hashes remain unchanged. Wrapper return/callback scope,
constexpr flags and U32 sort-stride deduction are corrected from actual nvcc
errors. Four preceding exit2 builds and their partial artifacts are retained.
No GPU device/model execution or whole-engine link ran. Cold original lease/
fan/host/memory admission and independent retirement/container/lease closure
are verified for every arm. Reference remains stopped/configuration preserved.
GPU numeric/vendor/main producer and whole algorithm/performance gates remain
open; bench stays AR. [SDK scope and receipt](CUDA-SAMPLING-SDK.md).

## Original typed reductions and complete shared ReduceOp — 2026-10-07

Independent C17 control now covers direct BF16 argmax, paired F64 max/I64
indices and I64 sum over whole cohorts. Shared original geometry and byte-offset
calculators serve new ABI1 and existing F32 reductions. Numerical source
preserves33 original definitions and the entire ReduceOp; no ATen runtime.
F32 public layouts and ten stages remain. No execution allocation/query,
readback/worker/event/wait or accepted State publication is added.

Debug12 and ASan/UBSan/LeakSanitizer12 pass outside ptrace. 2060 typed and960
F32 original geometry/calculator/allocation cases match. Initial extractor1,
unconfigured-target build2, superseded ROCM-only shuffle and source-review
rejected over-extraction remain preserved; final commands exit0. BF16 argmax
singleton fill, SDK/vendor/math and main producer selection remain open.
Mass/shares/sort/fallback/request/warm/cut/prefix/pressure and integrated GPU/
performance gates remain; bench stays AR. [Contract and receipt](CUDA-REDUCE.md).

## Original F64 top-k and nucleus1024 result sort — 2026-10-07

Shared C17 top-k now admits original whole main cohorts beyond16 rows, with
all original NVIDIA multiblock thresholds and fill/kth launch extents. F64
retains eight radix passes, U64 desires/masks and F64 kth/results. The original
CUB inplace medium sort preserves1024/2048/4096 sizes, paired I64 indices,
transpose/padding and original collapsed dimensions. Existing public layouts
stay ABI1; new sorted entries refuse unported small/large sorts before submit.
No allocation, query, worker, event, wait, readback or accepted State is added.

Debug11/sanitizer11 pass outside ptrace. Original metadata selectors/literal
allocation extents match2088 F32/F64 geometries; unchanged medium-sort method
matches208 plans. The generator retains35 original definitions, with eight
uniform guarded declarations. Initial target-list build exit2 and24 actual
artifacts remain; corrected final checks exit0. CUDA compilation/vendor/math,
whole-shard fallback/main GPU producer/request selection and wider State/
warm/cut/prefix/pressure/performance gates remain open. Bench stays AR.
[Contract and source-bound receipt](CUDA-TOPK-F64.md).

## Original main grouping and nucleus HOST sampling — 2026-10-07

Shared C17 metadata preserves original nucleus-first stream order, first-
insertion candidate groups, BF16 cat boundaries and launch-all-before-read.
The nucleus consumer preserves stable value/physical-ID lexsort, exact
Fraction-derived top_p cutoff, strict per-rank coverage, entire-stream fallback,
min_p, absolute-position keyed draws and fixed-point probability shares.
Storage is admission-owned; no inference allocation, worker/event/wait or
accepted State publication is added. Existing public sampling ABI is unchanged.

Debug11 and ASan/UBSan/LeakSanitizer11 pass outside ptrace. Unchanged original
methods match 253 packets, 57 fallbacks, 392 token/probability bits, 600 rational
cutoffs and 24 grouping traces. 240 cutoff cases disprove a floating multiply
shortcut. Command exits 0. This is HOST metadata/consumer qualification only:
main BF16/F32/F64/I64 GPU production, request/output integration and full
State/logit/performance checks remain open; bench stays AR. Original warm/
cut/prefix/pressure branches remain. [Contract and receipt](MAIN-SAMPLING.md).

## Original main verification and partial State acceptance — 2026-10-06

Generic C17 `draft_accept` preserves original first-child/EOS/root/room
semantics with planned caller loans. The actual collective now consumes
completed sampled metadata and selects original prefix counts/output IDs,
GDN keep operands, PLE shifts/history and positions. Prompt pieces stay full;
verified outputs publish only after the existing checked COMMIT completion.
No new worker/event/wait or verification execution allocation is introduced.

Debug10 and ASan/UBSan/LeakSanitizer10 pass outside ptrace. 1,800 original
tree cases and 38 BF16/KV8 segments over 20 cohorts match unchanged original
accept/keep/commit methods. Next-round pending rows, two mixed prompt cohorts,
input refusal, delayed completion and five failed-commit retirements pass.
Two oracle fixture exits1 and ptrace LSAN exit8 remain preserved. SDK/GPU
numerics are unqualified; bench stays AR. Complete main sampling/request output,
reconfiguration/copy/single/warm/cut/prefix/pressure and integrated numerical/
performance gates remain. [Contract and receipt](CUDA-MAIN-VERIFY.md).

## Original candidate packet producer and automatic core sampling — 2026-10-06

The independent C17 packet owner now binds selected BF16/F32 cohorts to
original top-k and ten reduction stages, two separate index casts and F32
concatenation. Admission owns budgets/storage and every CUB cohort plan;
execution allocates/queries nothing. Prepared collective drafts submit exactly
one packet/status D2H before the existing completion, then sample/map physical
IDs and select the next chain stage in the core. No client picker, new event,
worker, wait or main State acceptance is added. Copy-only cohorts skip packets.

Eight Debug and ASan/UBSan/LeakSanitizer controls pass. Original `_picks`/order
matches 30 HOST cohorts, 38 physical IDs and 38 confidence bits (0 ULP), including
two filtered cohorts. Twelve integration-failure retirements, 30 observed
constructor failures, six budget refusals and small/multiblock lifetime controls
pass. Compiler2/CTest8 fixture failures and source/binary snapshots remain.
CUDA SDK/numeric/vendor qualification is open; bench remains AR. Main acceptance,
sampling reconfiguration, copy-index/single/warm/cut/prefix/pressure and integrated
model/performance gates remain. [Scope and receipt](CUDA-DRAFT-PACKET.md).

## Original radix top-k source and C17 owner — 2026-10-06

Independent `cuda_topk.h` ABI1 preserves original NVIDIA single/multiblock
selection, hardware-derived 4..64 items per thread, original tensor/grid geometry,
unsorted radix ties and four multiblock passes. C17 submits fill/clears, histograms,
prefix/within/kth counts, two original CUB row-key scans and gather. CUB storage
query is admission-only and compiled-version refusal precedes submission.
All used loans are checked; partial failures stop with no State publication.
Selected source mechanically retains 27 original definitions, adding only uniform
kernel guards to seven declarations. No Torch runtime, allocation, readback,
completion or worker is added. Debug7 and ASan/UBSan/LeakSanitizer7 pass. 1,088
HOST geometries/layouts match unchanged original selectors and protected-dim
collapse; they do not test selection arithmetic. CUDA SDK/CUB query, GPU ties/
installed-vendor equivalence and performance remain unqualified. Candidate row
conversion/packet/single-D2H and collective selection remain, followed by main
acceptance, warm/cut/prefix/pressure and full model/performance gates.
[Contract and source-bound receipt](CUDA-TOPK.md).

## Original GPU candidate reduction source translated — 2026-10-06

Independent `cuda_row_reduce.h` ABI1 plans contiguous F32 cohort maximum/I64
first-column and full-row logsumexp scratch from explicit device attributes.
The C17 owner preserves ten separate max/amax/abs/equality/mask/subtract/exp/
sum/log/add submissions, checked disjoint loans and partial-failure stopping.
Translated selected CUDA source retains four thread accumulators, aligned
head/body/tail, original X/Y and last-CTA trees, fences/counters and singleton
output vectors. No Torch runtime, HOST readback, allocation, event or worker.

Six focused final-source Debug and ASan/UBSan/LeakSanitizer CTests pass. 960
actual C17 geometries match unchanged pinned PyTorch selectors, including
original TensorIterator coalescing, over HOST fixtures. Initial fixture abort/
exit1 and its source/binary remain; its corrected counterpart uses original
coalescing methods. CUDA SDK compilation and original installed-vendor/GPU math
are unqualified. Radix top-k, active-row F32 packing, original single packet/
readback and collective selection remain, followed by speculative acceptance,
warm/cut/prefix/pressure and full integrated model/performance gates. No new
GPU rate follows. [Contract and source-bound receipt](CUDA-ROW-REDUCE.md).

## Draft controller connected to collective numerical flow — 2026-10-06

This historical increment's caller operand claim was later disproved and
corrected by the full-round AST control described above: MTP consumes sampled
tokens, not held row indices. Its original source/receipt remain preserved.
The earlier core derived `gdn_multi.keep` row operands from retired
main windows, stages MAIN/HEAD residuals, packs independent MTP tables and
submits full MTP/reduced head for each depth. Checked completion/table retirement
precedes HOST MTP lengths/draft counts. Same queue/completion object, no worker
or explicit drain. Plans admit reusable controller/kept metadata.

Four Debug and ASan/UBSan/LeakSanitizer suites pass. Sixteen BF16/KV8 C traces
match original `gdn_multi.keep`/`_draft_all`; eleven failure retirements pass.
Client header consumer recompiles. Initial fixture build/test/debugger failures
and actual sources/artifacts/exits remain. This is HOST wiring, not GPU math.
Bench stays AR; GPU top-k/max/logsumexp must join the original one-readback
frontier. Speculative acceptance, warm/cut/kept snapshots, prefix/pressure and
integrated model/State/logit/performance acceptance remain.
[Exact boundary and source-bound receipt](CUDA-MTP-DRAFT.md).

## Original chain policy and mapped draft sampling in C17 — 2026-10-06

The new shared `lie_draft` metadata controller translates `_draft_all` room,
trim, MAIN/HEAD residual selection, original packed/cohort rows, copy bypass and
confidence stopping. `_picks` HOST consumption preserves literal cohort width,
physical-ID keyed draws, first-column greedy maximum, min-p and raw-logit
temperature-1 confidence. No worker/event/wait/model commit is added. Existing
sampler ABI/math remains; budgets cover all metadata and execution allocates
nothing. Model/platform/client bindings can share these contracts.

Two focused CTests pass Debug and ASan/UBSan/LeakSanitizer. Unchanged original
AST methods match eight complete symbolic chain traces and 128 physical picks/
confidence bits across 64 packet cohorts; maximum observed confidence 0 ULP.
Sources/binaries/actual exits are retained. This is HOST policy/consumer
evidence: GPU top-k/logsumexp production and live collective chain binding are
still absent, bench remains AR. Original warm/cut/kept snapshots, copy-index
production, prefix/resume/pressure and integrated numerical/performance
acceptance remain. No new GPU measurement follows.
[Exact contracts and source-bound receipt](DRAFT-POLICY.md).

## Original MTP stage/absorb connected to shared collective flow — 2026-10-06

The additive absorbing begin entry selects actual main-forward -> saved
residuals -> staged IDs/LAST/streams -> full no-logits MTP -> MTP fills -> prompt
commits before existing completion. Mixed decode commits follow checked
acceptance. Nonblocking staging-event queries repeat neither finish nor clones
and add no worker/full drain. Immutable prompt tokens preserve PLE history.
Accepted MTP positions publish only after retired commit; failures retain loans.

Debug3 and ASan/UBSan/LeakSanitizer3 pass. Four BF16/KV8 standalone/mixed
two-piece traces match unchanged original AST stage/absorb over inert metadata.
Alias skips, waits, histories, saved residuals, publication/reset and eight
failure retirements are covered. Client object recompiles. Two initial fixture
assertion failures/exits8 retain sources/binaries. No SDK/GPU/model/rate follows.
Bench still uses AR; warm/cut, prefix/resume, chains/sampling, pressure and
integrated CUDA State/logit/performance remain open.
[Current contract and source-bound receipt](CUDA-MTP-ABSORB.md).

## Complete original MTP compute composed in shared C17 core — 2026-10-06

The private core computation now follows the full original MTP input -> HC/
attention -> HC/MoE -> finish/readout -> selected head sequence. Head-cache and
position/table loans remain independent of AR. Draft experts retain original
decode/F32 slots; prefill retains BF16 slots. Skip-head, full-head and selected
last-row branches preserve original shapes/views and contiguous reduced logits.
Compute adds no allocation/wait/event/worker or State acceptance. Partial
submission failures poison the owner and retain loans until checked close.
Planning includes draft flags and dedicated table/pinned metadata; cache growth/
policy/reset preserve the MTP frontier. AR finish uses the shared helper.

Two focused final-source CTests pass Debug and ASan/UBSan/LeakSanitizer: existing
AR owner controls and twelve MTP BF16/KV8 draft/prefill/projection combinations,
plus pre-submit refusal and partial failure retirement. Commands exit0; actual
C17 submission/contracts run against inert numerical endpoints. No CPU model
forward, remote build, GPU arithmetic or new rate is qualified. Production
request selection is still AR. Original staging/absorption/warmup/cut, chained
draft sampling/acceptance and GPU State/logit/SDK checks remain, followed by
prefix/pressure and matched repeated performance. [Contract and receipt](CUDA-MTP-FORWARD.md).

## Exact original default draft head loaded in C17 — 2026-10-06

The next original MTP dependency is now present: the exact 79,591 default IDs,
clipped to full vocab, select original lm_head words/scales/biases without
requantization. The reduced fragment head and I64 map precede MTPW in the final
loading group; main group plans/IDs remain unchanged. Head/map/gather staging
and new owned catalogue metadata are accounted, and partial loading never
publishes device loans. No CPU model arithmetic or extra inference threads arise.

Five focused final-source CTests pass Debug and ASan/UBSan/LeakSanitizer outside
ptrace; the actual bench client object compiles. The complete default set and 12
vocabulary clipping cases match the pinned source data. Sparse synthetic plane
bytes/ID map, padding, alias/budget/ownership/refusal and deferred-load failures
pass. One initial build exits 2 because the new target had not yet been generated;
explicit configuration and subsequent builds/tests exit 0. Source/binaries and
actual command exits are preserved. No remote build/GPU/model/performance run
occurred. Full MTP forward/default warm/cut, other vocabulary overrides, prefix
and pressure integration remain open. [Contract and receipt](CUDA-DRAFT-HEAD.md).

## Original MTP input sequence translated — 2026-10-06

The C17 input stage now binds resident embedding/FC/norm loans to original
buffers and submits embed, whole-row norm/FC embedding, whole-wide norm/FC
hidden and BF16 stream add in original order. New reusable CUDA RMS/stream-add
source preserves captured original reductions/rounding. Real checkpoint
headers independently confirm2560/10240 norm widths; existing original Triton
TTGIR/PTX/SASS was collected without GPU execution or cache mutation. Original
source hashes match the frozen local source. Device-free CPU disassembly
containers are closed/removed, with preparation failures retained.

Focused actual-C17 descriptor/binding/partial-submission controls pass Debug
and ASan/UBSan/LeakSanitizer. No CPU arithmetic/model forward or CUDA kernel
compilation/execution is claimed. The new input stage still needs real SDK/
equal-input numerical acceptance and collective selection; MTP attention/MoE/
mixer/draft head, original warm/cut, prefix and pressure integration remain.
Earlier GPU measurements remain source-bound. [Scope and receipt](CUDA-MTP-INPUT.md).

## Original MTP module bound and loaded in C17 — 2026-10-06

The catalogue previously excluded `language_model.mtp.*`, blocking original
synthetic MTP warm/cut even for measured AR requests. Configured one-layer MLX
affine4 MTP now binds by default: two FCs, embedding/full-stream norms, attention,
both inject HCs, routed/shared MoE and final non-inject mixer. Missing configured
tensors refuse. Existing main group IDs/plans remain unchanged. Bench planning
and loading use the actual group count; shared/private loading owners retain
existing budget, pin, poison, drain and retirement contracts.

Four focused HOST byte/ownership controls pass under ASan/UBSan/LeakSanitizer.
The runtime fixture now permits two FIFO operations, covering shared-gate
expansion followed by mixer upload without adding a production wait. Seven MTP
failure/retirement controls supplement existing tests. The client compiles with
warnings as errors after removing one unused local; failures remain preserved.
No CPU model forward, remote SDK build, GPU MTP or new performance qualification
is claimed. Reduced draft head, numerical forward, warm/cut, prefix and waiting
pressure integration remain open. [Source/commands/limits](benchmarks/2026-10-06/mtp-weights/verification.json).

**Measured progress during the one-to-one conversion:** restoring original
admission, reset and scheduling is accompanied by improved native rates on .158:

| Metric | Previous native | Admission | Latest C1 measured (`a0dd250a`) | Change from previous native |
| --- | ---: | ---: | ---: | ---: |
| Prefill to first sample | 2,296.66 token/s | 2,312.43 token/s | 2,315.07 token/s | **+0.80%** |
| Inter-output decode | 21.18 token/s | 22.54 token/s | 31.05 token/s | **+46.60%** |

These measurements use **8,192 input tokens, 256 generated tokens and C1** in
a logical 256K window; **256/256 output IDs match unchanged TensorFold**.
They compare native checkpoints `7cb4366d`, `872ef87f` and `a0dd250a`, with one
first trial per checkpoint. Full algorithm/performance parity and repeatability
remain open; the later read-ahead change is outside these GPU timings.
[Recorded values and source scope](benchmarks/2026-10-06/collective-sampling-gpu/comparison.json),
[observational graph](benchmarks/2026-10-06/collective-sampling-gpu/observations.svg).

## Corrected collective C2 matches fresh original; decode improves — 2026-10-06

Source `3f242791` completes the real C2 test and an unchanged TensorFold
v0.6.1 C2 control: **512/512 generated IDs match**, with 8,192 input and 256
output tokens per request, AR/temperature0/KV8, five slots/depth6, chunk2048
and a logical256K/physical262151 window. The native run submits 192 mixed
layers,263 collective rounds and12624 MoEs, with zero admission waits/ends.

| C2 first-trial metric | Native C17 | Original TensorFold | Native change |
| --- | ---: | ---: | ---: |
| Aggregate decode while both requests are active | **50.19 token/s** | 49.29 token/s | **+1.83%** |
| Cumulative prefill through both first outputs | 2,290.45 token/s | 2,643.87 token/s | -13.37% |
| Whole-generation output throughput, including prefill | 29.62 token/s | 30.98 token/s | -4.39% |

The common decode interval starts at the later first output and ends at the
earlier last output, excluding prefill and the final solo tail. Actual counts
are 502 native/503 original, retaining cohort versus sequential callback
timestamps. Original/native request arrival roles differ. Original constructor
synthetic MTP warm/cut remains enabled; native does not yet reproduce it.
These single observations show progress during conversion, without qualifying
full algorithm/performance parity, repeatability or reactive causation.

The C1 and C2 native records use the same 16 gather workers plus one direct and
one future I/O worker; inference retains one owner and one ordered CUDA queue.
The source-bound SDK compiles eight C17 units, retains 101 archives/254 verified
dependencies and 107 artifacts, and recompiles no numerical CUDA unit.
All SDK/model/control/collection exits are 0. Independent collection confirms
owned supervisors/children gone, containers removed, original lease released,
GPU clients absent and stopped reference/configuration preserved.
[Comparison and definitions](benchmarks/2026-10-06/collective-c2-gpu/comparison.json),
[source/command/closure receipt](benchmarks/2026-10-06/collective-c2-gpu/verification.json),
[CSV](benchmarks/2026-10-06/collective-c2-gpu/observations.csv),
[graph](benchmarks/2026-10-06/collective-c2-gpu/observations.svg).

## Historical C2 alignment failure and shared fix — 2026-10-06

The `305bdfa1` read-ahead SDK builds successfully (seven C17 units, zero
numerical recompiles). Its real C2 run exits3 at the second request's CUDA
sampler: vocabulary248320 has243 tiles, giving125388 scratch bytes and an
eight-byte result; the old125396-byte per-request stride misaligns the second
scratch by four bytes. The first request emits four tokens; the second emits
none. Failure evidence and exits are retained. No throughput from this failed
attempt is accepted; the successful corrected C2 result is reported above.

Shared C17 sampling planning now rounds scratch to125392, yielding a125400-byte
aligned stride. All client allocation/accounting/retirement consumers use the
same plan. Numerical tile offsets, kernels, sampling rule and ABI layouts are
unchanged; the alignment guard remains strict. Packed C1..C16 spans and focused
benchmark lifetime/budget controls pass Debug and ASan/UBSan/LeakSanitizer.
The incremental builder now rebuilds this additional C17 contract consumer:
eight C17 units, still no numerical CUDA recompile. Corrected `3f242791` now
passes its own SDK and C2 model/control check above. Both preceding SDK/model
jobs are terminal, processes
gone, containers removed, original lease released, GPU clients absent and
reference stopped/configuration unchanged. [Failure and HOST source receipt](benchmarks/2026-10-06/collective-sampling-alignment/verification.json).

## Original selected-prompt read-ahead moved into core — 2026-10-06

The model/platform-neutral C17 policy now forecasts only selected unfinished
prompts, preserving each prompt's full configured prefill width rather than
sharing a client-side budget across all queued requests. The benchmark attaches
IDs to core forecasts. `begin_prefetched` preserves original I/O order: decode
gather (if present), selected prompt forecasts, current prompt gather. Forecast
geometry refuses before submission; partial failure retains checked close.
No numerical kernel, thread, queue, model arithmetic or HTTP dependency changes.
Sixteen selections, sixteen read-ahead forecasts and six EWMA observations
match unchanged frozen original bodies over integer/time/list metadata only.
Focused Debug/sanitizer owner/policy checks and HOST client compilation pass,
with 25 fabricated report cases. This increment is now included in the
source-bound `3f242791` SDK and successful C2 model/control result above.
[Original HOST source/command receipt](benchmarks/2026-10-06/collective-read-ahead/verification.json).

## Original scheduling/reset/sampling path passes CUDA C1 — 2026-10-06

Actual source `a0dd250a` builds seven C17 units while retaining numerical objects
and matches all **256/256 same-input greedy IDs** from retained unchanged
TensorFold at 8K. Raw prefill is **2,315.07 token/s**, decode **31.05 token/s**,
TTFT **3.53855s**. Relative to the preceding admission observation, decode is
**+37.73%**; relative to the first collective native observation it is **+46.60%**.
Original retained rates remain 2,722.83/33.10 token/s. These are first trials;
startup/cache histories differ, so causation, steady performance parity and a
reactive speedup are unqualified. Temperature-zero output matching does not
qualify the corrected position-keyed stochastic path or full state/logits.
SDK/model controller/arm exits are 0, source/binary/model metadata are preserved,
recorded processes gone, containers removed, original lease released, GPU clients
absent and reference stopped/configuration unchanged. Standalone report export
and observational CSV/SVG/PNG graphs succeed. No reference/model restart or
download occurred. This GPU source predates the following read-ahead alignment.
[Source-bound GPU/SDK receipt](benchmarks/2026-10-06/collective-sampling-gpu/verification.json).

## Original absolute sampling positions restored — 2026-10-06

The collective core now exposes each READY logit row's original absolute
position: prompt length for first-token sampling, State position+1+row for
decode. Both DEVICE and HOST benchmark samplers consume this core value;
generated-output ordinals are no longer passed as RNG positions. This fixes
temperature>0 binding without changing the sampling algorithm, queue or
numerical kernels. Existing temperature-zero GPU evidence remains valid.
Plan/run records declare `sampling_position=absolute-state-position`, and
reports reject drift. Focused Debug and ASan/UBSan/LeakSanitizer owner checks,
actual client HOST compilation and 24 fabricated report cases pass. Mixed
3/257/33-token prompts and multi-row 5/9-token decode windows retain distinct
absolute positions; invalid phase/role/row/null-output calls refuse safely.
[HOST source and command receipt](benchmarks/2026-10-06/collective-sampling-position/verification.json).

The preceding scheduling checkpoint `56904418` has now passed its actual CUDA
SDK build: seven C17 units, 102 retained archives, 255 dependency checks and
zero numerical CUDA recompilations. Controller/arm/SSH exits are 0. Independent
collection confirms all recorded processes gone, container removed, original
lease released and GPU clients absent. Initial collection exit 1 was a
case-sensitive check of Docker's lowercase missing-object error; the same
terminal job was recollected, without restart. This SDK predates the sampling
fix; the corrected source still needs its own SDK/model comparison.
[SDK source and closure receipt](benchmarks/2026-10-06/collective-prompt-sdk/verification.json).
Full algorithm/state/logit/performance parity remains open.

## Original prompt/round scheduling integrated into core and benchmark — 2026-10-06

The C17 model/platform-neutral `lie_prompt_policy` now reproduces original
pass_limit, priority/order/piece selection and decode-share timing EWMA. Actual
collective State/request metadata feeds it; the benchmark consumes core prompt
and LIVE decode selections. Prompt completion/join order replaces request-index
decode order. Read-only planning consumes no starvation credits; eight actually
submitted skipped passes trigger original overdue priority. Idle/full workspace
and live 2,048-row limits, 64-row rounding, 128-row minimum and .7/.3 EWMA retain
the original rules. Scheduling defaults on, with original share=0.

Three focused Debug and three ASan/UBSan/LeakSanitizer CTests pass. Sixteen pass
selections and six timing observations match unchanged frozen original bodies
over integer/time metadata only. The actual owner checks background, shortest,
non-arrival join ordering, starvation and one timing observation per completed
decode round. Actual client HOST compilation passes; 23 fabricated report cases
pass and reject prompt-schedule/share identity drift. Build preparation exit 2
(a new Make target during regeneration) is retained; subsequent build exits 0.
No exhaustive historical constructor campaigns were repeated.

The shared policy adds no numerical CPU forward, HTTP dependency, worker, wait
or compute queue; reactive per-layer inference remains unchanged. This source
increment has no new GPU timing yet. Its SDK builder prepares seven C17 units
and retains unchanged numerical objects; actual SDK/model qualification remains
required. Original synthetic/MTP warm/cut, prefix snapshots, pending-stream
suspension, full GPU state/logits, pressure and matched performance remain open.
[Contract](CUDA-QWEN-COLLECTIVE.md#execution-and-ownership),
[source/command receipt](benchmarks/2026-10-06/collective-prompt-policy/verification.json).
Earlier positive timing observations retain their source checkpoint below.

## One-to-one admission conversion: positive GPU observations — 2026-10-06

The original request/cache admission integration at `872ef87f` now builds
and runs on dedicated .158. All **256/256 greedy outputs match** the retained
same-input original and previous native controls. At 8,192 input tokens,
prompt-to-first-sample throughput improves **2,296.66 → 2,312.43 token/s
(+0.69%)**, and inter-output decode improves **21.18 → 22.54 token/s (+6.44%)**.
These are concrete observed improvements during the one-to-one conversion.
Each checkpoint has one first trial; the gain's cause and repeatability remain
unqualified. Original retained rates are 2,722.83/33.10 token/s, so performance
parity remains open. Logical context is 256K, rather than 256K input.

The incremental SDK build compiles six C17 units and retains verified numerical
objects: 102 unchanged archives, 255 project dependency checks, zero numerical
CUDA recompilations. SDK/model controller and arm exits are 0. Actual native
records export JSON/CSV/plots; cross-build automatic ranking correctly refuses
missing embedded qualification identity, with its exit 1 retained. Explicit
observational comparison plots are available in the
[current GPU result](CUDA-QWEN-COLLECTIVE.md#admission-gpu-result-and-observed-improvements).

After that GPU run, source inspection found original grow-then-reset ordering
before prefill/request publication. The core now performs that ordered reset;
the focused owner passes Debug and ASan/UBSan/LeakSanitizer, including partial
reset failure with unchanged admission outputs and checked-close retirement.
The initial fixture compile typo and actual exit 2 are retained. This later
correction has HOST qualification only and is not included in the GPU timings.

Original synthetic warmup/cut (including CUDA MTP warm even for AR), remembered
prefixes, pending-stream suspension, full logits/state, GPU pressure and matched
steady timing remain open. MTP/vision algorithms stay with their existing forks;
their HIP qualification does not establish CUDA/GB10 qualification. Both .158
jobs/containers are terminal, the original lease is released and the reference
remains stopped/configuration unchanged. No new .157/.161/DS4 work occurred.
[Source/result receipt](benchmarks/2026-10-06/collective-admission-gpu/verification.json).
The following sections retain their earlier checkpoint scope.

## Original request/cache admission connected to collective State owners — 2026-10-06

Current C17 source connects the already-qualified shared `lie_cache_policy`
to the actual collective State/allocator owner. Room is captured after shared
startup; full-prompt growth, LIFO slots, count clipping, depth+2 round growth,
original alone bypass, shrink/take/give/empty ordering and newest termination
now run through actual owner callbacks. The benchmark maps users to those
slots and retains the original logical+7 physical window. This is integration
progress beyond the preceding independent metadata policy.

The updated focused owner passes Debug and ASan/UBSan/LeakSanitizer. It covers
full-prompt admission before forward, count clipping/alone bypass, no-room
refusal with unchanged outputs, cache accounting/reset, newest request
retirement and survivor replay, plus existing mixed/fault boundaries. The
actual bench client compiles against HOST interfaces; existing report tests
pass with admission observations. Build/test preparation errors are retained;
legacy cudaFree behavior is modeled without adding production drains. No old
exhaustive constructor/oracle matrices were repeated.

Progress toward one-to-one conversion is visible: actual shared C17 inference
already matches 256/256 greedy IDs at 8K; this increment moves cache growth out
of prefill windows and closes the seven-row limit difference in source. There
is no new GPU timing yet. Historical 128K prefill 1,600.90/2,341.08 and preceding
8K 2,296.66/2,722.83 have different contexts and cannot establish a speedup.
ABI2 makes the new admission precondition explicit; layouts remain unchanged
and ABI1 options refuse safely. [Current contract](CUDA-QWEN-COLLECTIVE.md).

Next: minimal CUDA rebuild of changed C17 code and the same 8K/256 model control;
then original synthetic warmup/cut, complete prefix policy and matched timing.
GPU pressure qualification and waiting pending-stream suspension remain open:
the collective retains its full-cohort refusal to protect accepted operands.
Conservative worst-window admission still differs from dynamic physical fit.
MTP/vision algorithms remain in their forks. No new remote job/GPU/lease was
started for this HOST increment. Earlier sections retain their checkpoint scope.

## Actual collective CUDA build and C1 8K/256 output match — 2026-10-06

Source `7cb4366d` builds the actual shared executor and benchmark on .158.
The native and unchanged-original arms each exit 0 and all 256 greedy IDs
match for the same 8,192 input tokens, context 262,144, chunk 2,048, KV8,
five physical States, C1, temperature zero, seed 1234 and EOS ignored.
The existing local model is mounted read-only; no download/conversion or
reference-service restart occurred. The actual native JSON also exports
successfully through the existing report tool.

Raw first-trial native/original rates are 2,296.66/2,722.83 prompt tokens/s
to first sample and 21.18/33.10 inter-output tokens/s. This is a remaining
performance gap, not a qualified speed comparison: original synthetic warmup,
request/cache admission and memory policy are still different, and this is
one fixed-order pair. Full logits/state, long contexts and concurrent GPU
rounds remain unqualified. Next: align those remaining control choices and
measure the source of the decode gap before expanding the benchmark matrix.

The full SDK build initially repeated an unchanged expensive HC compilation.
It was stopped through its owned supervisor, then the identical qualified
object was reused after checking six dependency hashes and CUDA options.
Current C17 and new CUDA control code compiled successfully. Preparation
failures and a final Docker mount-order false refusal remain preserved;
canonical mount equality/artifact retirement were checked before model use.
[Exact scope, timings and evidence](CUDA-QWEN-COLLECTIVE.md#first-gpu-integration-result).

## Collective model executor selected by the benchmark — 2026-10-06

The new shared C17 executor connects the complete original buffer/GDN/State
group to the actual numerical primitives. Each layer submits decode then
prefill pre-MoE work and one joined MoE. PLE futures/read-ahead, per-context
cache growth/shrink, pending GDN replay, full-window commit and logits are
owned by the core; the benchmark schedules requests and samples outputs.
`--gdn-flow collective` selects this path. JSON reports distinguish its shared
allocation scope and retain the existing CSV/graph interface.

One focused owner CTest passes in Debug and ASan/UBSan/LeakSanitizer; it covers
real HOST ownership with inert DEVICE endpoints, segmented/mixed rounds,
growth, replay and four cancellation/failure boundaries. The actual client
compiles against the HOST CUDA interface, and 22 report cases pass. Failed
preparation commands and the first sandbox/LeakSanitizer exit remain retained.
No old exhaustive constructor suites were repeated for this increment.

Next is a fresh CUDA SDK build and original-weight comparison on the dedicated
.158. Full parity also requires original synthetic warmup/cut, MemoryGate and
shared prefix/request/output policy. MTP/vision remain in their forks. This
increment establishes integration and HOST control behavior, not numerical or
performance acceptance. [Contract and evidence](CUDA-QWEN-COLLECTIVE.md).

Older sections retain the scope and open gates of their recorded checkpoints.

## Original physical State/five-slot shared startup; HOST-qualified — 2026-10-06

Actual C17 startup now composes buf/mbuf/pbuf, shared GDN Scratch and every
State on the existing native pool/queue. State construction preserves single
contiguous CONV, whole-bank double REC, per-linear empty scratch at seven rows,
base caches before one global PLE tail/always-present MTP position, and head
caches after them. EOS history is I64 and initial cache capacity is min(256,
window). All budgets precede backend work; no startup wait/new stream/worker.

GCC Debug/Clang Release/GCC ASan-UBSan-LSan each pass 21 selected CTests, 63
executions. Original unchanged constructor/control ASTs preserve 576 States
and 129,600 exact tensor/order descriptors, including 1M window metadata and
BF16/INT8/INT4 storage. Actual small two-State ownership exhausts 433 creation/
297 close failure endpoints per configuration. Preparation exits 2/8 remain
retained; current source/raw/binary copies are persistent. These are HOST
resource controls, not numerical CPU/GPU inference or memory-fit evidence.
[Contract and receipt](CUDA-QWEN-SLOTS.md).

Next: select this complete resource owner in the collective graph/bench, finish
collective PLE/pending/per-context commit, actual State growth and shared cache/
prefix/request/output policy, initialize MemoryGate after the full startup,
reproduce original warmup, then fresh SDK/model and matched uninstrumented PP/TG.
The main objective remains incomplete. MTP/vision algorithms stay in their forks.

## Exact original GDN round factories and cached pinned sources; HOST-qualified — 2026-10-06

The actual shared Scratch/buffer-group/native-allocator path now acquires exact
per-round I32 then I64 pinned/DEVICE tables and nonblocking uploads. Their HOST
sources retire only after actual numerical completion; DEVICE tables remain
through completed acceptance/discard. Commit counts are genuinely absent until
admitted preflight and exact acquisition. There is no startup Y/table DEVICE
allocation, extra compute stream, worker, per-copy event or unconditional layer
wait. Default original pinned power-of-two/exact-bin/LIFO reuse retains physical
backing until checked close; conservative full cached backing is admitted.

GCC Debug, Clang Release and GCC ASan/UBSan/LeakSanitizer each pass 18 CTests:
54 executions. The real owner covers 69 new table acquisition/alias/copy/free/
event-query/failed-drain controls, 18 creation/16 close faults, two reordered
36-layer rounds and cached reuse per configuration. All 535 actual table
payload elements and four nonblocking I32/I64 copies match unchanged original
Tables/to_device for two rounds per configuration (1,605 elements in the three
preserved datasets). Original Scratch checks retain 96 cases/480 tensor-byte
comparisons. These are HOST metadata/submission controls, never numerical CPU
model execution, physical fit, SDK/GPU acceptance or a performance comparison.

Table preparation exits 8/2/8/8 are preserved. A preparation mistakenly rebuilt
the previous Debug build directory, invalidating 17 artifact bindings from the
historical 8f7c7002 receipt; its frozen source/raw results remain intact. The
incident is recorded. New campaigns refuse existing build directories and copy
qualified binaries/objects/archives under persistent evidence.
[Current receipt](benchmarks/2026-10-06/read-ahead/gdn-round-table-host-qualified.json).

Next: original physical state layout/five-slot startup, collective graph/bench
selection, PLE/pending/per-context commit and cache/prefix/output composition,
original warmup, then fresh CUDA SDK/full-model and matched uninstrumented PP/TG.
General multi-stream PyTorch HOST allocator behavior and original early H2D
source-retirement timing are not claimed by this serialized specialization.

## Shared original DeltaNet Scratch/native Y factory; HOST-qualified — 2026-10-06

The C17 model owner creates all five original empty Scratch tensors and holds
the original group's decode P/OUT/XS plus same native allocator/queue. Additive
factory preflight admits genuinely absent Y, then front -> exact current-row
allocation -> complete actual-loan validation -> tree -> back -> ordered Y
retirement. Canonical linear/pre-MoE composition uses this template. Both event
frontiers, accepted replay and independent state/scratch bank selection remain.
There is no startup Y, inference worker or new compute stream. Late provider
failure poisons/retains resources for real drain and checked retirement.

All 16 focused CTests pass Debug/Release/ASan/UBSan/LSan, 48 executions. Actual
buffer/pool/Scratch/cycle owners run two reordered three-sequence/36-layer rounds,
72 exact-row Y requests, 21 creation/16 close faults per configuration. Legacy
and factory linear/pre-MoE controls and malformed/partial Y/reentrancy/retirement
cases pass. Unchanged original Scratch AST/constants produce 96 preserved cases
and 480 exact tensor-byte comparisons. Final handles 94431/2703 are collected0;
R1 handle22631/CTest8 and its exact source/fixture alias failure remain retained.
Only HOST metadata/submission/lifetime controls ran; no numerical CPU forward,
remote operation or standing reservation. [Contract](CUDA-QWEN-GDN.md),
[HOST receipt](benchmarks/2026-10-06/read-ahead/gdn-factory-host-qualified.json).

The actual shared owner is connected to buffers/cycle/allocator; collective
model/bench selection remains open. Existing bounded sealed tables/pinned
metadata are separate from original exact-round allocation factories. Physical
state banks/five-slot initialization, collective PLE/pending/commit, complete
cache/prefix/output policy, original warmup and fresh SDK/model/full-algorithm/
matched PP/TG acceptance remain required. The whole objective stays active.

## Separate shared DeltaNet loans; HOST-qualified — 2026-10-06

Additive C17 field planning/creation borrows separate Q/K/V/G/beta, all projection
planes, Y/OUT/XS and sealed DEVICE metadata. The arena constructor uses the same
cycle implementation. Complete-span admission and later state/weight/control/
HOST-output exclusions include unused backing suffixes. Canonical layers keep
original capacity strides and independent scratch/recurrent bank selection;
front/tree/back, replay and both completion/acceptance frontiers are preserved.
No numerical allocation, new stream, inference worker or layer-time wait.

Ten focused CTests pass in Debug/Release/ASan/UBSan/LSan, thirty executions.
Both constructors exercise reordered cohorts, pending replay, irrevocable
commit and creation/upload/stage/event/drain/free faults, alongside existing
linear/state/graph/session owners. Final local handles 70006/10238 are collected
0, with unchanged frozen source. This is HOST metadata/submission/lifetime
evidence; numerical callbacks never access model payload. No remote operation.
[Contract](GDN-FIELDS.md), [HOST receipt](benchmarks/2026-10-06/read-ahead/gdn-fields-host-qualified.json).

The actual shared GDN owner/buffer-group caller, original exact-row transient-Y
factory, physical state banks/five-slot startup and collective graph remain
open, followed by original warmup and fresh SDK/model/full-algorithm/matched
PP/TG acceptance. The whole parity objective remains active.

## Complete original window tensors and shared group; HOST-qualified — 2026-10-06

The C17 original `Buffers`/attention/expert constructors now own all 80 named
slots, their actual separate shared-native allocations, six pinned HOST loans,
staging event, initialization and checked retirement. HC/MoE binding maps these
loans to existing numerical contracts, preserving original split-K partials,
injection separation, expert item capacity/sentinels and BF16/F32 pairs. Logical
counts remains eight bytes; an explicit four-byte numerical-fault suffix is
separately admitted and reported. The group creates original buf/mbuf/pbuf in
order: five slots/depth six preserves 35/35/2083 rows even for AR. All group
budgets precede allocation; close refuses any consumer before freeing another
and uses one shared-queue drain. No new compute stream/worker or create-time
HOST wait is introduced.

All 26 CTests pass Debug/Release/ASan/UBSan/LSan, 78 executions. Seven unchanged
original methods/functions and five original group-constructor statements give
720 standalone/288 group preserved cases and 105,132 exact logical tensor
comparisons, including capacity 1M. Real C17 buffer/pool/queue owners exercise
109/78 single and 340/225 group creation/close faults per configuration. These
are HOST shape/metadata/loan controls, with no numerical CPU or physical GPU
model. Preparation build exit 2 and frozen source for missing parser linking,
unused wait counter and fixture indentation are retained. Final handles
74888/5499 are collected 0; no remote operation or reservation.
[Contract and remaining gates](ORIGINAL-BUFFERS.md), [HOST receipt](benchmarks/2026-10-06/read-ahead/original-buffers-host-qualified.json).

The resource group has no collective graph/bench caller yet. Original shared
GDN round scratch/physical state banks/five-slot state construction, collective
PLE/pending/commit and prefix/cache/request/output policy, original warmup and
fresh CUDA SDK/model/full-algorithm/matched PP/TG gates remain open. The new CUDA
integer-window helper is source-only in this qualification.

## Original pre-MoE boundary and joined experts; HOST-qualified — 2026-10-06

Four selected original numerical variants now expose their pre-MoE boundary;
existing full/deferred layers reuse it without adding submission stages. The
linear-cycle descriptor accepts a cohort with every retained state and HOST
loan validated. Additive `lie_cuda_moe_mixed` copies decode mixed rows behind
the prompt prefix and runs one grouped BF16 expert pipeline, returning exact
pending row/weight views and each window's own injection/residual/PSS. The
original grouped tile is 64 rows. Guarded byte-copy contract/library ownership
is model-independent; C1 copy/check device bodies remain unchanged. Peer-state
validation adds a CUDA observation for N > 1, still uncompiled on the SDK.

All 24 actual selected CTests pass Debug/Release/ASan/UBSan/LSan, 72 executions,
with leak detection. Five unchanged original orchestration methods give 20
preserved joined-stage comparisons/mode, 60 records. Existing 1,920 capacity,
72 auxiliary-cache and three admission records also pass. These are HOST
metadata/control/lifetime fixtures, not CPU numerical inference. Three-context
two-layer replay and 120 mixed submission faults/mode are covered. Preparations
retain the missed cohort-test selection and actual CTest exit 8 from two test
expectation errors, with frozen sources. The runner now checks actual selected
test counts. Final handles 71852/18572 retire with exit 0; no remote operation.
[Contract and remaining gates](MIXED-MOE.md), [HOST receipt](benchmarks/2026-10-06/read-ahead/mixed-moe-host-qualified.json).

The joined primitive has no collective graph caller yet: the bench still
advances independent executors. Original shared buffers/banks/five-slot startup,
collective model/PLE/commit and cache/prefix/output policy, original warmup,
fresh SDK/model/full-algorithm and matched PP/TG gates remain open.

## Original available/live memory selected in bench; HOST-qualified — 2026-10-06

The shared C17 capacity component and bounded Linux/CUDA adapters reproduce
MemAvailable versus discrete free selection, source reserve floor/binary64
rounding, explicit override and available+globalreserved-allocated. The
original-profile bench selects the available query in its conservative
startup guard and emits current-owned-arena live observations after all
current request slots, before generation timing. Memory observation adds no
GPU allocation/drain/event or inference worker. Whole-cohort policy selection
is still open; the present client advances separate executors, not the
original mixed round.

All 19 HOST CTests pass GCC Debug, Clang Release and GCC ASan/UBSan/LSan:
57 executions with leak detection enabled. 640 preserved original capacity/
torch_live comparisons per mode give 1,920 records, with 194 invalid-option and
eight representational refusals/mode. Four actual original capacity bodies
and torch_live remain unchanged. The earlier 1/2/3 preparation campaigns stay
separate; a 10,000-value integer-division audit exposed 2,486 cast-first rounding
differences and retains that exact earlier source. Existing 72 original cache
and three admission comparisons also pass. Linux file faults, live query
failures without allocator poison, wrong owner/device, retained idle blocks
and all-slots-before-probe ordering qualify on HOST. Local handles
84280/91350/27972/24921/43139/1908 all retire and return 0.
[Contract and remaining gates](MEMORY-LIVE.md), [HOST receipt](benchmarks/2026-10-06/read-ahead/memory-live-host-qualified.json).
No remote job/build/GPU/model/lease or matched timing run occurred.

## Global native CUDA pool/queue selected in original bench; HOST-qualified — 2026-10-06

Additive model/platform resource owner `lie_cuda_memory` now supplies one
creator/device compute queue and native pool to weights/loading temporary
storage, graph arenas/preparation, fixed state/main/head caches, pending
scratch and sampling. Session/execution propagate it; original bench creates
it before weights and closes it after all consumers. Consumer close returns
loans/pins without destroying another slot's queue. Wrong graph/state queues
are refused before a hold/table upload. Explicit State cache resize and byte
geometry prepare the policy callbacks, preserving real cache epochs.

All 16 focused HOST CTests pass GCC Debug, Clang Release and GCC ASan/UBSan/LSan:
48 executions with leak detection enabled. Eight memory-owner, 57 shared-cycle,
46 shared-weight-load and 64 shared-graph fault boundaries retire without leaks.
Four five-slot state groups cover KV8/BF16 and auxiliary head presence; graph
PP/decode controls and C1/C2 resident/nonresident requests verify the common
queue and complete outputs. 72 unchanged-original cache byte/operation cases
and three original admission/round controls also pass. Two compilation failures (exit 2) failures
and exact changed failed sources are preserved. All local launcher handles
82798/61026/84504/10938/21180/5542 are collected with exit codes 2/0/0/2/0/0.
[Resource contract](CUDA-MEMORY.md), [HOST receipt](benchmarks/2026-10-06/read-ahead/shared-cuda-memory-host-qualified.json).

Allocator/queue sharing is selected in source, while whole-cohort policy/live
query/output clipping, original shared35/7/2083 buffers, physical banks and
transfers, converged batching/five-slot startup and original warmup remain
open. Existing arena layouts and conservative resource plans remain distinct
from exact source allocation layout. No remote build/model/GPU/lease or timing
run occurred; fresh SDK/model/algorithm and matched PP/TG gates are pending.

## Shared original cache-pressure policy HOST-qualified — 2026-10-06

Additive model/platform-neutral `lie_cache_policy` is linked through `lie_core`.
It owns bounded request/free/kept metadata and MemoryGate, with backend geometry,
resize/reset/live/empty/prefix/termination callbacks. Growth, eligible oldest
kept eviction, keep/protect/busy exclusions, alone bypass, failure accounting,
force shrink, LIFO reuse, newest-first termination after oldest blockage and
nonnegative output clipping follow unchanged original MultiDecoder methods.
No worker, wait, HTTP dependency or numerical model forward is introduced.

Current source passes12 HOST CTests in GCC Debug, Clang Release and GCC
ASan/UBSan/LSan, with leak detection enabled:447 complete resource records
across17 scenarios/mode, plus6144 original gate operations. Actual original
method bodies/decorators and MemoryGate module execute unchanged. Allocation
failure, copied inputs, wrong-owner/reentrancy, live/reset/resize/empty faults
and authoritative partial termination are covered. All15 current source
bindings stay unchanged throughout the successful campaigns. The earlier
HOST R1 success and exact15-file source snapshot remain separate.
[Contract](CACHE-POLICY.md), [HOST receipt](benchmarks/2026-10-06/read-ahead/cache-policy-host-qualified.json).

Only HOST policy metadata/callback semantics qualify. Global CUDA allocator
and live memory, initial room after original buffers/slots, model prefix and
request integration, retired-round cohort selection and actual output clipping
remain open. The present per-state KV pool is not the original global allocator.
Shared35/7/2083 buffers, physical banks/transfers, five-slot/converged batching,
startup warmup, fresh model/whole-algorithm acceptance and matched PP/TG remain.
No new remote job/build/GPU/lease/waiter/reservation has been started.

## Retired slot reset/recycle/rebind selected in resident bench — 2026-10-06

The original-profile shared C17 state/session/execution now preserve owners
across resident trial requests. Reset retains caches/epochs, abandons retired
pending operands and zeros accepted state on the same queue without allocation
or drain. Recycle shrinks only grown caches to256 and retains idle segments;
rebind preserves ticket generations and refuses active/failed slots. Resident
bench explicitly retires successful requests and reuses one creator/user.
All45 focused HOST CTests,12 original reset/shrink controls,72 existing cache
byte/operation cases and three round controls pass Debug/Release/ASan/UBSan/LSan.
Build2/CTest8 preparation failures and exact changed source versions remain
preserved. A shared C17 MemoryGate separately passes six HOST tests/6144
unchanged-original metadata operations; its global CUDA runtime selection
remains open. [Reusable scope](REUSABLE-SLOTS.md), [gate scope](MEMORY-GATE.md).
There is no new remote SDK/GPU/model or timing qualification for these sources.

## Auxiliary-cache/round SDK qualified; model lifecycle gate retained125 — 2026-10-06

Dedicated `.158` `native-qwen-dynamic-head-build-r1` completes0 at05:54:49UTC
under the original device66306/inode35395086 EX|NB lease. Production C17 source
is44ca1a18; its584-file manifest is50ab2ccebe3078f8d667058948278226ba68e41808a185c7a4d8a465acf08c49.
All29 Release and29 ASan/UBSan/LSan ARM64 HOST tests pass. Thirteen C17 units
compile and the actual bench links: four archives change,85 remain identical,
no archive is added and90 artifacts are bound. All numerical CUDA members
remain unchanged. Supervisor1056099/start96150512 is absent, all three owned
containers are removed, launcher0 is reaped and its lease closes. Source/
artifact/reference STOP/configuration/free-GPU postflight passes.

[SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-sdk-qualified.json)
SHAeae53853bf78dc61acc38be9f254a9042de940c49dd4b0c6b6c9a9fa61a81be4
binds23 raw records,13 current helper/delta sources, the complete584-file
manifest and90 artifacts. Actual SDK result SHAe1610cf7c5927d012dfd4c727d43d7e3f8f0924462448069edb7277c7dbdb006.
The earlier65996ae7 model/cache-gate125 remains unchanged evidence.

Model R1/capsuleed4918fbbfedd9da retains125 for a diagnostic assumption that
original State.version must be1 after warmup. R2/capsulee5b1f4a92d4294ee retains
125 for late original head capture after finish had reduced its cache. Their
native arms finish0. R3/capsule6db02e3e1dd16229 runs only original0 and reuses
unchanged native R2 evidence, independently hashing its actual retained files
before/after recovery. It captures the final head at the actual commit boundary.
C1/prompt131072/output256/logical262144/physical262151/chunk2048/KV8/IO16/AR
remain fixed. All2102 fields/3221437840 bytes,256 full-vocab logits/samples/
outputs match, including two187MiB inactive-head snapshots.255 room checks,
physical extents and13-group accounting match, but the strict raw lifetime
gate retains125 for C1/original3 versions. Original finish leaves position0,
capacity256/version4/account4685824. No reset or normalization of those raw
counters occurs. Independent full-binary verification is still pending.
[Controller-observed diagnostic and retained failures](benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-model-diagnostic.json).
All three model supervisors/containers are retired and launcher125 results
collected. These diagnostic waits make timings unusable. Global MemoryGate/
allocator/eviction/output clipping, startup warmup, shared35/7/2083 buffers,
physical banks/transfers/converged batching and matched PP/TG remain open.

## Auxiliary head ownership and original first-round placement corrected — 2026-10-06

The two differences observed on real `.158` model source65996ae7 are corrected
in current C17 source. Model head presence now selects a physically allocated
auxiliary cache even with drafting disabled; accounting counts owned groups.
Shared model/platform-neutral byte storage adds initialization partitions and
copied per-layer frontiers while preserving existing public ABI1 layouts.
Primary KV/index/pool initialize before the auxiliary partition; resize still
visits complete layers in order. Primary caches preserve accepted text while
the dormant head preserves zero rows and submits no prefix copies. Auxiliary
loans use existing creator/queue/hold/growth lifetime contracts. No MTP forward
or draft acceptance is implemented by this cache increment.

The session skips a redundant room check only when first decode starts exactly
at the admitted prompt end. Subsequent rounds retain source position+8 checks.
The HOST oracle now executes unchanged original round/_fill bodies to the
explicit pre-forward boundary, using metadata-only prompt-pass fixtures; it
no longer hand-inserts _make_room after completed prefill. Whole8184 prompt/
33-row pieces/three outputs produces needed8192/8193 and growth8192/8199.

All15 focused CTests pass in gcc Debug, clang Release and gcc ASan/UBSan/LSan:
45 executions. Twenty-four unchanged-original State/KV comparisons per mode
agree on full synthetic bytes and allocation/zero/copy/retirement operations,
including partitioned head initialization, growth/clipping/shrink/same-size/
no-op and KV8/BF16;72 total. Three original round/_fill control comparisons
pass. Per configuration,39 auxiliary creation/copy faults and47 auxiliary
cycle creation faults retire without leaks, with old33/41 controls retained.
Initial CTest8 from a stale expected extra-check count remains preserved,
including the exact failed fixture source; corrected final commands finish0.
All local handles24683/55547/16825 are reaped8/0/0.

[HOST receipt](benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json)
SHA5e604a21aeee5ad3c29f49f1a4e98a9985be89eddf3fe976478833808cfd4538
binds139 sources,219 build artifacts,389 final raw files and five preparation
files. No new GPU/model/SDK acceptance follows from HOST fixtures. Next is a
fresh source-bound ARM64/SM121 SDK and unchanged-original/native model case.
Global MemoryGate/allocator/eviction/output clipping, shared35/7/2083 buffers,
physical banks/transfers/converged batching and matched PP/TG remain open.

## Dynamic SDK and 128K numerical matches verified; cache parity fails — 2026-10-06

Dedicated `.158` `native-qwen-dynamic-build-r1`/capsule90ade6bacb47f5c1
completes0 under fresh original-device EX|NB admission. The584-file compiled
source manifest isb1c75e441dc9cdafaf9d8f1f80c37acdb20825ef42e752867e053906b15a554f,
bound to production checkpoint65996ae7. Twenty-nine Release and29
ASan/UBSan/LSan ARM64 HOST tests pass. Thirteen current C17 units compile and
the actual bench links; nine archives change, one cache-pool archive is added,
79 archives stay identical and90 candidate artifacts are bound. All numerical
CUDA members are retained unchanged; no GPU device/model is exposed by the SDK.

The [SDK receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json),
SHA190cdf02fb3a368d1ada2b4f5345fc264ce448f6aa2109a60ca7605792ef55b3,
binds23 raw records. Actual result SHA9640025aa341ce62ceba305dd6fb60317f811e8698e62b2e7f3ed6bec397a183.
Supervisor906679/start95732963 is absent, all owned containers are removed,
launcher0 is reaped and the original lease closes. Source/artifact/reference
STOP/configuration/free-GPU postflight passes. This is SDK/HOST qualification,
not original-weight inference or performance acceptance.

Distinct model attempt `native-qwen-dynamic-model-r1`/capsuled161ef527b5bc7d4
retains observer-build1/controller125: the trace source lacked its diagnostic
cuda_attn_multi_diag.h in the capsule. No model/GPU arm ran. Supervisor1016703
is absent, launcher125 reaped, container removed and postflight/lease closure
pass; seven raw files preserve the failure. R2/capsule76d817a8103313eb adds
the unchanged diagnostic header and binds the actual R1 failure. Engine SDK,
numerical sources and flags stay identical. New fresh admission starts
supervisor1017700/start95871379: observer-build, trace-control, runtime-control,
native and unchanged-original model arms all complete0. Its actual controller
retains125 with `Actual dynamic cache extent/accounting differs`.

The case remains C1/prompt131072/output256/logical262144/chunk2048/KV8/IO16/
MTP off. Diagnostics now check actual139264-row HOST/DEVICE cache extents,
whole-request/round room checks and accounting in addition to all2090 fields,
256 logits/samples/outputs and original launch ordering. The unchanged original
request and installed allocator settings are observed separately. Its final
comparison exposes two real differences. Both caches grow once to139264 rows,
but original State owns13 groups including the dormant MTP head even in AR;
native owns12. Accounting is2549088256 versus2353004544 bytes, a187MiB physical
group difference. Native makes256 room checks against original255: original
round joins completed prefill and first decode without another room check.
The earlier HOST oracle qualified selected method bodies but never original
round/_fill placement, so it did not catch that redundant native check.

All2090 complete fields/2,829,270,416 bytes,256 logits/samples/output IDs and
final pending state match. All19200 prompt records and24 sampled six-stage
decode traces agree. The [diagnostic receipt](benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json),
SHAaaddba843627eb443857e1e5398263ac222d5de5f0025228a492e48be7ded953,
preserves actual result125/SHA8ee54c2311f77b678a732cea3070c5e7431dcc70d49873165dd2569c4da9b771.
Read-only `native-qwen-dynamic-verify-r1`/capsule0aa8c6e83375a6cd completes0:
4436 actual binary files,48 metadata files, complete source/artifact bindings
and all model process/container retirement are verified. Verification SHA
fe07e71c190999ab6cdb9dc6dbe350804ef666256f8b318b2ac787626351e125.
Installed Torch settings confirm the observed default native allocator.
Both supervisors are absent, all five owned model containers removed,
launchers125/0 reaped and original leases closed. Instrumented timing remains
unusable. Next: correct physical head-cache ownership and first-decode room
check placement, then refresh source-bound qualification. No `.157/.161/DS4/MTP/vision` action
or publication occurs. Full memory gate/eviction/shared buffers/physical banks/
transfers/converged batching and matched PP/TG remain open.

## Dynamic session and whole-request admission HOST checkpoint — 2026-10-06

The original-profile C17 bench now selects the dynamic pending-cycle/state,
storage graph and shared read-ahead session/execution. The additive generic
`lie_execution_admission` capability keeps execution ABI3 unchanged and has
no HTTP dependency. It receives the complete physical prompt/output request
once, after the first output credit begins dispatch and before any prompt
piece, graph or sparse I/O submission. Creation/no-credit/cancel-before-credit
perform no admission. Preparation remains inside generation/prefill timing.

The selected frozen depth6 C1 AR profile prepares min(physical limit,prompt+8),
then checks min(physical limit,position+8) before each one-row decode round.
Prompt chunks never grow separately. Rejected requests leave the accepted
frontier untouched; relocation failures retain owned work for checked drain/
close. Session/execution snapshots expose the actual cache status. Native
allocation/free can synchronize internally; no inference worker is added.

Fifteen focused CTests pass in each of gcc Debug, clang Release and gcc
ASan/UBSan/LSan with leak detection:45 executions. Dynamic-cycle construction
checks41 partial-failure boundaries per configuration. Session/pipeline tests
cover cancellation, failed read-ahead and cache failure. Whole-prompt8184 with
33-row pieces checks needed8192/8192/8193 and growth8192/8199, preserving
accepted banks/history. Three comparisons execute unchanged recipe-patched
original admit/_slot_for/_grow/_make_room method bodies with metadata-only
fixtures and agree on this sequence. This does not qualify global MemoryGate,
retained-prefix eviction, allocator fit, numerical inference or performance.

The [receipt](benchmarks/2026-10-06/read-ahead/dynamic-session-admission-host-qualified.json),
SHA04c1585247cb15748576c4ea70580b56892cdc4d823981e106df8ec1866b5881,
binds135 source/reference files,219 build artifacts,23 final raw records and33
preparation files. Initial compiler exit2 remains preserved; final commands
exit0 and all handles are reaped. No new remote SDK/GPU/model run occurs.

Next: fresh leased ARM64/SM121 SDK and unchanged-original/native GPU comparison
of these selected sources. The earlier128K/2090-field result remains fixed-
source evidence. Shared35/7/2083-row buffers, physical banks/transfers,
global memory gate/kept-prefix eviction/output clipping, converged batching
and matched uninstrumented PP/TG remain before full algorithm parity.

## Dynamic CUDA state and graph HOST checkpoint — 2026-10-06

The shared first-party C17 `lie_cache_pool` implements the default single-queue
native allocator's request/segment rounding, separate small/large pools, best
fit, prefix split, neighbor coalescing and idle segment release. Recoverable
OOM releases idle segments and retries once; CUDA OOM clears its last-error
state before retry. This follows independently fetched read-only PyTorch
9186a08b2c12b534aa935ca92e3f94834939c06a reference files and retained LICENSE;
Torch is not compiled or required by production C. Nondefault settings,
cross-stream records, capture/global allocator equivalence remain unqualified.

Additive dynamic state initializes min(256,physical limit), grows in8192-row
steps, preserves accepted position/history/banks and copies only the accepted
prefix. Real CUDA callbacks allocate/zero/copy on the state compute queue.
No per-layer explicit fence/event/wait/worker is added. Actual growth empties
idle pool segments; native free may implicitly synchronize. Plans admit a
conservative pool/relocation upper bound, not measured residency. Distinct
published capacity/version, source accounting, payload, allocated block and
reserved segment snapshots include honest failed-construction capacity0.
BF16 physically owns its two2-byte dummy scales per attention layer while
the existing numerical descriptor retains empty unused scale loans.

The additive graph keeps the fixed physical workspace limit but binds exact
actual cache loans and compact storage partials. Each decode packs capacity
after the current used integer prefix and queues it with that prefix, then
queues current pointers: exactly two uploads, no third transfer or step wait.
State holds retain all loans through actual completion or failed drain. The
existing fixed constructors/options/size layouts and selected bench are kept.

Twelve focused CTests pass in gcc Debug, clang Release and gcc ASan/UBSan/LSan
with leak detection:36 executions. Per configuration, the graph checks36
BF16/KV8 prefill/decode actual-extent cases through synthetic1M+7 bounds and58
injected failures; state checks33 creation/copy/OOM cases, full byte prefixes,
slack, preserved banks/history, refused growth while held and checked close.
Pool policy/OOM/retained failure tests pass; old session/PLE controls pass.
Final sources124, artifacts207 and raw files11 are bound by the
[HOST receipt](benchmarks/2026-10-06/read-ahead/dynamic-cache-state-graph-host-qualified.json),
SHA0a83832bc66a3a97571564ab651d60456ec33a2ec459b3781b01177c65dc8646.
Twenty preparation files preserve compiler failure2 (wrong fixture type),
corrected graph0 and test failure8 (incorrect expected relocation error),
with final corrected controls0. No remote build/GPU/weights/model run occurs.

Next: bind dynamic state to the original pending cycle and shared session/
execution, grow once for the complete prompt at admission (prompt+depth+2),
then check room before decode rounds. Per-chunk growth would change the source
algorithm. Refresh the source-bound SM121 SDK and original/native model witness
before timing. Global memory gate/kept-prefix eviction, shared35/7/2083-row
buffers, physical banks/transfers/batching and matched PP/TG remain open.

## Ordered cache ownership and original CUDA allocation witness — 2026-10-06

`lie_cache_storage_create_ordered` adds same-queue allocation/zero/copy/deferred
retirement while keeping the completion-fenced ABI1 constructor unchanged.
Capacity/version publish after complete submission; READY does not mean device
completion. No per-group fence/poll/wait/worker is added. Checked close drains
before and after queued retirement, preserving its handle on failure. Six
Debug/Release/ASan/UBSan/LSan HOST tests pass, with108 retained original byte/
order comparisons and72 new queued failure boundaries per configuration.

Dedicated `.158` `original-cache-cuda-r1`/capsule33d478da289f6057 completes0:
14 original KV8/BF16 byte-storage cases, initial256/growth8192/limit262151,
whole prefix/slack checks, shrink/same-size/no-op and actual allocator traces.
It imports unchanged upstream modules and performs no model forward. Python3.12
retires K,V,KS,VS; earlier CPython3.14 HOST controls remain their separate policy.
Torch uses its native caching allocator. Original `_grow` calls `empty_cache`
after actual growth; BF16 physical scalar scales add48 bytes for12 layers,
which original cache accounting excludes. Supervisor875308/start95294560 is
absent, owned container removed, launcher0 reaped and original lease closed;
reference STOP/configuration/free-GPU postflight passes.

The new C17 mode is HOST-qualified only and is not selected by actual CUDA
model state. Native allocator/memory gate/eviction, dynamic state/graph/session
publication, original shared buffers/banks/transfers/batching and fresh whole-
model/matched timing remain. [Receipt](benchmarks/2026-10-06/read-ahead/cache-storage-ordered-qualified.json)
b3a6b2d070168bb1d8001713a73538c35a14d7c658828ec9cbafdea07048a5c0.

## New selected prefill passes actual 128K original-model comparison — 2026-10-06

`native-qwen-prefill-model-r1`/capsule920f677490628c8a completes0: observer
build, trace/runtime controls and fresh native/original GPU arms all pass.
All2090 complete fields/2,829,270,416 bytes agree and retain the entire preceding
field manifest. All256 full-vocabulary logits/device samples/output IDs and
final pending state agree. All19200 prompt dispatch records,3060 sealed DEVICE
table checks and24 sampled decode numerical launch traces agree. The new
storage-prefill entry is actually selected; mapped PLE/read-ahead remain used.
The case is C1/prompt131072/output256/logical262144/chunk2048/KV8/IO16/MTP off.

An independent read-only leased verifier rehashes all4436 actual binary files,
256 device samples,46 metadata files, qualified source manifests and retained
artifacts. All five owned children/supervisors/containers are absent; model and
verifier SSH exits0 are retained and the original lease closes. Reference STOP/
configuration and free-GPU postflight pass. Native/original GPU peaks are73/76C,
with minimum firmware margins13/11C and zero violations. No tuning occurs.

[Receipt](benchmarks/2026-10-06/read-ahead/qwen-prefill-model-qualified.json)
722a2d55d988977b008fc82ef6823cefab252f1cabfc76f94472e28c185325c9
binds source, SDK, complete fields, independent verification and raw records.
Instrumented timing remains unusable. This closes the stated selected-prefill
C1/KV8 model case, not dynamic allocation/memory gate/shared buffers/transfers/
converged batching, broader GPU fault/shape qualification or whole algorithm/
performance. No `.157/.161/DS4/MTP/vision` action or publication occurs.
[Coverage and remaining gates](CUDA-QWEN-PATH.md#current-selected-prefill-model-qualified).

## Selected prefill SM121 SDK compiled; fresh 128K model witness active — 2026-10-06

Dedicated `.158` attempt `native-qwen-prefill-build-r2` completes0. The current
581-file source manifest is61397d63da84bdf0f123c4d56b40ca44db8866280afd24a145f4ead43093d862.
Sixteen C17 units and four CUDA units compile; the actual bench links. Thirteen
archives change, one generic cache archive is added and74 archives stay
identical;89 candidate artifacts are bound. Twenty-eight Release plus28
ASan/UBSan/LSan ARM64 controls passed in R1 on identical source bytes and are
checked by exact configuration/log/result identity, without repeating them.

R1's SDK exit1/controller125 is retained: the builder incorrectly required
`--fmad=false` on original control/QSA targets. R2 pins each actual numerical
flags file and preserves the original flags. The failed source capsule and
offline receipt preparation failure1 remain intact. Both SDK supervisors are
absent, owned containers removed, source/artifacts/reference STOP/config/free
GPU postflight passes, and their leases close. No GPU device or model forward
was exposed by these build arms.

[Receipt](benchmarks/2026-10-06/read-ahead/qwen-prefill-sdk-qualified.json)
aa4941ef96342b3533210d0e7d4fef157f101e63bd93fb70157a531d75e45915
binds30 raw records. A separate fresh admitted campaign,
`native-qwen-prefill-model-r1`/capsule920f677490628c8a, is active at C1/128K,
output256, logical256K, KV8, IO16 and MTP off. Observer/trace/runtime controls
pass; actual native/original fields and numerical/model outcome are pending.
Diagnostic timings cannot establish performance. Dynamic state, allocator/
memory gate/shared buffers/transfers/batching and whole algorithm/performance
acceptance remain. No `.157/.161/DS4/MTP/vision` action or publication occurs.
[Current evidence](CUDA-QWEN-PATH.md).

## Original-profile graph selects storage prefill in C17 — 2026-10-06

The real C17 graph now selects the storage-bound prefill layer for original
prompt mode; decode keeps its existing multi entry and legacy mode keeps its
entry. Short prompts also bind tile control, compact partials and empty scores
under the fixed QSA threshold. Input/projection/HC/MoE/pending metadata remain
connected. Arena planning retains the maximum of original and legacy layouts,
so this is no whole shared-buffer/allocation parity claim. No wait, upload or
worker is added to prefill begin/step; actual state still allocates final cache.

Nine focused suites pass in GCC Debug, Clang Release and ASan/UBSan/LSan:
27 executions. Each configuration passes 78 selected prefill graph geometries
(BF16/KV8, rows 1/17/33/257/513, short extent128 plus8192/256K/1M, reserve0/7/16)
and 28 acquisition/consumer/seal failures with checked owned retirement.
Retained 144 multi-graph cases, block/layer controls and cache-loan/pending
lifetimes pass. These are real C17 graph/contracts with fake resident weights/
cache/runtime, not numerical model inference. R1's hard-coded count114 was
incorrect; final R2 uses the actual78 counter and preserves earlier records.

Receipt8f476e3e6201defdc430f5d5178f5311b4f32417e02bdb3ea3a252a664b62986
binds97 direct files,48 artifacts/build records,11 final raw records and18
preparatory records. New CUDA dispatch is uncompiled; actual model state/growth,
sealed capacities, allocator/memory gate/shared buffers/transfers/batching and
fresh model/matched timing gates remain. No remote/GPU action or reservation
occurs. [Current selection scope](CACHE-STORAGE.md#original-profile-model-graph-selection).

## Original text prefill storage flow HOST-qualified — 2026-10-06

Actual cache extents now reach an additive C17 prefill block and deferred
HC/MoE layer. Input projection/preparation, whole-piece pooling, original
256-row scoring/selection/attention windows, gate and BF16 output projection
retain original order. Scores use the fixed extent; partials use compact NCH.
At fixed extents at most 2048, original numerical score/select calls are absent.
No allocation, upload, worker, wait or accepted frontier is introduced.

Eleven focused suites pass in GCC Debug, Clang Release and ASan/UBSan/LSan:
33 executions. Each configuration exercises 244 block and 244 layer geometries,
9,912/22,576 injected submission errors and 840 layer scenarios. All 2,076
unchanged-original structural comparisons pass, including retained multi/QSA
controls. Original scratch still owns 256 rows; the oracle compares used
prefixes, not complete allocator/layout equality. Seventeen legacy CUDA bodies
and five legacy runtimes remain identical. New scalar compact/grouped CUDA
dispatch is uncompiled and has no numerical/model qualification.

Receipt 4eacd07c690e30584a0d7c6f78664e74d8225d595511124f2731233a5a4be585
binds 76 direct files, 57 artifacts/build records, 71 final raw files and 27
preparation records. Failures retain actual exits: preparation build 2,
fixture connection failures 8, runner inventory failure 1 and descriptor-array
bounds failure 8 caught by UBSan. The array now accommodates the extra HOST
owner; leak detection remains enabled. No remote/GPU action or reservation
occurs. Next: select the new prefill in the original-profile model, then actual
dynamic state, original allocator/memory gate/shared buffers/transfers/batching
and fresh numerical/model/matched timing gates. [Exact scope](CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

## Dynamic multi block/deferred layer HOST-qualified — 2026-10-06

Additive C17 storage binding now reaches input/output projection, multi
attention, gate, deferred HC and MoE in original stage order. Numeric
descriptors are derived from the enclosing block. Current cache/capacity/
position/table loans remain immutable while the previous branch is consumed;
only its released numerical scratch may be reused. Pending HOST output is
disjoint and stays unchanged on every refusal or failure. No allocation,
upload, worker, wait, accepted frontier or existing layout/entry changes.

Eight focused suites in Debug/Release/ASanUBSanLSan pass:24 executions.
Each configuration covers240 geometries, both KV formats,1/3 streams,
capacity rotations, summed/FP32 partial projections and both MoE modes,
with8347 injected submission failures. Whole-layer outer-loan and prior-branch
aliases plus pending metadata/DEVICE overlaps are refused before submission.
Thirty new enclosing-builder comparisons per configuration execute unchanged
original Step/layer/State/AttnScratch bodies; retained multi30/QSA144 matrices
also pass,612 original comparisons total. Eleven CUDA bodies and three legacy
runtime sources remain unchanged. No new CUDA guard/model execution is proved.

Receipt78bab3e7a730ccf1757b951fb69982ef93cb2ed823387c8eb0ed5ee10cb7ddfe
binds47 direct files,36 artifacts/build records and47 final raw files. The
preparation fixture pointer-type build failure2 and corrected controls0 are
retained separately. No remote/GPU action or reservation occurs. Original
prefill capacity binding, dynamic state/graph/session and stream-ordered
allocator/memory-gate/shared-buffer/transfer/batching/model/performance gates
remain. [Contract and source-bound receipt](CACHE-STORAGE.md).

## Per-stream cache/workspace multi composition HOST-qualified — 2026-10-06

The additive C17 multi storage binding validates exact per-stream cache loans
and sealed HOST/DEVICE capacities without changing existing layouts/entries.
Composition retains prep, pooling, sparse-stream score/select and chunks/merge
order. Scores keep the original fixed stride; partial buffers use original
compact NCH. Scores remain empty when the fixed extent is at most2048.
The owner adds no allocation, upload, worker, wait or accepted frontier.

Five focused suites pass in each Debug/Release/ASanUBSanLSan configuration:
15 executions. Thirty mixed-capacity cases per configuration reproduce
unchanged original Step/layer/State/AttnScratch tables and views; the144-case
QSA matrix also passes. Total original comparisons522. Every submission error
stops immediately; bounds, duplicate loans, HOST/DEVICE aliases and metadata
immutability are checked. Eleven retained CUDA bodies are SHA-identical to
6d9544b. New integer capacity checks precede cache access in CUDA source, but
their compilation, DEVICE behavior and model selection remain unqualified.

Receipt579379188f3baf8031ec05cbb16bc7601a142eb5c7164f0622d16eb1adb4c1b1
binds25 direct files,27 artifacts/build records and35 final raw files;39
preparatory/provisional records remain separate. No GPU/remote action occurs.
Next are enclosing block/deferred-layer and prefill bindings, then actual
dynamic state/graph/session, original stream-ordered retirement/memory gate,
shared buffers/transfers/batching and fresh whole-model/performance acceptance.
[Contract and source-bound receipt](CACHE-STORAGE.md).

## QSA primitive cache/workspace split HOST-qualified — 2026-10-06

Additive QSA storage entries separate actual key/pool/rotary allocations from
fixed score-column stride while preserving existing public layouts and legacy
entry behavior. Pool-only, rows-only and combined enqueue wrappers retain
original launch/status order; the numerical source body is SHA-identical to
a8fbe3d. CUDA wrapper compilation and model selection remain pending.

12 focused Debug/Release/ASanUBSanLSan CTest executions and432 unchanged-
original shape/launch comparisons pass. Native144-case matrices cover actual
storage17..1048583, fixed extents8199..1048583, rows1/33/257/513 and existing
rotary span modes; short loans, bounds, unchanged output and guard overlap
checks pass. The oracle uses shape-only tensors and recorded GPU calls, with
no CPU model forward or vision/GPU/memory-fit/performance qualification.

The strict split must now reach multi/block/layer contracts, each stream's
DEVICE bounds, dynamic state/graph/session and original allocator/memory gate.
Shared buffers, transfers, converged batching and fresh whole-model/performance
gates remain. No remote/GPU action or reservation occurs.
[Contract and source/artifact-bound receipt](CACHE-STORAGE.md).

## Dynamic cache byte owner HOST-qualified — 2026-10-06

The new model/backend-independent C17 cache-storage owner is linked by shared
core. It preserves original cache initialization group order, per-layer
zero/copy/retirement,256-row/8192-step caller policy, explicit shrink/same-size
versioning and partial-pool prefixes. Published geometry waits for completion;
holds, poison/drain and retryable failed retirement protect actual byte loans.
No worker, HTTP dependency or numerical CPU forward is introduced.

Six focused Debug/Release/ASanUBSanLSan CTest executions and108 unchanged-
original HOST comparisons pass, totaling1,052,040,504 complete cache bytes.
Each configuration passes96 injected initialization/resize faults plus drain/
free/cancel/thread/hold controls. Leak detection stays enabled. The Python3.14
HOST retirement order is explicit test policy, not GPU allocator qualification.
All preparation/oracle failures retain actual exits under persistent evidence.

No CUDA model state selects this owner yet. Actual cache extent must be split
from fixed QSA/chunk workspace stride before integration; current inference
still allocates the final admitted extent. CUDA events/allocator behavior,
original memory gate, shared buffers, transfers, converged batching and fresh
whole-model/performance acceptance remain open. No remote/GPU action or lease
occurs. [Contract and source/artifact-bound receipt](CACHE-STORAGE.md).

## Fresh mapped-PLE/reserve C1/128K model witness qualified — 2026-10-06

`native-qwen-path-model-r2`/capsule`b6e33f9b79302576` finishes0 after fresh
native/original GPU runs; all five arms and actual SSH launcher exit0. All2090
complete fields/2,829,270,416 bytes match. Their entire field inventory is also
byte-identical to the preceding2090-field qualification, including all1944
earlier fields. All256 full-vocab logits/device samples/output IDs and final
pending metadata agree.19200 complete prefill dispatch records,3060 sealed
DEVICE table checks and24 actual numerical launch traces pass unchanged.

Current native reserve7/admitted physical limit262151/QSA stride65538 and mapped
original-per-file-balanced gather are selected. Read-ahead reports63 forecast
hits/256 direct misses;16 gather workers actually start, with one future and
one direct I/O worker. These counts do not prove a reactive throughput gain.
Original buffers/allocations remain intact. Supervisor649670/start93922708 is
missing, owned containers removed, all postflight checks pass and the `.158`
lease is released.46 local raw metadata/log files are SHA-verified. Native/
original GPU peaks74/76C, minimum margins11/11C, no policy violations or tuning.
R1's diagnostic90/controller125 and omitted private dump directory remain
retained; the correction preserves every assertion and numerical call.

Receipt SHA256b37655cd9fdc006ca571be61ff16a3a6c6044298bb6877ea2e931bc1e9b12295.
Whole algorithm/performance acceptance remains false. Dynamic cache startup/
growth, shared35/7/2083-row buffers, physical bank layout, complete transfer
placement, converged batching, wider shapes/failures and matched uninstrumented
timing remain before completion. [Exact scope and source-bound receipts](CUDA-QWEN-PATH.md).

## Mapped PLE/reserved-cache ARM64 SDK qualified — 2026-10-06

Source checkpoint4fdec70 is integrated in a new persistent `.158` SDK under
fresh EX|NB lease device66306/inode35395086. All20 ARM64 Release and20 ASan/
UBSan/LSan HOST controls pass, leak detection enabled.23 current C17 units
compile, including the actual bench object;14 archives change, five are added,
68 stay identical and retained numerical members are checked unchanged.
No numerical CUDA unit is recompiled. All88 candidate artifacts and the557-file
source manifest are SHA-bound. All three build arms/actual launcher exit0;
supervisor590442/start93778314 is missing, owned containers removed, and all
source/artifact/reference STOP/configuration/free-GPU postflight checks pass.
Seventeen local raw files are verified; the SDK lease is released.

This build exposes no GPU device and runs no model arithmetic. A fresh native/
original128K diagnostic campaign follows; R1 native diagnostic90/controller125
is retained for an omitted private capture directory. Original numerical sources
and qualified predecessors are untouched. Whole algorithm and performance gates
remain active. [Exact scope, SDK receipt and model coverage](CUDA-QWEN-PATH.md).

## Original physical cache reserve integrated and HOST-qualified — 2026-10-06

The shared C17 cache-extent planner now separates logical token capacity from
physical reserve. Additive state/cycle/multi-graph/session/execution APIs carry
it through plans, budgets, cache loans, tables and numerical strides without
changing existing public layouts, ABI3 or shared reactive completion. Old
constructors use reserve0; the frozen original-cycle bench explicitly selects7.
At256K it reports262151 physical positions/QSA stride65538 while retaining the
262144-token logical limit. Plan JSON labels all three geometry fields.

60 focused CTest executions pass DebugGCC/ReleaseClang/ASanUBSanLSan.486
unchanged-original comparisons pass:432 new metadata cases plus54 retained
future/staging/gather controls. Actual C owner/stub tests cover graph dimensions
through1M/reserve16, both cache dtypes and prefill/decode; padding and physical
mismatch refuse before holds/table mutation. Original depth/geometry/scratch/
state shape bodies remain source-bound and unchanged. Offline receipt assembly
exit1 is retained; its corrected receipt exits0. No CPU fixture is model inference.

Final source/artifact-bound receipt binds86 sources,60 binaries and59 raw files.
Fresh ARM64/SM121/current-model GPU evidence remains required. Native cache still
allocates its final admitted extent; original256-row startup/8192-step growth,
shared35/7/2083-row scratch, full storage/transfer/batching and comparative timing
remain open. No remote/GPU action, lease/reservation, model mutation, tuning or
publication occurs. [Contract and receipt](CACHE-EXTENT.md).

## Original mapped PLE gather integrated and HOST-qualified — 2026-10-06

The original-cycle inference pipeline now selects generic C17 read-only file
maps and duplicate-preserving per-file row gathering. Actual destination order,
balanced512-derived pieces and words/scales/biases gather-then-scatter follow
the frozen HostTable algorithm. Every threaded gather dispatches all jobs once;
the shared lazy pool now admits planned batches larger than64 without additional
barriers. Map/row-copy/pool policy remains shared core; PLE owns global-row and
verified-hash binding. Borrowed views persist through real I/O, consumer and
worker retirement; partial creation/failed unmap retain checked handles.

33 focused CTest executions pass GCC Debug, Clang Release and
ASan/UBSan/LeakSanitizer.54 unchanged-original comparisons pass, including24
new complete gather byte/job cases. They cover1..40961 selected rows,
1/4/16 workers, repeated rows, same-file shards, uneven pieces and78 jobs in
one submission. Two-caller pools also pass64/257 item cases. Mapping tests
cover read-only flags/no eager pread, offsets, bounds, foreign close, ordinary
mutation and failed cleanup. The preceding staging/history/generation controls
remain green. Preparation CTest8/build2 and offline receipt1 are retained;
corrected source-bound runs finish0 with leak detection enabled.

Bench reports mapped virtual address bytes separately from owned heap/resident
RAM; selected-row source bytes include duplicates. Existing execution ABI3 and
accepted-history contracts remain. Fixed allocation/typed mapping choices,
transfer placement, cache reserve/stride, broader batching and fresh
ARM64/SM121/model witness remain gates. No new GPU/performance claim follows.
No remote action, lease, model mutation, service activation, tuning, publication
or .157/.161/DS4/MTP/vision action occurs. [Contract and receipt](ROW-GATHER.md).

## PLE shared lazy gather pools and original pinned-copy audit — 2026-10-05

New model/platform/client-independent MIT C17 `lie_io_pool`, linked by the
shared core, supplies two I/O dispatch callers with one lazy worker ceiling.
Each PLE table now has a single-worker future queue and a lazy gather pool
shared by current and future reads. Small selected-row gathers (<1024) and W1
stay inline on their I/O worker. Original-flow bench uses one separate direct
worker, keeping I/O off the inference creator, and reports future/direct/lazy
maximum/actually-started counts and planned stack/heap bytes separately.

24 focused CTest executions pass Debug/Release/ASan/UBSan/LeakSanitizer.
1/4/16-worker two-caller controls establish the shared limit, lazy startup,
no creator copy, ordered error, reuse, partial startup and failed-join retirement.
30 unchanged-original comparisons pass:9 keyed futures,6 next-piece forecasts
and15 complete raw-to-pinned boundaries from five prompt/decode windows.
The original `stage_ple_rows` also copies gathered raw arrays into pinned HOST
buffers. The preceding claim that this is automatically an extra native step
was incorrect; old receipts remain immutable. Torch/device copies in this
oracle are explicitly recorded byte boundaries, with no CPU model forward.

The source audit exposes the remaining actual gather discrepancy: original
per-file destination grouping, repeated-row copying and balanced512-row-derived
parts versus native heap sorting, adjacent-row coalescing and component jobs in
a1 MiB read window. That selected gather algorithm, full transfer placement,
physical allocations and batching still require alignment. No GPU/performance
acceptance follows from worker topology or equal staging bytes. Preparation
build2 (obsolete usleep declaration) and audit1 (ambiguous line marker) remain
retained; corrected source-bound controls pass. No remote action, GPU lease/run,
model-file mutation, publication or other model fork action occurs.
[Contract, qualified receipt and source audit](READ-AHEAD.md).

## Model-wide PLE next-piece pipeline HOST-qualified — 2026-10-05

The original-cycle CUDA bench now uses the shared C17 keyed-future core with
model-wide per-table buffers/queues and actual next prompt pieces supplied by
an additive generation capability. Exact predictive history derives from
accepted raw history plus current input; prefetch precedes current staging.
A common borrowed wake receives direct/future completion and worker retirement,
and the outer reactor drains it before all interested generators. Existing
execution ABI3, GPU stream/events, demand and accepted-state contracts remain.

Seven focused CTests pass in GCC Debug, Clang Release and ASan/UBSan/LSan:
21 executions.15 comparisons execute unchanged original HOST bodies:9 keyed
read-ahead cases and6 actual current/next-piece forecasts. Synthetic sparse
bytes match ordinary gathers; a blocked future allows current progress,
while cancellation and deferred failed reads preserve position7/no output.
Budget/pressure/consumer refusals and common notice/partial rollback controls
pass. The fake CUDA boundary provides no model forward or numerical evidence.
Preparation failures retain actual build2 for indentation, omitted calloc
wrapper and an incorrect target name; corrected controls pass. Leak detection
stays enabled outside the already diagnosed ptrace sandbox.

Planning charges per-model raw/scratch/key storage, future queues and explicit
worker stacks once, separately from direct workers and per-session pinned
staging. Fixed native pools/shared direct helpers and the extra raw-to-pinned
copy differ from the original and remain algorithm/memory acceptance gates.
No remote action, GPU reservation/run or model-file mutation occurs.
A fresh ARM64/SM121 build and actual-model comparison are next;
whole-engine/batching/performance parity remains open. MTP/vision stay with
their separate fork. [Contract and source-bound receipt](READ-AHEAD.md).

## Shared read-ahead ownership HOST-qualified — 2026-10-05

New model/platform/client-independent MIT C17 owner provides exact byte-key
futures, duplicate suppression without insertion refresh, depth2 oldest-key
eviction without cancellation, pop-once consumption and deferred reader errors.
Detached jobs and consumer buffers retain physical slots through real I/O and
explicit release. Split caller-owned future/direct queues preserve an ordinary
miss's progress while an unrelated future is blocked. No owner thread, per-call
allocation, GPU/HTTP operation or accepted-history publication is introduced.

Six focused CTest executions pass in GCC Debug, Clang Release and
ASan/UBSan/LSan. Nine comparisons against unchanged original ReadAhead/_key
bodies match actual reader call keys and outputs. First sanitizer CTest8 is
preserved for unsupported sandbox ptrace; identical sources pass outside it
with leak detection enabled. All31 raw log/metadata hashes and source identities
are retained. No remote connection/build/run or GPU reservation occurs.

This qualifies shared ownership semantics only. Model-table buffer/reader
binding, exact future/direct thread and memory budgets, next-piece predictive
history, session/generation readiness integration and a fresh actual-model GPU
witness remain next. Whole-engine algorithm/performance acceptance remains
open. [Contract, original algorithm and receipt](READ-AHEAD.md).

## Selected multi actual C1 model witness qualified — 2026-10-05

Dedicated `native-qwen-multi-graph-model-r6`, capsule`a15a98ac0040ec92`,
finishes0/all five records on `.158`. At physical prompt131072/output256,
KV8/chunk2048/IO16/noMTP/concurrency1, all2090 complete fields match:
2,829,270,416 bytes, all1944 preceding values plus144 multi numerical fields
and two actual I32 row tables. All256 full-vocabulary logits, device samples,
output IDs and final pending metadata agree. All19200 prompt dispatch records
and24 actual first/final-round attention launch traces agree in numerical
stage order/grid/block. Both paths check current DEVICE tables at all3060
attention decode entries. No capture/replay, stream reassignment or duplicate
numerical execution is introduced by this diagnostic.

The native witness is explicitly reused from retired R5: actual native exit0,
unchanged C17 diagnostics and compiled SDK, exact executable SHA and2353
retained file hashes, mounted read-only and reverified. R6 runs the original
model and does not rerun native; its newly compiled native capture binary is
unused and recorded separately. These instrumented runs admit no throughput.
R1–R5 diagnostic failures retain actual exits and successful postflight.
R5 original1 was caused by a mistaken observer depth5 assumption: actual
original slots5/depth6 reserve seven physical slots, yielding262151 cache
slots, score stride65538 and35 buffer rows. Native capacity262144/stride65536
and conservative maximum-row scratch remain different.

The source-bound SDK passes nine ARM64 Release and nine ASan/UBSan/LSan
controls; nine C17 units change eight archives,74 others remain identical,
and no numerical/CUDA unit is recompiled. R6 supervisor503767/start92689770
is absent, actual launcher reaped0, same-inode lease released and source/
artifact/reference STOP/configuration/free-GPU postflight passes. Offline
review verifies35 R6 metadata files,33 native R5 metadata files and12 current
capsule sources. [Model receipt, all fields and traces](CUDA-QWEN-MULTI-GRAPH.md).

This closes the stated C1 selected-model numerical/dispatch gate. Whole-engine
algorithm parity, PLE next-piece read-ahead, physical stride/reserve/memory
parity, broader batching, dynamic cache growth, whole-model graph ownership,
wider stage/shape reviews and matched uninstrumented performance remain open.
Production backend/client integration is not qualified by this bench witness.
MTP/vision stay with their separate fork.

## Original multi graph/session selection HOST-qualified — 2026-10-05

Original-cycle sessions now admit the new graph's pinned staging/DEVICE tables
and select full-current-row multi decode. A C17 model adapter maps current
attention cache loans and separate layer ordinals into the shared original
table packing. Begin performs no GPU work; first step queues two exact prefixes
before embedding on the existing borrowed stream. Fixed descriptors/staging
remain immutable until READY retirement or checked failure drain. Reuse reads
fresh/moved cache loans. No begin/step allocation, wait, worker/stream, HTTP or
accepted-state publication is introduced. Prefill/legacy selection is retained.

Seven focused CTests pass each in GCC Debug, Clang Release and ASan/UBSan/LSan.
Sixteen BF16/KV8 PP/decode cases at1/33/257/513 rows/two attention layers check
exact async bytes, no implicit completion and current/moved loans. Thirty-two
multi failure controls include partial-copy/failure-drain/free retention.
Existing78 graph cases/12 logits refusals and54 session windows still pass.
Two preparation failures remain with actual exit2: GCC fixture indentation
and Clang unused completion counter; the latter's Debug7/7 passed.

No remote connection, lease/build/run or new numerical source/artifact change
occurs. Model selection is implemented and HOST-qualified; source-bound SM121
linking and complete128K GPU/model/dispatch/intermediate comparison remain next.
Maximum-row decode admission is conservative versus separate original
workspaces; memory/performance parity is not claimed. PLE next-piece read-ahead,
broader batching, cache growth, whole-model graphs and wider reviews remain open.
[Contract and immutable receipts](CUDA-QWEN-MULTI-GRAPH.md).

## Multi attention block/deferred-layer composition — 2026-10-05

New immutable C17 binding and additive APIs compose the qualified multi
numerical entry with input/output projection, gate, HC and deferred MoE.
Existing public layouts and old entry points are unchanged. Tables, HOST
metadata, all positions and caches are checked against the entire layer before
submission. A preceding deferred branch can share later working scratch, but
cannot alias retained tables/positions/caches. New pending output is written
only after the final successful submission; failure retains every loan.
No allocation, wait, thread/stream, HTTP, upload or commit is introduced.

Four focused HOST tests pass GCC Debug, Clang Release and ASan/UBSan/LSan.
Fixtures cover both cache types, one/three streams, two layers, capacities128
through1M, dense/sparse ends, BF16/FP32-slice projections, both MoE modes and
all stopping/alias boundaries. Earlier preparation failures remain retained:
one macro compilation error and assertions with incorrect fixture assumptions
about decode prompt qualification, unused small-plan histogram storage and
prior branches already overlapping the upstream guard. No numerical source or
qualified GPU archive is changed in this checkpoint.

This is HOST contract/composition evidence. The actual graph still needs an
async retained/pinned/sealed table owner, model selection, SDK linking and the
complete128K model witness. Wider algorithm/performance gates remain open.
No remote lease, GPU/model run, service activation or other-host action occurs.
[Contract and source-bound receipts](CUDA-ATTN-MULTI.md).

## Original multi attention arithmetic and dispatch qualified — 2026-10-05

native-attn-multi-equal-input-r5/capsule8329931bca5e5496 finishes0/all8 arms on
`.158`: one-unit numerical delta/facade build, ordinary/fault controls and
memcheck/initcheck/racecheck/synccheck. Thirteen ordinary cases match248 whole
fields/2,607,220,968 bytes per phase, before and after two graph replays. Actual
numerical order/grid/block also agrees. BF16/KV8,1..5 partial strides,1/2/3
streams, dense/sparse mixed rows, partial blocks/long selector and synthetic1M
KV8 are included. Each fault/CUDA-tool mode passes two cases/56 whole fields,
including unchanged numerical candidates on upstream refusal and exact recovery.
All CUDA tool summaries are clean.

A real BF16 mismatch was retained: the current original compiler uses kWidth2,
while the earlier native chunk used kWidth4. The multi path now uses the exact
current original BF16/KV8 orders. One archive changes;81 stay identical. A private
C/ctypes facade links actual candidate numerical archives, with no numerical
recompilation. Twelve compiled C layouts/all141 offsets agree. Four focused
contracts pass GCC Debug/Clang Release/ASanUBSanLSan. Upstream and every failed
capsule/receipt remain untouched.

Supervisor322512/start91727182 is absent, launcher reaped0, lease/pre/postflight,
source/artifact/reference STOP/configuration/free-GPU preservation pass. The
selected model entry still needs retained/sealed tables and graph/session wiring,
then its complete128K witness. PLE read-ahead/wider algorithm gates and
performance remain open. Shared reactive ownership is preserved; no inference
worker, stream, HTTP dependency, wait or commit is introduced.
[Complete scope and receipts](CUDA-ATTN-MULTI.md).
## Original multi attention candidate compiles on SM121 — 2026-10-05

The new C17 composition validates whole cohorts before prep/pool/table-routed
chunks/merge and sparse streams' own QSA windows. The merge now uses the original
two-KV-head/four-warp geometry. Shared reactive ownership is preserved; no
allocation, worker, HTTP, wait or commit is introduced. Existing single-state
entries remain. Four HOST contracts pass Debug/Release/ASanUBSanLSan; failed
warning and position/HOST-alias preparations stay retained.

Dedicated native-attn-multi-build-r1/capsulebb09e90a4ef901ff passes all3 arms:
four ARM64 Release/four sanitizer contracts and six-unit SM121 SDK delta.
Three numerical archives change,76 remain identical; three new C17 archives
hold generic tables, contracts and composition. Supervisor284621/start91431857
retired, launcher reaped0; all lease/source/artifact/reference STOP/free-GPU
checks pass. No GPU operator/model run occurs in this build. Equal-input
original multi GPU controls, CUDA fault/replay and model selection still precede
algorithm/performance acceptance. [Exact scope and receipts](CUDA-ATTN-MULTI.md).

## Original decode table metadata restored in shared core — 2026-10-05

New generic C17 `lie_row_tables`, linked by `lie_core`, reproduces the original
row/stream/first/count and layer/field/stream pointer layouts. Current opaque
cache loans are read each step, including moves; there is no allocation,
numerical/device read, worker, HTTP, wait or publication change. Lifetime and
completion remain with the shared reactive owner.

Each GCC/Clang unchanged-original Step control passes280 HOST cases/776 whole
fields/1,135,208 bytes. Debug, Release and ASan/UBSan/LSan CTest passes exact
layout, current loans, bounds, all alias classes, suffix/refusal preservation.
Ordinary/MTP/optional image metadata do not qualify MTP/vision inference.
Four multi GPU dispatches, sparse per-stream QSA, actual model wiring and
whole-path algorithm/performance gates remain open. Source review also records
the original multi merge grid/warp geometry that must be restored.
[Contract, source-bound receipts and reproduction](ROW-TABLES.md).

## Complete original prompt pool/window dispatch verified — 2026-10-05

Runtime checkpoint1f4cbe1 passes actual native-qsa-pool-model-r1, all three arms0.
All19200 prefill dispatch records/499578 bytes are identical to unchanged
TensorFold:768 whole-piece pools and6144 windows each of scores/select/attention,
same order, actual positions, rows and context ends at all64 pieces/12 layers.
All1944 numerical fields/2,825,683,824 bytes remain exactly equal to original
and their preceding values. All256 complete logits/device samples/IDs and final
pending metadata agree at128K/256/C1/KV8/no MTP. Original warm state and shared
reactive ownership remain; capture waits exclude throughput.

Supervisor247090/start91069669 is absent, launcher reaped0; all postflight
source/artifact/reference STOP/configuration/free-GPU checks pass. Peaks75/75C,
firmware margins11/11C, no violations/tuning. This addresses prompt pooling and
window launch bounds for the stated fixture. Decode attention tables, PLE
read-ahead, wider stage/shape reviews and whole algorithm/performance gates
remain open. [Complete evidence and remaining work](ALGORITHM-PARITY.md).

## Original prompt pool/window stages restored; GPU operators pass — 2026-10-05

The C17 tiled attention composition now pools a whole piece once and launches
score/select/attention only to each window's end. New separate pool/rows entries
reuse the ABI and caller stream; pool needs no piece-sized score/query storage.
Its fault status stays immutable across windows. Sticky row faults and shared
reactive span/completion ownership remain; no worker/stream/allocation/wait is
added. Two focused contracts pass Debug/Release/ASanUBSanLSan.

Private native-qsa-pool-window-r1/capsule608cf19e1e9cd57b finishes0/all 17 arms.
ARM64 Release/sanitizer contracts pass; SDK rebuilds three units/archives and
preserves76 other archives. Ordinary/host-sanitized/four-CUDA-tool controls pass
40 complete QSA and36 complete attention cases, including split windows,
retained fault status, graph replay and synthetic1M bounds. Current original
scores stay exact; historical MIT pool is explicitly a supplementary control.
Supervisor233989/start91021083 retired, launcher reaped0, all postflight checks
pass. The subsequent actual-model campaign checks1944 fields and19200 dispatch
records and succeeds as recorded above. No throughput or whole-path algorithm acceptance.
[Complete scope and evidence](ALGORITHM-PARITY.md).

## Restored long QSA integrated and verified in the model — 2026-10-05

Runtime checkpoint2df8c5b passes the private complete SDK/model integration.
The SDK rebuilds one selector unit/archive, preserves78 other archives and
passes two ARM64 contracts in Release and ASan/UBSan/LSan. Build arms all0.
Actual native-qsa-selector-model-r1/capsulef8dc65fc5ca44605 passes all three
arms0 and compares1944 complete fields/2,825,683,824 bytes exactly. All1848
preceding fields remain unchanged;96 new fields cover QSA scores/IDs/counts/
sparse flags in first/final decode at all12 attention layers. Every3060 decode
selection uses original TB8192/16warps,6144 prefill selections are observed.
All256 full logits/device samples/IDs and pending metadata agree at physical
prompt131072/output256/cap262144/chunk2048/KV8/C1/I/O16/no MTP.

Supervisor223754/start90881295 is absent, launcher reaped0; source/artifact,
reference STOP/configuration and free-GPU postflight pass. Peaks73/75C, firmware
margins11/11C, no violations/tuning. Captures exclude throughput. Prompt pool/
window-bound differences remain explicit; whole-path algorithm, attention
tables, PLE read-ahead, wider stages/shapes and model GPU fault/replay remain
open. [Complete source-bound evidence](ALGORITHM-PARITY.md).

## Original long-QSA tile/warp/listing policy qualified — 2026-10-05

The long selector now matches frozen v0.6.1 dispatch: TB4096/8warps at rows>=64,
TB8192/16warps below, four byte-radix passes, tile-wide ordered prefix listing
and early stop at TOP. C ABI/stream/guard and shared reactive ownership stay.

Private `.158` native-qsa-selector-r1/capsule6eabe3818252c95b finishes0/all ten
arms. Thirty equal-input controls against the unchanged original `_launch_select`
match complete IDs/counts/sparse output at short/long threshold,63/64/65 rows,
and256 rows at synthetic1M. Release/ASan small/long and all four CUDA sanitizers
pass64 complete C fixture cases with faults, chunk invariance and graph replay.
Host two contracts pass in Debug/Release/ASanUBSanLSan. The sandbox LSan ptrace
refusal exit8 is retained; leak-enabled unsandboxed retry passes0.

Supervisor214909/start90792811 is absent; launcher reaped0; sources/artifacts,
reference STOP/configuration and free-GPU postflight pass. No full model weights,
throughput, original service activation, tuning or other-machine action occurs.
The operator discrepancy is addressed. Integrated SDK/model qualification,
prompt pooling/window bounds, attention tables, PLE reads and wider reviews
remain open. [All controls and source binding](ALGORITHM-PARITY.md).

## Original output-slice/HC boundary and actual model verified — 2026-10-05

Runtime checkpoint32a5209 passes the private `.158` actual-model campaign
native-output-slices-model-r1/capsule738907f6c66b292c. Observer-build/native/
original arms all exit0. All1848 fields/2,822,338,080 bytes match the unchanged
original, including864 added boundary fields for every48 layers in first/final
decode rounds; all12240 producer/consumer bindings are checked. All984 prior
fields retain exactly their earlier values, including complete logits, pending
state and output IDs. All256 actual device samples match with status0.

Physical prompt131072/output256, cap262144/chunk2048/KV8/C1/I/O16/no MTP.
The candidate restores the original eight FP32 QMM slices and HC reduction/
rounding handoff in linear and attention layers. Existing shared C17 reactive
ownership remains. New captures have diagnostic waits and provide no throughput
claim. Algorithm parity of the full path, attention tables, QSA pool/launch/
selector policy, next-piece PLE reads and wider stage reviews remain open.

Supervisor176896/start90675677 is absent; launcher reaped0, all postflight
source/artifact/reference STOP/configuration/free-GPU checks pass. GPU peaks
74/75C, minimum firmware margins11/10C, no violations or hardware tuning.
[All fields and scope](ALGORITHM-PARITY.md),
[terminal receipt](benchmarks/2026-10-05/model-cycle/output-slices-qualified.json).

## Output QMM slices restored to their original HC consumer — 2026-10-05

The working candidate sends decode FP32 split-K output slices directly to HC
in both linear-cycle and attention composition. HC performs the original
ordered sum/round/blend instead of receiving the preceding cluster-reduced
BF16 branch. Graph planning charges the complete slice storage; all extents,
guards and aliases cover the last slice. The attention observer handles FP32
slices. Original decode selects this path; eager/prefill arithmetic stays on
its existing entry points. Shared reactive ownership/completion is preserved.

Seven focused CTests pass in GCC Debug, Clang Release and ASan/UBSan/LSan.
Initial build invocation exit2 from a mistyped test target remains in evidence;
the corrected complete builds/tests all exit0. No CPU result is GPU parity.
Capsule21556b627699f60a completes the private `.158` SDK delta: eight rebuilt
translation units in seven archives, 72 other archives retained by hash, and
seven ARM64 Release/seven sanitizer fixtures passing with CUDA devices hidden.
The build controller retains125 for Docker mount list ordering only; independent
leased postflight native-output-slices-verify-r1 exits0, verifying all mount
fields, exact sources/artifacts and retired identities. GPU free/reference STOP.
[Both immutable receipts](benchmarks/2026-10-05/model-cycle/output-slices-preparation.json).
Actual numerical/model parity, remaining algorithm gaps and performance remain
open. [Contract and evidence scope](ALGORITHM-PARITY.md).

## Algorithm parity takes precedence over further throughput controls — 2026-10-05

The source audit verifies all815 original files and230 tested native production/
build files, with only two precisely reconstructed documentation edits in the
state header. Six reviewed findings retain file hashes/line anchors: output
projection reduction boundary, single-state versus multi-table attention,
prompt QSA pool/launch placement, long-selector geometry, next-piece PLE reads,
and explicit LIE validation/publication work. Nine further stage reviews remain
open. Existing984-field numerical parity does not close those obligations.

The audit exits0; its explicit `--require-parity` admission returns1 as expected.
No numerical runtime changes, GPU work or new performance campaign occur in
this checkpoint. New comparative timing waits for algorithm/dataflow alignment
and the corresponding numerical gate. All original sources, SDK artifacts,
previous successes and failures are preserved; shared reactive ownership stays.
[Source-bound inventory, acceptance order and reproducible check](ALGORITHM-PARITY.md).

## Actual model integration qualified; full 128K timing controls complete — 2026-10-05

The original pending decode path now passes standalone ordinary/all four CUDA
sanitizers (8geometries/72rounds/1032 whole fields each) and actual model R2:
984 whole fields/2,808,749,856 bytes, all256 full vocabulary logits/device
samples/output IDs and final pending state match unchanged TensorFold.
The complete uninstrumented timing pairing also finishes0. Native's complete
four-trial R1 control is explicitly retained; original fresh R2 reruns all four
from cold with30000ms between-request idle after the preserved R1 thermal stop.
Every full sequence matches the model-qualified256 IDs; original cached0.

Three measured-trial medians native/original: PP1873.720794/2351.545737 token/s,
AR TG27.487963/32.313073 token/s, TTFT69.952791/55.738656s; load
139.679341/23.657396s recorded separately. Ratios0.796804/0.850676 do not meet
performance parity. Cooling/order/history differ, so no stable difference or
causal reactive speedup is established. The report includes every warmup/trial,
CSV, full distributions and actual PNG/SVG plots.
[Result, reproducible exporter and remaining gates](CUDA-QWEN-CYCLE.md).

Timing R2 supervisor102911/start90306805 is absent, launcher reaped0 and every
source/artifact/reference STOP/configuration/GPU-free postflight check passes.
Successful controls have no thermal violations; no limit or power/fan change.
Actual-model numerical integration is qualified for opt-in C1/128K AR. Default
promotion, model-level GPU fault/replay, complete conversion and performance
acceptance remain open; MTP/vision remain separate-fork work.

## Complete native timing control retained; original cold retry active — 2026-10-05

Performance R1 retains125: native completes all four trials0, original finishes
warmup/two measured trials before firmware GPU margin reaches5C (GPU80C,
fan12/12). Existing monitor retires only the owned container137; actual launcher
reaped125, supervisor80546/start90207135 absent and all postflight checks pass.
Numerical model gate remains qualified; no full comparative performance gate
or stable throughput claim follows from this interruption.

R2/capsuled8c2b3ede4e98399 retains every previous source/artifact/failure, verifies
the native result/binary/model identities, and reuses that complete native
four-trial record explicitly. It reruns all original four resident trials from
GPU<=50C/ACPI<=60C/firmware margin>=30C, with30000ms idle between requests.
No numerical parameter/runtime/source or hardware/power/thermal limit changes.
The original retry is active under the same serial `.158` lease; timing histories
differ and are reported without claiming controlled causality or stable parity.
[Failure/preparation receipt](benchmarks/2026-10-05/model-cycle/thermal-preparation.json).
The new local report exporter validates exact model/source/prompt/output binding,
zero original cached tokens and recomputed timings before writing CSV/plots.

## Actual Qwen pending path exact at 128K; uninstrumented comparison active — 2026-10-05

Model R2 finishes0/all three arms. Original/native match all984 whole fields,
2,808,749,856 bytes, including436 final pending fields, all256 full BF16
248320-value logits, output IDs and actual device token/status samples (status0).
Final accepted frontier/metadata match too. Actual original scratch labels1→0
are recorded and mapped relative to request start; all255 keep frontiers check,
with no original state reset or numerical SDK modification. Native initial
label0→1 preserves the same logical roles and exact contents in both banks.
Supervisor69856/start90161854 is absent, launcher reaped0, all preservation,
reference STOP/configuration and free-GPU postflight checks pass. Campaign SHA256
7cbdce99157d443e2e31f2fcb40eb8399a91e769dc41548401b160038bc7aab1.
[Immutable result and complete inventory](CUDA-QWEN-CYCLE.md).

The matched uninstrumented campaign native-qwen-cycle-performance-r1,
capsule0f9cd2d7e0926838, is now admitted. Same original SDK binary/source/prompt,
one weight load and one warmup/three fresh-session measured C1/128K trials per
backend; no MTP/diagnostic capture. Actual PP/TG values still await completion.
Model-level fault/replay, broader contexts/concurrency and complete conversion
remain open; numerical equality is not performance or reactive-speedup proof.

## Original observer warmup labels corrected; model R2 active — 2026-10-05

Actual model R1/capsule32ceed6370e0db04 retains125: native C completes0 with
all256 outputs, logits/sample captures and final accepted pending frontier;
original capture exits1 on its absolute scratch-parity assertion. The unchanged
original engine performs a synthetic decode during startup, so its scratch
labels need a request-relative mapping. Its supervisor is absent and all
source/artifact/reference/free-GPU postflight checks pass.

R2/capsule12932e54437d80dd changes only that original diagnostic: preserve actual
initial/final labels, verify all255 kept frontiers, compare relative parity and
every984 complete field byte, including both live banks. No original state
reset, numerical source/SDK change or field removal occurs. Host controls cover
both initial parities and eight malformed admissions. Observer-build0; actual
native model arm runs under the same serial `.158` lease. Performance capsule
0f9cd2d7e0926838 now requires the successful retired R2 gate. Model equality,
performance and complete conversion remain open.
[Failure/preparation receipt](benchmarks/2026-10-05/model-cycle/warm-bank-preparation.json).

## Complete CUDA cycle qualified; actual 128K model comparison active — 2026-10-05

R8 completes0: all46 owned arms, including validator controls and all eight
geometries for ordinary/memcheck/initcheck/racecheck/synccheck. Each full mode
matches 72 rounds, 1,032 whole fields, 32 original input fields and
11,305,173,984 bytes. Local verification reconstructs every aggregate from its
eight complete partitions, checks actual sanitizer summaries and matches all
field/input identities to the retained original witnesses. The supervisor has
retired and every postflight preservation/reference STOP/free-GPU check passes.
Campaign SHA256:7b84d71074daed503adf3e0c900a60ed482d1749357711fea3d32516a19b10bf.
[Immutable receipt](benchmarks/2026-10-05/model-cycle/cycle-qualified.json).

Model capsule32ceed6370e0db04 is now admitted under the same persistent `.158`
lease. Its observer builds0 and the native original-pending arm is running
against the actual Qwen checkpoint at physical prompt131072/output256,
capacity262144/chunk2048/KV8/I/O16 and no MTP. The intended gate is984 complete
fields, all256 full-vocabulary logits, device samples/output IDs and final
pending metadata. Actual model equality and performance remain unqualified;
performance capsule1e8d6c0912eb9aba still waits for that successful retired gate.

## Bounded diagnostic validator passes CUDA controls; heavy racecheck completes — 2026-10-05

R7's isolated36-layer/NV48 case also retains OOM9/campaign125; supervisor retired,
no controller signals and all source/artifact/reference/free-GPU checks pass.
R8 capsule6f9713bd203cc65f replaces only diagnostic PyTorch equality reduction
with a fixed-grid, allocation-free whole-byte GPU comparator. It preserves
all model numerical kernels, C17 runtime and case body excluding validation.
The comparator passes actual ordinary/memcheck/initcheck/racecheck/synccheck
positives, boundary corruptions and accumulated OR retention. The largest
racecheck case now completes0, all nine rounds/129 whole fields. R8 reruns
all five full modes, eight complete fresh-process geometries each, against
the same frozen original witnesses/compiler. Actual model capsule32ceed6370e0db04
requires those five completed controls and retired postflight; performance
capsule1e8d6c0912eb9aba remains bound to the unchanged SDK binary.
No model/performance gate has run yet; no complete conversion is accepted.

## Standalone sanitizer memory failure retained; complete process partitions active — 2026-10-05

R6 completes ordinary, memcheck and initcheck: each has72 rounds,1032 whole
fields and11,305,173,984 exact bytes. Read-only metadata audit confirms matching
fields/inputs/compiler identities and zero CUDA errors. Racecheck then exits9
with OOMKilled true, no controller signals and zero displayed hazards before
interruption; the campaign retains125, not numerical qualification. Its
supervisor has retired, reference STOP/configuration and every source/artifact
are unchanged, and postflight reports a free GPU.

R7 capsule83fee4510f9f62a1 retains the three complete controls and runs all eight
racecheck/eight synccheck geometries in fresh processes. It reuses the unchanged
R6 runtime/library/compiler artifacts and compares the entire diagnostic case
body by AST before admission. Each geometry still runs nine consecutive rounds;
all original field/input hashes and compiler identities must match. The new
metadata merger accepts the complete reordered matrix and refuses ten missing,
duplicated or corrupted controls; this host check is no new numerical GPU run.
The first actual partition is the heavy36-layer/NV48 case. Model capsule
589a5a751a96de0b still requires all five complete controls and retired postflight;
984 whole fields and all256 logits/sample/output checks are unchanged.
Performance capsule1e8d6c0912eb9aba still uses the same uninstrumented SDK binary.
No SDK/model rebuild, numerical optimization, inference worker, power tuning,
service activation, MTP or vision change is introduced by this diagnostic fix.

## Native Qwen SDK/ARM64 ownership pass; GPU/model qualification open — 2026-10-05

State/session/execution/graph and the shared generator now connect the actual
original multi decode path, including a second asynchronous acceptance frontier.
Nine focused CPU tests pass in GCC Debug, Clang Release and ASan/UBSan/LSan.
At this historical checkpoint the original path was explicit in bench
(`--gdn-flow original`) and the default was eager. R1 build retains its
missing-tree-source failure; the complete persistent SM121 R2 build and its
nine ARM64 tests finish0. The current copied-fixture ARM64 campaign passes nine
Release and nine ASan/UBSan/LSan tests, preserving all89 numerical SDK artifacts.
The new 128K observer is prepared to include the last accepted pending state,
which preceding 548-field qualification deliberately excluded.
Its final prepared capsule20b54f30ae1c33aa binds 984 complete fields, pending
metadata and all256 device token/status records. The separate uninstrumented
performance capsule1e8d6c0912eb9aba requires that exact same-source model gate
and retains one warmup/three measured C1/128K trials per backend. Neither
controller has been admitted while the numerical cycle holds the lease.

Standalone R4 has terminated125: ordinary/memcheck pass, initcheck's host-gate
observer times out with zero reported CUDA errors. Its supervisor is absent and
postflight preserves the reference STOP/configuration, sources/artifacts and
free GPU. The separate observer R2 finishes0 and reproduces pinned D2H
synchronization under initcheck. A fresh R5 keeps all numerical bytes/inputs,
with asynchronous gates in other controls and actual event observation under
initcheck. R5 retains125 for an omitted diagnostic ABI module before any kernel.
The upload entry now rejects missing explicit sibling imports before network
transfer; a preparation negative exits2 as expected. R6 includes the
complete diagnostic, keeps all preceding source/artifacts and is the only active
leased GPU job. [Implementation/limits](CUDA-QWEN-CYCLE.md).
The older in-progress paragraphs below describe their historical checkpoints.

## C17 cycle convolution acceptance: ordinary GPU exact; sanitizers active — 2026-10-05

The C17 owner can now submit the qualified original convolution window commit
once per frozen acceptance, on the same borrowed stream. A separately charged
DEVICE count slice preserves original Tables through retirement. Duplicate
submission refuses; partial upload/kernel failure retains resources and
COMMITTING metadata until actual successful drain/poison. No worker, compute
stream, event or per-round allocation is added. PLE/KV/history commits remain
model-owner work.

Seven focused CTests pass in GCC Debug, Clang Release and ASan/UBSan; strict
C17/public C++17 pass. Fifteen actual compiled C17 type/offset inventories agree
with the private ctypes comparator. Actual ordinary GPU execution covers eight
geometries,72 consecutive original/native rounds,1032 exact complete fields and
11,305,173,984 compared bytes, including both recurrent/scratch banks, frozen
prefixes, actual NotReady observations, completed/suppressed cancellation and
post-commit validation rejection. R4 reproduces every retained R2 input/result
with a controlled diagnostic CUDA host gate. R1 SDK command syntax failure,
R2 timed-observer refusal under memcheck (zero CUDA errors), and R3 missing
read-only witness mount retain their actual125 exits and evidence. C17 and
numerical sources remain unchanged across those harness corrections.

The live R4 campaign holds the dedicated `.158` lease; memcheck is in progress,
followed by initcheck/racecheck/synccheck. This is an in-progress checkpoint,
with no selected-model/performance acceptance. Raw witnesses remain persistent
on `.158`; complete archive collection/local verification is still pending.
The metadata parser accepts the complete ordinary report and refuses14
corrupted coverage/state/byte-accounting controls. [Scope](CUDA-GDN-CYCLE.md),
[source-bound checkpoint](benchmarks/2026-10-05/cycle-commit/checkpoint.json).

## Original GPU convolution/PLE window commit bytes qualified — 2026-10-05

The complete original `_shift_windows` copy/select/barrier/store path is a
shared numerical helper with a C17 contract. It preserves BF16 words, original
256-channel/four-warp blocks, next-power-of-two padded taps and explicit row/
layer pitches. Frozen accepted-count witnesses, mutually exclusive window
loans and a borrowed nondefault stream are validated before submission. It
allocates no worker, event or buffer and publishes no acceptance/parity.

Seven focused CTests pass in GCC Debug, Clang Release and ASan/UBSan, plus strict
C17/public C++17 syntax. The new metadata fixture covers 36 geometries and
927 unchanged-size refusals. Dedicated `.158` capsule a6afa8490362bf21 compiles
SM121 and passes ordinary/ASan-UBSan-LSan ARM64 contracts. All 19 GPU geometries
and 475 controls match the unchanged original function ASTs/decorators in bits
under ordinary execution and all four CUDA sanitizers, including convolution/
PLE, mixed context prefixes, guards and captured replay. All eight arms finish
with exit 0; sanitizer summaries show zero errors and racecheck zero warnings.

Collection/postflight capsule 2c8d381400e492cb verifies 2605 evidence members,
2565 compressed raw witnesses and 36/37 absent recorded identities. Eight owned
containers are removed. Sources, 65 preceding artifacts, reference STOP/full
configuration and the persistent lease stay unchanged; GPU is free. Every
downloaded member and 6,575,836,640 decompressed raw witness bytes verify locally.
Two tiny CPU parser controls and 13 corruption refusals pass. Actual GPU cycle/
model integration and complete numerical/performance gates remain open.
[Exact helper scope](CUDA-WINDOW-SHIFT.md).

## C17 CUDA cycle and irrevocable acceptance linked on Spark — 2026-10-05

At this earlier checkpoint, the CUDA host owner retained original two-bank K/V/G/B scratch,
per-layer P and sealed tables, submits the complete qualified front/tree/back
round, and manages numerical and accepted-commit completion via one event on
the borrowed stream. Generic core two-phase acceptance privately freezes kept
counts before in-place commits, refuses cancellation/discard after admission
and published parity only after successful completion. The current queued
publication path is described at the top of this file. Partial failures retain
loans and require actual drain before poison/retirement. No worker, compute
stream, per-round allocation or changed upstream numerical kernel is introduced.

Six focused CTests pass in GCC Debug, Clang Release and local ASan/UBSan; strict
C17/C++17 checks pass. Each GCC/Clang unchanged-original host control still
matches786 rounds/11,865,546 fields/48,071,528 bytes, including frozen-count
two-phase cases. Dedicated `.158` admits final capsule0b336fabb198dee2 under the same
EX|NB lease and passes11 arms: actual CUDA SDK/link build plus five ARM64 CPU
fixtures ordinary and ASan/UBSan/LSan. The linked private library is
8a2625e2e326f320ccae09ed7a7c7c5bbeeb5c99a80f4edce78dee5cfd2229de.
Null/legacy/per-thread default stream handles are refused before CUDA access.
All33 preceding qualified artifacts plus16 first private-build artifacts/source
manifests remain unchanged, the reference
stays stopped/configuration-preserved,11 containers are removed and the
supervisor is independently absent. No numerical GPU/model run occurs.

The cycle remains outside the selected model. Real GPU cycle/fault/drain,
original convolution/PLE/KV/history commits, prefill/decode bank transitions,
complete model pending-state/logit equality, attention multi/tree, batching/
context growth, read-ahead/graphs and complete performance/quality/concurrency
gates stay open. [Exact scope and receipt](CUDA-GDN-CYCLE.md).

## Shared C17 pending owner and original Tables binding qualified on host — 2026-10-05

The shared core now owns stable stream cohorts, completed accepted prefixes,
original scratch parity and retained pending metadata independently of the model,
device and HTTP. Cancellation alone cannot retire loans; suppressed discard
preserves previous accepted rows, completed discarded execution consumes old
folds, and partial/uncertain work poisons without rollback/replay. A separate
C17 boundary copies selected per-layer state loans and packs retained original
Tables bytes by stable ID. No per-round allocation, worker or CUDA operation
is introduced; actual selected model pending ownership still requires integration.

Five focused CTests pass in GCC Debug, Clang Release and ASan/UBSan; strict
C17/C++17 public headers pass. Each GCC/Clang unchanged-original host control
matches786 consecutive rounds/11,865,546 fields/48,071,528 complete table-pointer
bytes, including696 accepted frontiers,48 suppressed/42 executed cancelled
discards and696 invalid-accept controls. Larger host-row cases are not model
contexts. The initial syntax failure and corrected host checks are retained;
local LSan is disabled. No GPU run occurs, no upstream numerical library is
changed and previous model evidence is not extended. Device table/scratch/event
ownership, original commit/prefill transitions and complete model numerical/
performance acceptance remain open. [Scope and receipt](PENDING-ROWS.md).

## DeepGEMM Spark eligibility rechecked — 2026-10-05

Both public branch references remain at the assessed pins. All32 captured
source/metadata files and23 Git blobs verify; the three reported issue snapshots
are unchanged and open. The development README explicitly qualifies execution
onSM120/CUDA13.2, notSM121: major-12 dispatch alone does not establish Spark
execution. BF16 prefill/grouped MoE remains a future numerical/performance
experiment after original-path parity. No dependency is installed, no GPU
action occurs and the selected executor is unchanged. The initial sandbox DNS
failure1 and successful public read0 are retained.
[Assessment and recheck receipt](DGX-DEEPGEMM.md).

## Complete original GDN multi GPU operator bytes qualified — 2026-10-05

The unchanged original `Scratch`/`Tables`/`block` produces34 complete initial/
final operand/state/scratch witnesses. Native C17 packing and full front→tree→
back match both NK8/NV24 and NK16/NV48, one/three streams, one/two/36 layers,
both parities and none/mixed/all preceding pending rows. Complete retained
inputs, both recurrent/scratch banks, unused rows, per-layer outputs, defined
pointer tables and guard bytes match. Each ordinary/ASan-UBSan-LSan/memcheck/
initcheck/racecheck/synccheck control passes442 executions/8364 exact fields/
22,347,925,584 compared bytes, including captured reset and0→1→0 guard replays.
The deliberate output corruption exits99; all CUDA summaries show zero errors.

R1 retains controller125 after32 complete cases: a256MiB diagnostic parser cap
refuses the439,444,768-byte2048-row/NV48 inventory before GPU allocation.
The cap correction/regression changes no numerical library. R2 reuses all71
original fixture members/extensions/flags unchanged and finishes nine arms/
controller0. Ten focused CTests pass in GCCDebug/ClangRelease/ASan-UBSan;
the initially wrong CTest selector and two archive-fixture setup failures are
retained alongside their actual corrections. The separate CPU archive parser
passes three tiny opaque-byte controls and35 refusals, without model arithmetic.

The dedicated `.158` qualification and three immutable collections/independent
postflights are retired. Reference STOP/full configuration, unchanged sources/
libraries and the persistent lease verify; no original GPU witness is regenerated
for r2. All320 archive member records verify locally. Complete initial/final
packets reconstruct every original output, and a direct three-source comparison
plus the preserved32 witnesses verifies7,193,348,632 raw bytes. The local audit
finishes0 and binds actual command exits and the complete evidence inventory.
This qualifies the private numerical round with caller-owned loans.
Actual selected model pending ownership, attention multi/tree, final original
pending model state and full-model numerical/performance acceptance remain open.
[Complete scope and receipts](DGX-GDN-MULTI.md).

## Complete original GDN multi IO, C17 round and host packing — 2026-10-05

The complete pinned front/back numerical namespace is imported unchanged apart
from immutable early guards. C17 composition submits front → original tree
(preceding accepted pending fold/current window) → back, checking every stage
and cross-stage loan before first submission. Original host SID/WIN/chain/pending/
pointer packing and `keep` accepted prefixes are translated with refusal-safe
output contracts; no scratch parity is published by these metadata functions.

All nine focused CTests pass in GCC Debug, Clang Release and ASan/UBSan. Round
fixtures cover32 geometries/48 refusals, table fixtures46 refusals; twelve source
corruptions are rejected. Unchanged original AST functions match all506 host
cases/1,989,350 fields/8,167,632 bytes per GCC/Clang control. Strict C17/public
C++17 syntax pass; local LSan remains disabled for the editing environment.
The dedicated private SM121/ARM64 build completes five arms/controller0 under
the unchanged lease, preserving all preceding/current sources/artifacts and
reference STOP/configuration; supervisor3539946 is absent and23 metadata/log
files verify locally. No numerical GPU execution occurs. Actual pending owner/
model integration, final original pending state and full execution/performance
acceptance remain open. [Exact scope and preparation](DGX-GDN-MULTI.md).

## Selected original prefill/128K GPU bytes qualified; all proofs retired — 2026-10-05

Subsequent model-collection preparation adds only private tools outside the
frozen model source. Capsule8f5dcc75e572a95c completes all three model collections
and independent postflights0; nine reused
CPU evidence-corruption fixtures pass with the new archive wrapper. The complete
native-gdn-prefill-restore-r1 campaign now finishes11 arms/controller0, with
expected negative99. Its supervisor retires without restart. Both preceding
source/binary qualifications stay unchanged. No other fork's HIP steering update is
imported. [Prepared raw-model transport](DGX-GDN-PREFILL.md#prepared-model-evidence-transport).

The selected prefill lacked the original register-stage Prefetch. Its complete
v0.6.1 body is now restored, including widening templates, shared alignment,
explicit FMA and shuffle order. Removing only two immutable-guard additions
reconstructs the original body exactly. Existing F32 selection, head/SM ROWS
predicate, -O3/--fmad=false, C ABI, reactive ownership and remaining199 runtime
files stay unchanged. This is an actual selected-kernel correction; full original
multi front/back and pending-owner integration remain open.

GCC/Clang strict C17 harness syntax checks and five focused CTests in each of
GCCDebug/ClangRelease/ASan-UBSan pass. Eight source fidelity counterexamples and
twelve synthetic evidence-parser counterexamples are refused. These CPU/source
controls are distinct from GPU numerics. Dedicated .158 campaign
native-gdn-prefill-restore-r1/capsule1c4d8732a97940f1 rebuilds the complete native
benchmark/graph/guard binaries. Fresh441-source/200-runtime binding verifies;
four new artifacts/two diagnostics and all nine preceding artifacts are bound.
Reference remains stopped with its full configuration preserved.

All24 original front/prefill/back cases pass both model geometries,32/64/128
block tails and2048-row chunks. Ordinary, ASan/UBSan/LSan and all four CUDA
sanitizers each complete240 executions/4152 exact fields/4543835040 compared
bytes, including guards and captured replays. Collection26e3fdaefe7bf1b5 and
independent postflight0 verify191/192 retired identities, GPU free and the same
persistent lease. All123 archive members/hash and24 complete output pairs verify
locally,559851648 compared bytes. One early local metadata read retains its
failure1; actual transfer completion and subsequent complete validation pass0.

Fresh model capsulef794ab895b78e8a1 completes observer/native/current-original
arms/controller0 under a new lease. All 548 equivalent-frontier fields, 256 full
vocabulary logits and actual eight-byte device token/status records match.
Owner observations retain 6144 each of HC upmix/write-norm and expected deferred
dispatch counts. Last original pending recurrent candidate remains excluded.
Subsequent uninstrumented native/current-original arms/controller0 measure
prefill 1871.266/2346.475 and decode 25.910/30.957 tok/s, one matched AR pair.
Across observations native prefill changes +1.083%, decode -0.888%; no established
causal/stable gain, reactive benefit or complete performance acceptance follows.

Native/original/performance collections/postflights verify 5/6, 5/6 and 3/4
retired identities and 832/571/16 members. All 1542 phase members/four transports
verify locally. Direct local comparison verifies every 548 raw pair and 256
device token/status records from 1352 files, 5,154,648,640 captured bytes;
local actual PP/TG intervals independently recompute. Sources/artifacts,
reference STOP/full configuration and persistent lease identity remain stable.
GPU/lease free is verified, with no job live. Previous proofs stay immutable;
DeepGEMM remains source research only. Complete original multi/pending-owner,
attention multi/tree and batching/context-growth/graph integration remain open.
[Source/provenance, preparation receipts and open gates](DGX-GDN-PREFILL.md).

## Original GDN tree/replay GPU bytes, guards and graphs qualified — 2026-10-05

The unchanged original extension produces complete private operands and raw
outputs/states. A C17/CUDA harness rebuilds its pointer tables from retained
HOST loans and compares those bytes through the existing SM121 library.
The first142-case matrix passes, followed by154 cases preserving every preceding
operand/output pair and adding12 actual live-slot cases through index31.
All six original selections, both key types, ragged value dimensions, original
16/48-head geometry, padded/broadcast pending rows, empty ranges, final own-alias
and three-layer/two-stream replay are covered. Each native control completes
1540 submissions/22700 exact fields: ordinary, ASan/UBSan/LSan and all four CUDA
sanitizers. Immutable guard0/guard1, guard1 with poisoned pointer tables and
three capture variants replayed twice pass. A one-byte negative comparison
returns99 as expected. This is operator proof; no model path changes.

Original pending-owner sealing/publication, front/back/prefill, attention multi/
tree, batched forwarding/context growth and model graph selection/fallback
remain required. Last original pending recurrent candidate remains outside the
preceding128K equivalent-frontier capture. No new throughput/reactive claim or
complete conversion acceptance follows. [Exact scope and receipts](DGX-GDN-TREE.md).

## Complete original GDN tree/replay body imported and built; GPU parity open — 2026-10-05

The entire pinned `gdn.cu` numerical body, including tree/chain and multi-layer
replay, is imported with only separate immutable early-guard instantiations.
Byte comparison after guard removal, all six original dispatch choices, replay
R8/warp4 and `--fmad=false` pass. Additive C17 ABI1 checks metadata, loans,
signed-int stride intermediates and mutable aliases without CPU forward,
allocation, thread or completion wait. Host sealing and original pending-state
publication remain model-owner obligations, not implemented claims.

Five focused CTests pass on GCC Debug, Clang Release and ASan/UBSan, including297
geometries/153 refusals and six source-corruption counterexamples. C++ header
compilation passes. Fresh dedicated .158 admission under the persistent lease
builds/links all SM121 candidate kernels and passes ordinary/ASan-UBSan-LSan C17
fixtures: three arms/controller0. Five candidate artifacts are bound; original849,
preceding437 sources/nine artifacts and reference STOP/configuration remain
unchanged. Postflight GPU free and terminal supervisor status pass; all15 local
metadata/log records verify. Initial import exit1 remains preserved.

No numerical GPU/model test, model selection, new throughput result, tuning,
installation, `.157`/DS4 change or publication occurs. Original front/back/
prefill/multi attention, owner tables/banks/pending publication, batching/context
growth and graph selection remain open. Last original pending recurrent state
is still outside preceding128K proof; complete conversion remains active.
[Contracts, exact scope and source-bound receipts](DGX-GDN-TREE.md).

## DeepGEMM source assessment complete; no executor change — 2026-10-05

Additional inspection of six HC files at the same frozen nv_dev pin verifies
their Git tree/blob identities. The major12 prenorm TF32 path restricts N to128;
current Qwen rank320/affine INT4 HC is not a direct replacement. Mega mHC still
requires major10. BF16 dense/grouped prefill comparisons remain the first
separate experiment after original-path parity; no DeepGEMM build or GPU run
occurs. [HC source receipt](benchmarks/2026-10-05/dgx-deepgemm/hc-assessment.json).

Public upstream reads freeze main `057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7` and
nv_dev `b64107f2b9599ca76445b7f62eedf66bae1d095b`. Complete trees show zero/41 SM120
paths respectively. Source dispatch identifies major-12 dense/M-grouped BF16 and
FP8/FP4 candidates in the development branch; this is source inspection, not
SM121 build, GPU correctness or performance evidence. The current affine
INT4/group32 checkpoint cannot be substituted directly for FP4. Upstream issue
snapshots417/425/444 remain open, with defects not reproduced by LIE.
All26 retained files,17 source Git blobs and12 dispatch checks verify0. The
initial sandbox DNS failure and initial tree-verification exit1 are preserved;
explicit tree-ID retrieval resolves the latter without accepting a mismatched
tree identity.

No dependency installation, remote/GPU build, model read/conversion, reference
restart, runtime selection, ABI/state/metrics change or tuning occurs. Existing
At that source-assessment checkpoint, GDN tree/replay preparation was
unqualified WIP. Original-path conversion
and full parity remain active; BF16 prefill/grouped-MoE comparisons are a later
isolated optimization gate. [Assessment and pinned source receipt](DGX-DEEPGEMM.md).

## Deferred/shared/final-readout128K phase complete; full conversion open — 2026-10-04

The new source-bound model campaign completes observer/native/current-original
arms/controller0. All548 equivalent-frontier fields,256 complete248320-element
BF16 logits and256 IDs are byte exact. Actual319 windows select11484 deferred
linear/3828 attention/14674 incoming branches/63 no-logits readouts; owner counters
select6144 original write/norm and6144 upmix calls. Last original pending recurrent
candidate is excluded; physical history is encoded losslessly as signed64 IDs.

Separate uninstrumented same-binary AR controls complete both arms/controller0
with the full256-token sequence equal. At131072 physical prompt tokens/output256/
C1/int8 KV/chunk2048/draft off, native/current-original prefill is1851.209/2345.699
and decode26.142/31.094 tok/s. One pair does not establish a repeatable gain,
causal/reactive/MTP improvement or complete performance acceptance.

All four collections/independent postflights0 and four local archive transports
verify448/832/571/16 members,1867 total. The two model archives bind1352 raw
witness files; a separate direct local streaming audit verifies all548 byte
pairs,256 actual eight-byte token/status records and5,154,648,640 captured bytes.
Every sample status is0. Original849/preceding432/current437 sources and nine
qualified artifacts remain stable. Final GPU/lease free/reference STOP/full
configuration are verified; no job remains live. Failed earlier qualification
attempt and all previous receipts stay immutable.

This execution group's scoped acceptance is complete, with no numerical engine
change after qualification. Full goal remains open across GDN/attention multi/
tree/prefill and pending replay publication, batching/context growth/PLE read-
ahead and CUDA Graph preparation/selection/fallback, plus256K/1M actual model
admission,2048 outputs, concurrency and broader quality/performance. MTP/vision
remain in their forks. [Actual phase/raw receipts](benchmarks/2026-10-04/dgx-deferred-flow-qualification/phase-completion.json).

## Deferred-flow GPU qualification complete; full128K comparison running — 2026-10-04

The same admitted qualification-r2 job finishes all28 arms/controller0 without
restart. Fresh full CUDA compilation, host ASan/UBSan/LSan and original private
controls pass; actual six copy/four in-place PLE/21 uninitialized guards and16
graph cases at each PLE placement pass ordinary and all four CUDA sanitizers.
All437 compiled source/200 runtime files and nine artifacts remain bound to
the frozen source, preserving preceding numerical kernels/reactive ownership.

Qualification collection and independent postflight finish0, with374/375 retired
owned identities, stable reference STOP/configuration and original lease identity.
Every448 archived member/transport verifies locally. Original47 fields match in
six controls, with60 guard cases per control and282 raw byte witnesses. Initial
attempt r1's compiler1/controller125 remains preserved; no source history is
rewritten. [Actual source-bound receipts](benchmarks/2026-10-04/dgx-deferred-flow-qualification/qualification-summary.json).

The subsequent same-binary `native-deferred-flow-state-logits-r1` freshly acquires
the persistent .158 lease. Its real CUDA-header ASan/UBSan observer compiles0;
the native model arm is running, followed serially by the unchanged original.
All548 equivalent-frontier fields,256 full logits/IDs and actual deferred
dispatch counts remain unaccepted until this new comparison completes. No
uninstrumented performance control has run for this candidate. Three structural
execution groups remain: GDN/attention multi/tree/prefill, batching/context
growth/PLE read-ahead, and CUDA Graph preparation/selection/fallback. Final
256K/1M model admission,2048 outputs, concurrency and broader quality/performance
remain open; MTP/vision belong to other forks. No .157/DS4 action, tuning,
reference restart, publication or compiler-flow shortcut occurs.

## Original host tree scheduling prepared in C17 — 2026-10-04

`lie/tree_plan.h` and `src/tree_plan.c` preserve the unchanged original DFS/
stable-level/slot-reuse policy using caller-owned bounded workspace. All inputs
and every stream's slot requirement are validated before output mutation; no
allocation, thread, host wait, device call or model arithmetic is introduced.
GCC, Clang and ASan/UBSan match2356 original cases and6293755 int32 fields, with
2348 valid cases/eight matching refusals. Three focused private CTests pass.
The1048576-row chain is metadata only, not1M model/GPU qualification.

This is unlinked preparation for the remaining original multi/tree dispatch;
it does not replace the numerical kernel, change pending recurrent state or
alter the .158 frozen deferred-flow source/build. The same owned CUDA job
remains live; no source restart or partial qualification is claimed. Broader
numerical/execution/performance acceptance remains open. [Policy, provenance,
remaining full dispatcher obligations and CPU proof](DGX-TREE-PLAN.md).

## Deferred-flow raw collection and independent verification prepared — 2026-10-04

The new first-party collector/verifier freezes the current200-runtime source
manifest, all28 required qualification arms and nine artifact names. It checks
the15 actual additional GPU controls, including16 graph cases per PLE placement,
and independently rereads every computed pair and all256 eight-byte device
samples. Separate performance collection recomputes PP/TG from raw timestamps
and complete IDs. Archive member/transport checks also bind an independent
process/lease/reference postflight; they never declare full-engine acceptance.

Nine private CPU corruption fixtures pass. Read-only local replay of the
preceding frozen128K capture verifies1402 archive members and1352 raw files,
548 byte-exact fields,256 full vocabulary logits and256 actual token/status
records. This replay tests the new verifier on preceding GPU data; it does not
qualify the changed candidate. Capsule08aeeecdb53b5436 is uploaded but unlaunched.
The same .158 qualification-r2 job remains live in full CUDA compilation, with
unchanged engine sources and no restart. Model/performance controls remain
unlaunched until their source-bound prerequisites finish. [Evidence checks](DGX-DEFERRED-FLOW.md).

## Deferred-flow GPU preparation; complete CUDA build active — 2026-10-04

Fresh dedicated .158 attempt `native-deferred-flow-qualification-r2` passes
all16 CPU fixtures in Debug, Release and ASan/UBSan with LSan enabled. The host
qualification driver and new exact-copy CUDA source compile successfully. The
complete CUDA build remains live under the persistent exclusive lease; these
completed checks do not establish GPU numerical/model/performance acceptance.
The frozen source has200 runtime files:16 named preceding runtime changes and
three additions, preserving every preceding numerical kernel. The first attempt
retains controller125/driver compiler1 for misleading indentation; a formatting
fix in that driver precedes r2, without any numerical engine change.

The new GPU driver prepares six exact-copy cases, four in-place/disjoint PLE
comparisons and21 uninitialized-operand guard cases. Graph controls cover PLE
at layers0 and1 in ordinary execution and all four CUDA sanitizer tools. The
complete qualification requires28 arms. Full128K observers/performance controls
are prepared but unlaunched, gated on that exact source and nine artifacts.
Actual deferred linear/attention/incoming/no-logits selections will be counted
independently before comparing548 fields,256 full logits and256 sampled IDs.
Local preparation passes11 Debug/11 sanitizer fixtures and39 metadata rejection
cases; the observer's CPU syntax check does not qualify CUDA linking or serving.
[Preparation receipts and open gates](DGX-DEFERRED-FLOW.md).

## Deferred MoE/shared buffers/finalization wired, GPU acceptance open — 2026-10-04

The C17 graph candidate now preserves the original preceding-MoE fold into
HC1, common mutable HC working buffers with separate injections, in-place
residual/PLE, boundary writeback before PLE overwrite, and separate final
stream copy/writeback/readout. HEAD_NONE runs the final mixer without vocabulary
projection or any logits loan. No inference host wait/thread/allocation or
HTTP dependency is added. Previously admitted unused offsets remain reserved;
this is not a reduced-memory claim.

Seven focused Debug and seven ASan/UBSan CPU fixtures pass, including all eight
new layer failure boundaries, unchanged pending descriptors on failure, exact
role alias rejection, PLE wait/resume/cancellation and HEAD_NONE output refusal.
Local LSan is disabled for the existing ptrace environment. Initial fixture
assumption of PLE at layer1 preserves CTest exit8; the fixture actually uses
layer0, and corrected tests additionally exercise a layer1 placement.
No GPU/remote action occurs in this phase. Checkpoint2203a51 and all its frozen
128K source-bound receipts remain unchanged; they do not qualify the current
candidate. The first of four remaining original execution groups is wired but
not accepted. Fresh CUDA/guard/sanitizer, full548-field128K and uninstrumented
paired controls precede GDN/attention dispatch, batching/context growth/PLE
read-ahead and CUDA Graph preparation/selection/fallback. Larger contexts,
2048 outputs, concurrency, quality/performance and other-fork MTP/vision remain.
[Contracts, provenance and local receipts](DGX-DEFERRED-FLOW.md).

## HC write/norm uninstrumented controls and complete raw preservation — 2026-10-04

Separate serial same-binary/current-original AR controls complete both arms/
controller0, all256 output IDs equal. At physical131072/output256/C1/KV8/chunk2048,
native/current-original prefill is1828.688/2345.349 and decode26.095/31.002 tok/s.
One pair and uncontrolled history do not establish a repeatable gain, MTP or
reactive benefit; complete performance acceptance remains open.

All four collections/independent postflights0 verify384/831/571/16 members;
every1802 member and all four transports verify locally. Both model archives
bind1352 raw fields,548 paired computed field hashes/sizes and256 actual sampled
tokens with zero statuses. The eight-byte token/status ABI is unchanged; an
initial local four-byte audit assumption preserves exit1 before correction.
Original849/prior421 sources, all seven preceding/current artifacts and reference
STOP/full configuration stay stable. GPU/lease are released; no job is live.

Frozen qualification excludes only the two additive unselected head API runtime
changes. The objective remains active: deferred branches/in-place buffers/final
readout, GDN/attention dispatch, batching/context growth/PLE read-ahead and CUDA
Graph selection remain, followed by the requested context/output/concurrency/
quality/performance matrix. Next integrate the already tested readout branch
and preserve complete original pending/buffer lifetimes. [Final phase receipts](DGX-HC-WRITE-NORM.md).

## Activated HC write/norm full128K numerical control — 2026-10-04

The same frozen qualified binary now completes native observer/current-original
controls and all three arms/controller0. All548 observed committed/equivalent
frontier fields,256 full248320-BF16 logits and256 output IDs match exactly.
Actual owner snapshots record6144 independent write/norm and6144 upmix enqueues.
Physical131072/context-capacity262144/chunk2048/output256/C1/KV8/I/O16/device
sampling/T0/seed1234/draft-off matches the preceding frozen workload. The final
pending original recurrent candidate is excluded at the equivalent late input
frontier131326; committed cache/PLE/history reaches131327.

Diagnostic observations total5154648640 bytes and are not performance evidence.
Separate uninstrumented serial controls are now running on the same source and
binary, after a fresh persistent-lease admission. Model raw collections and
independent postflights remain pending. Two unselected local head API differences
are still excluded from this frozen qualification. Deferred branches/buffers,
GDN/attention dispatch, batching/context growth and CUDA Graph selection remain,
followed by larger-context/output/concurrency/quality/performance acceptance.
[Model bindings and scope](DGX-HC-WRITE-NORM.md).

## HC write/norm GPU byte qualification — 2026-10-04

The original running job completes all12 arms/controller0 without restart or
numerical source changes. Its frozen432-source/197-runtime build preserves the
original five-mode private check and qualifies47 fields per control under
ordinary/ASan and all four CUDA tools. All60 guard cases per control preserve
sentinels and unread operands. Dedicated Debug/Release/ASan each pass14 CPU
fixtures with LSan enabled. Collection/independent postflight0 verifies278/279
retired owned identities; all384 archive members and282 raw original/C byte
witnesses verify locally.

Original849/prior421 sources, seven preceding binaries and reference STOP/full
configuration remain preserved. The two local runtime differences are only the
unselected additive readout API fromd2fb2c3; this qualification does not silently
cover changed source. Full128K same-binary capture now runs using capsule
6e3e37bd6ea91ef7, requiring548 fields,256 full logits/IDs and independent6144
upmix/write-norm submissions. No model/performance result is established yet.

The prepared performance gate's stale13-file prompt scope is corrected to the
actual11-file write/norm scope; thirty admission/activation predicate cases
pass. Its original refusal and initial predicate-harness exit1 stay preserved.
Collection now binds full numerical activation by report/source/binary hashes.
All five engine groups and larger-context/output/concurrency/quality/performance
acceptance remain open. [Scope and completed receipts](DGX-HC-WRITE-NORM.md).

## Final HC readout preparation — 2026-10-04

Pinned original `finish(logits=False)` still performs final HC readout before
skipping vocabulary projection; native `HEAD_NONE` currently seals without
either. The additive C17 readout-only head API prepares the original branch
without changing graph execution yet. It validates all canonical/profile loans,
submits guarded HC and mixed-only status validation, and preserves caller
descriptors. Existing full-head APIs and layouts stay unchanged. No inference
allocation, wait, thread or publication is added.

Three focused Debug and three ASan/UBSan CPU fixtures pass, including submission
failures, capacity/alias refusal, unchanged descriptors and no projection call.
The initial missing test header build preserves exit2; corrected builds/tests
all exit0. CPU fixtures perform no model arithmetic; local LSan stays off under
ptrace. These sources are absent from the frozen running write/norm capsule.
The same owned .158 compiler/container is verified live, with no terminal CUDA
result; numerical/model/performance arms remain pending. Readout graph wiring,
fresh GPU/model controls and all five remaining engine groups stay open.
[Contracts and source-bound records](DGX-HEAD-READOUT.md).

## HC write/norm GPU qualification preparation — 2026-10-04

Dedicated .158 now runs `native-hc-write-norm-qualification-r1` under the
unchanged persistent lease. Fixture capsule2c727eb02d343f63 and code capsule
d5339a383ab32513 preserve the previous421-source/192-runtime snapshot and build
197 runtime sources with exactly11 changed and five added runtime files.
The Debug, Release and ASan/UBSan CPU arms each pass14 fixtures; dedicated leak
detection is enabled. These are completed CPU controls, not GPU model evidence.

The CUDA build remains active. The owned CUDA compiler is observed consuming
CPU while generating HC variants; no terminal CUDA or numerical result exists.
The prepared oracle runs the unchanged original five-mode seed1927 check,
freezes seven inputs/20 outputs and independently replays the exact compiled
original with PTX/cubin/IR/SASS witnesses. The C diagnostic will compare47 actual
private inputs/released/fused outputs and60 guarded cases under ordinary/ASan
and four CUDA tools. These numerical arms are still pending.

Separate model observer capsule20d35133b525bf0d is prepared but not launched.
Its gate requires6144 actual write/norm selections independently of upmix,
all548 physical128K state/full-logit fields and all256 output IDs. A separate
uninstrumented control requires that same-source/same-binary gate first. The
fixed .158 helper now observes only recorded owned job/container identities
and bounded logs/process lists without modifying or restarting them.
[Completed CPU records and preparation bindings](benchmarks/2026-10-04/dgx-hc-write-norm-preparation/preparation.json).
Full numerical/performance and all remaining engine acceptance stay open.

## HC writeback/normalization candidate: local contracts — 2026-10-04

The complete original fused operator's five modes are translated in a new CUDA
candidate, with additive C17 checked loans and private seed1927 preparation.
Prefill rows>16 selects this path after a successful private check, independently
of upmix. Linear/attention model compositions skip repeated normalization when
selected; model-head behavior stays on the original separate readout path.
Startup borrows the admitted arena and temporary stream; inference adds no host
wait, allocation, thread or publication. Pending-branch/in-place stream reuse
remains separate conversion work.

Thirteen focused CPU fixtures pass Debug and ASan/UBSan. The private helper
covers59 operation failure boundaries, all five modes, released/fatal fallback,
delayed DMA isolation and four concurrent first callers. Contract fixtures cover
120 mode/shape/in-place cases. CPU fixtures execute no numerical model forward;
LeakSanitizer is explicitly off locally under ptrace. Initial configuration and
build failures, followed by two incorrect fixture expectations for permitted
H/HOUT aliasing and aligned address overflow, retain their actual exit codes.

No remote build, GPU test or new performance measurement is established for this
candidate. Checkpoint1fad07c remains the latest qualified GPU snapshot; its source
audit cannot qualify these changed sources. All five execution groups and final
large-context/output/concurrency/quality/performance acceptance remain open.
[Candidate contracts and local records](DGX-HC-WRITE-NORM.md).

## Activated C17 HC prompt integration — 2026-10-04

Original geometry/capability selection, private preparation and released fallback
are now connected in worktree source, with explicit composition contracts for
omitted UP and full canonical/tiled loan validation. Process-lifetime C17 device
cache holds no GPU/model loans; startup uses only the admitted working arena and
a temporary nondefault stream. Inference keeps existing credit/cancellation/
completion/publication with no new wait, allocation or thread.

Nine local focused CPU CTests pass Debug and ASan/UBSan; all recorded build/test exits0.
Private helper covers30 failure boundaries, mismatch/failed drain and concurrent
first callers. Model owner covers14 startup/two retirement failures, preserving
stream/arena/pin/handle until successful retirement. CPU fixtures are not model
inference; local LSan stays explicitly off under ptrace. The prior GPU source
audit refuses this changed build (exit1 preserved), without weakening its gate.

Fresh .158 qualification passes all11 arms, including three12-case CPU suites,
dedicated leak-enabled sanitizers, actual30-field frozen-original self-check,
six uninitialized-operand guard cases and four CUDA tools. Actual128K selection
records6144 submissions; all548 fields,256 full logits and256 IDs are byte exact.
Separate uninstrumented native/original controls measure prefill1788.386/2350.432
and decode25.880/31.019 tok/s, one paired AR trial. Complete conversion and
performance acceptance remain open.

Current421-source/192-runtime hashes and seven binaries verify. Four immutable
collections/postflights and every1665 local tar member pass, preserving original
849 sources, prior403 sources/six binaries, reference STOP/configuration and
GPU/lease release. A complete historical815-source/183-runtime audit is rerun
in an independently hash-reconstructed view; the current source is verified
separately without exclusions. Initial driver build125 and local audit failures
remain preserved. Five execution groups plus larger contexts,2048 outputs,
concurrency and quality remain. [Contracts, receipts and remaining gates](DGX-HC-PROMPT.md).

## Original private HC CUDA generator — 2026-10-04

C17 planner/checked spans and CUDA Philox mapping reproduce the original private
seeds2639/1927. All64 generated fields/counter transitions, six GPU weight-layout
planes and ten frozen unchanged upmix input fields are byte exact. All ten
corrected arms/controller pass, including leak-enabled dedicated ASan/UBSan and
four CUDA tools; four local ordinary/four ASan CTests pass. Initial125 FMA byte
failure and local ptrace LeakSanitizer failure remain preserved. Correcting only
the private generator's SDK FMA compilation restores the complete byte gate.

Collection/postflight and all356 local member hashes verify, with45/46 retired
identities. Original849/current403 sources and six production artifacts remain
unchanged; reference STOP/configuration and GPU/lease free are verified. Three
exact independent CMake additions do not link the candidate into the model.
BSD3/Apache2/MIT provenance remains explicit. Native self-check/output comparison,
owner selection/fallback, full original execution and performance remain open.
[Scope and source-bound proofs](DGX-HC-CHECK-RNG.md).

## Rebuilt HC loader model controls — 2026-10-04

Fresh native/current-original128K diagnostic controls match all548 fields,
including256 complete vocabulary logits, consumed prompt caches and equivalent
late linear inputs. All256 outputs match; all548 original hashes retain the
preceding control. The last pending original recurrent candidate is excluded.
Observer build/native-ASan/original arms/controller0; separate uninstrumented
native/original arms/controller0 retain256 outputs, with prefill1722.700/2338.477
and decode25.795/31.011 tok/s. These are one-trial AR controls, not causal gains.

All183 runtime/build hashes,403 sources and six qualified artifacts are stable;
shared C17 reactive/state/metrics sources are unchanged. Complete raw activations
and source-bound archive/member verification persist locally/remotely. Reference
STOP/configuration preserved, GPU/lease free. Prefill fusion stays unselected;
original eligibility/self-check/fallback and remaining execution branches must
be integrated before complete conversion/performance acceptance.
[Scope and receipts](DGX-HC-TILED-MODEL.md).

## Original HC tiled/fragment loading — 2026-10-04

The C17 weight owner keeps both original layouts from one checked source read,
with exact admission/staging accounting. All97 actual HC connections yield1164
byte-exact fields/866304000 bytes; selected GPU loads match108 fields/80076800
bytes. All14 corrected qualification arms/controller pass, including three11-case
CPU suites, full CUDA rebuild, actual host/device comparisons and four CUDA
sanitizers. Local8+8 CTests pass. The actual-model ASan driver links release
libraries; the separate CPU sanitizer suite instruments owner/packer lifetimes.
Initial125 capture-directory failure remains preserved without numerical claims.

All1224 archived members verify locally; collection/postflight0 verify250/251
retired identities, stable original849/prior391/new403 sources and preceding
five/new six artifacts. Reference STOP/configuration preserved, GPU/lease free.
Weights/view sizes require consistent static rebuild; numerical kernels, shared
C17 reactive scheduling, state and metrics retain their hashes. The fusion
stays unselected. New whole-model controls, original owner self-check/fallback,
complete execution and performance acceptance remain open.
[Exact scope and receipts](DGX-HC-TILED-LOADER.md).

## Original HC prefill upmix primitive — 2026-10-04

The separate C17/CUDA candidate reproduces the original tiled32×128/eight-warp
BF16 weight-FMA/ordered-MMA and stream mix. Actual unchanged original self-check
and six row shapes17/32/511/512/513/2048, with/without UP writes, match all30
output fields byte-for-byte. All ten leased build/CPU/original/C GPU/sanitizer
arms/controller exit0; native ASan/UBSan uses LeakSanitizer. Nonzero guard tests
protect uninitialized operands and leave outputs/status unchanged. Local three
ordinary/three ASan CTest cases pass; seven helper boundary refusals pass.

All66 raw input/output witnesses and110 archive members verify locally, with
41/42 retired identities, persistent original849/native391 source and five
production artifacts unchanged. Reference STOP/full configuration preserved,
GPU/lease free. CMake adds only an independent, unlinked candidate and fixture;
the full audit explicitly verifies these additions and the preceding build hash.
Tiled weight loading and original owner eligibility/self-check/fallback are the
next integration steps. No model selection, new performance result or complete
execution acceptance is claimed. [Scope and complete evidence](DGX-PREFILL-UPMIX.md).

## Full256 logits and equivalent128K states — 2026-10-04

All548 observed fields match byte-for-byte:146 committed prefill state fields,
72 late linear-layer input states,74 committed decode cache/PLE/history fields
and256 complete248320-value BF16 logits. All256 output witnesses also match.
Build/native-ASan/UBSan/current-original arms and controller exit0; native
LeakSanitizer is enabled. The179 production/build hashes and shared C17 reactive
contracts retain the qualified router checkpoint. The original pending fold is
observed at equivalent input frontier131326; its final pending candidate is
explicitly excluded. Diagnostic waits/copies are not performance evidence.
Broader quality, original execution branches and performance acceptance stay
open. [Exact coverage and source-bound proofs](DGX-STATE-LOGITS.md).

Both leased archival collections and independent postflights exit0, with1352
activation files, stable391 sources/five artifacts and4/5 retired identities.
Both per-arm archive downloads and all827/571 tar-member hashes verify locally
without extraction. Reference STOP/full configuration/image/mounts preserved,
GPU/lease free; raw sources/witnesses remain persistent on .158 too.

## Original router instruction rounding — 2026-10-04

The actual4K prefix investigation verifies layer35 attention and HC inputs
exact, then finds a differing routed MoE weight at row900/slot1 of the second
2048-row chunk. Router logits, expert picks, activations and slot outputs are
exact. On equal actual logits, original div.full.f32 removes the single weight
mismatch across22528 weights; ordinary CUDA division reproduces the failure.
One CUDA file restores the original exponential/division instructions before
BF16 weight rounding, preserving the other178 production hashes and shared
C17 reactive contracts. Debug/Release/ASan/UBSan each pass8 focused CTests;
CUDA build,12 synthetic MoE cases,24 GPU guard cases and actual-input exact
replays in Release/ASan/UBSan/four CUDA sanitizers pass. All13 arms/controller0.
Model4K recapture matches all921 observed fields including final logits, with
all three arms/controller0. Fresh128K capture matches all72 fields across12
attention layers and all36 native status words remain zero. A separate
uninstrumented256-output control matches both complete witnesses; native/
original prefill1720.745/2342.860,decode25.829/30.978 tok/s, one paired trial.
Prior failures remain preserved; full execution/performance acceptance stays
open. [Witnesses, rounding and scope](DGX-ROUTER-ROUNDING.md).

Collection/postflight verify4865 files,12 capsules,391 corrected sources and
278/279 absent identities, with the corrected five CUDA artifacts unchanged.
The archive SHA-256 and every4865 member verify locally without extraction;
raw proofs remain persistent on .158 too. Initial collection125 from a missing
redundant capsule-path field remains preserved; corrected collection/postflight0.
GPU/lease free, reference STOP/full configuration/image/mounts preserved.

## Original QSA64 and failed actual128K numerical gate — 2026-10-04

The score kernel restores the original64-block/four-warp CTA with eight register
row groups/query reuse. Only one of179 production/build files changes; all 178
other hashes, including shared C17 reactive scheduling/resource ownership, remain
unchanged. Debug/Release/ASan/UBSan each pass seven focused CTests. Build,
17 synthetic cases repeated under four CUDA sanitizers, and24 GPU mixed-mode
guards pass; all20 qualification arms/controller exit0. Synthetic1M geometry
is separate from model262144-context quality and memory-fit acceptance.

Both current-original full256-output controls pass:64-token prose with one
warmup/five measured trials and physical131072-token context with one paired
trial. All14 complete witnesses match. Short native/original median prefill
335.234/338.350,decode30.230/35.677 tok/s;128K prefill1723.176/2346.690,
decode25.898/31.136. Across-campaign native prefill increases7.64% from1600.903,
without a stable-gain, reactive-gain or full execution-parity claim.

Actual128K observations compare72 fields across12 attention layers. Only the24
count/sparse fields match; query, full consumed pooled prefix, F32 scores and
selected IDs differ. Both first outputs remain16. The earliest mismatching
block in these captured prefixes is652, covering positions2608–2611; this does
not locate the first complete-forward divergence. The strict quality controller
exits125. The original observer's initial wrong-stride assertion exits1 and is
preserved; correction uses65538 original score entries for262151 allocated
positions, while the native AR stride remains65536. Native observations are
reused with180 identical compiled source files and verified raw/binary hashes.

A separate replay of actual original query/key/score bytes matches all393216
F32 scores for native and original cubins, with unchanged pooled inputs. A
follow-up also matches all24576 original selected IDs/count/sparse flags at the
original position/context, under the same test modes. Release,
host ASan/UBSan with leak detection and all four CUDA sanitizers pass; all seven
arms/controller exit0. It loads no model weights and performs no CPU forward.
Thus scoring at these equal real inputs is exact while upstream long-context
numerical conversion remains open. No failed gate is replaced with token-ID
or tolerance acceptance. Next work must locate the upstream frontier and preserve
the original branches/fusions/buffer reuse before reorganizing.

Main collection verifies435 raw files, seven capsules and289 retired identities;
independent postflight checks290 including collector retirement. Actual-input
follow-up verifies62 files/five capsules and61 retired identities, postflight62.
Both archives/every-file local checks and final postflight-supervisor retirement
pass. GPU/lease free, reference STOP with full configuration/image/mounts preserved;
all evidence stays persistent. [Values, failures and provenance](DGX-QSA-LAYOUT.md).

## Original execution audit and one-to-one conversion gate — 2026-10-04

Static audit verifies all815 imported original files and all 179 qualified native
production/build sources. Saved short/128K original GPU logs show both prompt
HC fusions enabled after self-check, while native fusion excludes prefill.
Both original controls use five-slot eager MultiDecoder and zero decode graphs;
the outer graphs=True setting does not establish active replay. Missing native
graph replay cannot explain these particular compared controls. Batched/mixed
forward, matching memory growth/reuse and next-chunk PLE overlap remain open.
Numerical/full-ID equality does not accept one-to-one execution or performance.
[Source bindings, actual branches and acceptance order](DGX-EXECUTION-PATH.md).

The matched unchanged-binary CUDA profiles at64 and131072 prompt tokens each
retain256 AR outputs; all four full witnesses match the uninstrumented current
original. Both GPU pairs/controllers and corrected reporters exit0. In the
profiled128K prefill, native/original device windows are81.6811/55.3850 s and
kernel-busy unions81.4247/55.3097 s. QSA scoring and attention chunks contribute
17.4392 s of the26.1150 s kernel-busy difference. Source QSA tiles differ8/64;
native also has extra stream writebacks and serial rather than original multi
decode dispatch. Profiling locates gaps, without causal ablation or throughput
acceptance. The initial wrong-axis analyzer exit1 remains recorded.

Collection/archive/every-file local verification pass50 raw files and six
capsules; independent postflight verifies61 absent owned identities including
collector retirement and all four qualified CUDA artifacts. Sources, numerical
binaries and shared reactive contracts remain unchanged. GPU/ACPI peaks76/86.9 C,
minimum recorded firmware margin10 C, zero violations. GPU/lease free, reference
STOP with complete configuration/image/mounts preserved; all evidence persistent.

## Original PLE dispatch and complete short/128K output parity — 2026-10-04

A full GDN1 frontier trace localizes the first changed projection at 119, with
exact incoming state/history; the expanded PLE capture finds the changed value
projection and preceding tail differences. Original target160 selects PLE
key/value split-K 1/4; the preceding native target192 selected 2/8. One C17
shape-policy correction restores this order while retaining the output8
override and explicit HC32 path. All178 other production hashes, numerical
kernels and shared reactive contracts remain unchanged.

Debug/Release/ASan/UBSan each pass 9 focused CPU tests on .158. CUDA builds and
30 synthetic QMM/24 mixed-mode guard cases pass ordinary/memcheck/initcheck.
At161 all 1534 observed fields and 248320 BF16 logits match the original,
including all six packed PLE weight planes. Every one of 873 GDN1 frontier
fields across 97 steps is exact. No diagnostic timing is used as performance.

Uninstrumented resident AR matches all 12 full 256-output witnesses at 64 prompt
tokens and both full witnesses at 131072 prompt tokens. Short native/original
median prefill 330.00/338.91, decode 30.13/35.98 tok/s; fresh128K single paired
prefill 1600.90/2341.08, decode 25.81/27.91. Performance remains below target.
No reactive speedup or complete modern2048-output/depth/concurrency/provider
acceptance is claimed; MTP/vision remain with their other fork. The next step
is profiling GPU stages and host gaps against the now-equal original output.
[All values, dispatch and contracts](DGX-PLE-DISPATCH.md).
Final collection verifies 19,001 raw files and 13 capsules; independent postflight
verifies 514 absent owned identities including collector retirement, all observer/
qualified/parity executables, reference STOP/configuration preserved and GPU/lease
free. Archive and every extracted hash pass locally. GPU/ACPI peaks 77/88 C,
minimum firmware margin 8 C, no monitor violations. All evidence stays persistent.

## Exact second decode; late recurrent frontier localized — 2026-10-04

Expanded diagnostic observers compare1,513 computed fields per native/current
original step, including all48 MoEs/writebacks and all36 DeltaNet replay inputs.
All179 qualified production hashes stay unchanged. At positions65/66 every
observed field and all248,320 BF16 logits match. Observed committed recurrent
states of the first two linear layers are exact; expanded position65 also
preserves every prior first-decode captured file.

At position161 the preceding97 output IDs match and both observers reproduce
their complete controls. The first linear layer's state remains exact; the
second's incoming state has394,826/786,432 exact values, RMS2.0323219808411e-7
and maximum3.0562980100512505e-5, despite exact convolution/projection/current
replay inputs. Its output, HC003 and MoE001 are the first differences in their
respective observed categories. Selected logits RMS0.0508238180908109, max0.3125.
This locates prior-round drift, not yet its initiating operation. Complete
output quality-controller125 at ordinal97 and performance acceptance stay open.

Two observer builds and five native/original GPU pairs pass, with three pairs
reusing verified executables and identical compiled sources. Shared C17
credit/readiness/cancellation/completion remains in inference, independent of
HTTP. Observer waits are diagnostic only; no reactive speedup or production
shared-provider completion is claimed. All paths stay persistent on dedicated
.158, reference STOP; collection and independent artifact checks follow each
retired controller. [All fields and source identities](DGX-DECODE-FRONTIER.md).
Final collection/local hashes verify 15,359 files and 12 source capsules.
Independent postflight verifies 286 absent owned identities including collector
retirement and all five observer executable bindings. Reference configuration
is preserved, GPU/lease free; GPU/ACPI peaks 64/62.3 C, minimum firmware margin
22 C, no violations. No production numerical or reactive source changes.

## Independent native MoE policy; exact first decode — 2026-10-04

Equal-input observation identifies the first decode difference in expert
arithmetic: input/router/selected IDs/weights match, gate/up differs and native
pairs use FP32 while complete v0.6.1 uses BF16. The original multi-decoder's
independent `moe_prefill=True` flag selects grouped arithmetic in base-model
decode. Three C17 production sources now preserve that policy without
changing HC/GDN/attention mode, kernel arithmetic or public ABI layouts.
Existing layouts and writebacks derive the correct pair allocation/dtype.

Debug/Release/ASan/UBSan each pass8 focused CTests. Ordinary GPU guards,
memcheck and initcheck each pass24 cases across all four surrounding/expert
mode combinations. First-decode native/original GPU arms and controller exit0:
all897 computed fields and all248320 position65 logits are bit-exact, including
all10 first-MoE/writeback fields. The preceding observer assertion1/controller125
and fixture compile2/controller125 remain separate preserved failures.
One warmup plus five256-output trials per backend subsequently complete with
both GPU exits0 but quality controller125: all native/current-original pairs
first differ at ordinal97, the98th output. Observed TG30.2906/36.0931 and
prefill-to-sample340.3902/343.4573 are quality-unqualified64-token controls,
not accepted native performance. Subsequent decode/persistent-state isolation
remains work; current evidence does not identify its operator. Shared C17
reactive demand, cancellation, retirement and thread counts are unchanged.
Collection verifies2921 files/11 capsules/393 absent identities; independent
postflight checks394 including the collector. Archive/every-file local hashes
pass; reference stopped/configuration preserved, GPU and unchanged lease free.
Current GPU/ACPI peaks63/70.4 C, minimum firmware headroom25 C, no violations.
[Dispatch facts, provenance and acceptance scope](DGX-MOE-POLICY.md).

## Exact captured native prefill; decode gate retained — 2026-10-04

Equal-input GPU normalization reproduces the previous one-value HC mismatch.
Final original SASS uses one FP32 FMA of total, rounded reciprocal and epsilon;
its pre-optimization PTX division/addition alone was insufficient. Standalone
and fused native down now preserve that machine instruction. All655360 BF16
outputs and20480 F32 sums match, with scale/packing/projection/writeback exact.
The component build plus12 GPU arms and isolated build plus three GPU arms
pass, including memcheck/initcheck/racecheck. Public ABI, shared C17 demand,
guard/completion ownership, allocations, waits and inference threads are unchanged.

Complete64-token native prefill now matches all1070 retained fields, all1394
fresh historical fields and all1297 current-v0.6.1 computed fields. The first
eight HCs/three DeltaNets retain every prompt row, later fields the last row;
all248320 initial BF16 logits are exact. This is not full-state, long-context
or complete sampled-decode acceptance. A warmup plus five256-output AR requests
per backend finish with both GPU exits0 but quality controller125. Paired
native/current-original sequences first differ at ordinal20; the historical
original also differs from current v0.6.1 there and is kept separately.
Position84 logits differ after20 identical outputs (RMS0.249956/max1.5), so
the first-decode activation gate follows. Timing observations are explicitly
unqualified; no numerical failure is relabelled as performance acceptance.

Collection verifies4475 files,426 retired identities and12 capsules. Independent
postflight checks427 identities including collector retirement; archive/every
file verify locally. GPU/ACPI peaks62/69.6 C, firmware headroom22 C, no violations.
Reference remains stopped/configuration preserved; evidence stays outside`/tmp`.
[Values, source identities, failures and open gates](DGX-HC-NORM.md).

The first-decode follow-up completes both GPU arms/controller0 and887 computed
field comparisons. The first two HCs, embedding and first DeltaNet match;
the first MoE residue differs before PLE. HC002's subsequent H has8591/10240
exact values. Position65 logits already differ despite the same sampled token.
MoE versus its writeback still requires equal-input isolation. Separate source
capsule8a502f5b36649d98 verifies382 files, preserving179 runtime hashes.
Collection/local hashes verify1910 raw files; independent postflight checks169
retired identities including the collector and confirms GPU/lease free and
the stopped reference preserved. [All fields](benchmarks/2026-10-04/dgx-first-decode/summary.json).

## Native BF16 branch FMA and complete-forward capture — 2026-10-04

Both unchanged complete originals reproduce all 1,297 comparable captured
fields on the fixed 64-token AR prefill; the historical run also reproduces
all 1,070 retained original fields. Nine first DeltaNet intermediates and
the output projection/packed weights are exact. Cached original compiler
artifacts identify one BF16 FMA where native writeback used two rounds.
The corrected native H/PSS now match, including affine and borrowed-branch
controls. One build plus 12 GPU operator/sanitizer arms and the isolated
projection build plus three GPU arms pass. The independent oracle's initial
FP64-to-FP32-to-BF16 double-round failure and an original manifest-case
preflight failure remain recorded with their actual exit codes.

The complete native 48-layer capture completes successfully but remains
numerically nonidentical: the second HC has one differing normalized BF16
value while H/PSS and its mixed output match. Further later-stage differences
remain. Initial-position logit RMS 0.168051 is diagnostic, not sampled-output
acceptance or performance evidence. No inference wait, allocation, thread or
change to C17 reactive credit/completion ownership is introduced.

Collection verifies 5,826 files, 434 retired recorded identities and 13
immutable capsules; independent postflight and all local archive/file hashes
pass. GPU/ACPI peaks 61/60.2 C, minimum firmware margin 25 C, no violations.
GPU and lease are free, reference remains stopped, sources/evidence persistent.
Next: equal-input normalization/later-stage diagnosis, full sampled-output
parity, then matched native performance and production shared-client binding.
[All values, qualification and failures](DGX-HC-BLEND.md).

## First native HC equals the original GPU capture — 2026-10-04

The native original-weight64-row HC now matches all11 retained original GPU
fields bit for bit, including its2560 partial sums and655360 normalized
values. The C17 input/weight loader is unchanged. CUDA now follows the
original adjacent-four sequential accumulation and warp layout; standalone
and fused normalization use the original explicit div.full/epsilon/sqrt.approx
instructions. Both audited historical and v0.6.1 compiler artifacts show that
instruction sequence. No host allocation, synchronization, thread or change
to the shared reactive lifetime/credit contracts is introduced.

Source capsuleff9f2a4b34632a2c verifies369 files. The native build and12 GPU
arms pass, including exact independent writeback oracles, model decode/prefill,
the actual first HC capture and memcheck/initcheck/racecheck. Original capture
equality remains bit-exact; nonlinear BF16 criteria are unchanged. The FP64
sum bound reflects the stated arithmetic depth. The initial missing-profile
build failure, intermediate downstream mismatches and host inspection failure
remain separate evidence. This is component qualification, not complete new
model inference, performance parity or a reactive speedup.

Final collection verifies253 raw files,192 recorded identities absent and9
immutable capsules. Independent postflight verifies retired qualifier/collector,
GPU free, persistent lease available and the stopped reference preserved.
GPU/ACPI peaks46/55.4 C, minimum firmware margin50 C, no violations. Sources
and evidence stay persistent. Next: complete48-layer capture, sampled-output
parity and matched native performance. Native MTP/vision remain with other forks.
[Exact values, source identities and failures](DGX-HC-ORDER.md).

## Shared C17 demand in complete numerical inference — 2026-10-03

The shared C17 `lie_round` now gates the complete original TensorFold numerical
admission/round calls, retains early confirmed first-token output and holds a
separate lifetime pin until the provider window retires. Partial credit stages
confirmed residual output without reducing MTP depth or truncating the model
window. The upstream token-message queue is replaced by bounded C frames;
original numerical, loading, memory and batching methods remain unchanged.
No C thread is added; one original numerical worker remains. This experimental
ABI2 adapter is distinct from the production shared-core job provider.

Dedicated .158 completes37 groups/61 requests per resident arm. All122 full
sequences equal original HTTP IDs through64K; zero/partial-demand controls add
14 exact prefixes. All four arms/controller exit0. Checked zero-demand admission
dispatches remain0. Original/reactive prose C1 decode53.63/53.53, code64.96/65.01,
fresh64K prefill2404.78/2445.57 and occupied64K decode44.70/44.90 token/s.
Observed differences are small, without an established reactive speedup.
The read-only observer retains10 total-Linux-task snapshots, not GPU worker
counts. C2/C4 original numerical batching and whole-batch head-of-line blocking
remain distinct from a new reactive scheduling gain.

CPU Debug/Release/ASan/UBSan each pass8 focused CTests. Latest eight integer-only
cases use the actual original scheduler and cover full/partial/zero demand,
concurrency, thrown/per-stream errors and refused admission. A preceding
Release error-retirement race retains CTest8/controller125 while Debug/ASan
pass. Refused or cancelled admissions never entered the decoder's live/drop
lists; registrations now retire after all request futures are quiescent, before
their C flows are freed. The original GPU numerical implementation is untouched.
The first GPU controller's validator-key failure also retains125 separately.
Actual upstream types remain adapter-local. [Results and limits](TENSORFOLD-REACTIVE.md).

The corrected adapter's ten full-ID C1/8K/64K follow-up requests also pass,
with both controller/container0. Final collection verifies299 raw files,
211 recorded identities absent and13 immutable capsules; independent postflight
verifies collector retirement, lease available, GPU free and the stopped
reference preserved. Main GPU/ACPI peaks73/84.1 C and headroom11 C, no violations.
CSV, all distributions, four exported SVG/PNG graphs and preserved failures
are linked from the full comparison. Sources and evidence remain outside `/tmp`.

Autonomous C17 numerical conversion resumes against the fixed complete-path
baseline. Read-only analysis of saved native/original GPU captures identifies
the first HC FP32 reduction-order difference on equal embeddings; all28,800
conditional original partial/group sums reproduce exactly with the original
adjacent-four accumulation. This diagnostic is not CPU model inference or a
new GPU/performance qualification. Next is the numerical kernel GPU oracle and
complete-forward parity/performance gate. Native MTP/vision belong to other forks.

## Complete v0.6.1 C entry and pinned original parameters — 2026-10-03

The experimental complete-path C boundary is now ABI2 and selects the full
v0.6.1 import by default, retaining v0.3.6.3 as an explicit historical control.
The original engine/recipe pins and sole official patch are verified before
weights. A checked first-party profile fixes the default five262144 windows,
int8 KV, vision, MTP6/0.60, SSD PLE, copy lookup and2048-row prompt chunks;
default CLI sampling is T1/top-k20/top-p0.95/seed1234 with drafts enabled.
No upstream numerical, batching, scheduler, loading or cache implementation is
rewritten. This remains delegation through C, not autonomous C17 inference or
production reactive-provider integration.

The benchmark supports a resident mixed workload plan and distinct physical
input files per trial. All geometry is checked before model initialization.
Native .158 Debug/Release/ASan/UBSan each pass3 focused CTests, including40 CLI
refusals,8 version/vision/draft transfers,2 sequence transfers,2 plan transfers
and10 fan/firmware fixture cases. An initial extra-field parser failure retains
CTest8/controller125. The corrected initial GPU arm retains36 completed full
HTTP token witnesses with MTP counters, then stops at a failed fan-status read
(supervisor125/container137), with the GPU retired and pinned reference stopped.
The latest profile corrects prefill-chunk versus allocated workspace reporting;
bounded fresh status rereads apply only to identified busy/interrupted transport
errors, retaining diagnostics and refusing unresolved/invalid/inactive readings.
Neither firmware limits nor fan settings change.
Four additional .158 metadata fixtures pass, distinguishing modern converged
scratch from actual chunks and preserving the legacy source's different field
layout. This follow-up changes metadata only, not the v0.6.1 numerical path.
The [CPU receipt](benchmarks/2026-10-03/tensorfold-v061-c-entry/cpu.json) retains
both scopes without claiming GPU readiness.

The repeated leased C/direct-Python campaign includes100 requests per entry:
the original short controls, separate16-output pure-prefill controls at
8K/16K/32K/64K and added2048-output occupied-context controls. Both arms and the
controller now exit0; all200 full sequences equal the qualified original HTTP
IDs. Imported modules, numerical source and profile values match. Decode median
differences are -1.08% to +0.17%; pure16K/32K/64K prefill differences are
-2.33%/-0.77%/-0.10%. The first8K prefill difference is -9.67%; the completed
reverse-order fresh8K repetition gives4.5481/4.5471 s and -0.022% for the original
summary instruction, -0.016% for the added long instruction. All14 repetition
IDs remain exact, source/profile unchanged, both arms/controller0. The first
campaign remains separate; no cause of its8K variation is asserted. Complete
C-entry baseline performance continuity is accepted at these tested points.
Integration into the shared core now begins. 262144 is the
prompt+reply window; the maximum completed physical prompt here is65536.
Collection verifies114 raw files,65 owned identities absent, five capsules
unchanged, lease free/GPU free/reference preserved and a separate collector
retirement postflight. GPU/ACPI peaks73/84.4 C, minimum headroom12 C, no thermal
violations. [Complete matched values and graphs](TENSORFOLD-C-ENTRY.md).

The shared C17 `lie_round` component preserves complete numerical windows while
crediting only confirmed output. At most quantum-1 confirmed IDs remain staged;
another numerical step waits for their consumption. Empty completed prompt
pieces refund credits without false termination. The helper creates no threads
and exports through the headless core, independent of HTTP/model/platform.
.158 Debug/Release/ASan/UBSan each pass7 focused CTests for windows, existing
flow/generation and complete-boundary/metadata/thermal fixtures. Initial missing
metadata fixture retains CTest8/controller125. Numerical round hooks and the
production shared-core job binding were not yet connected at this checkpoint;
the baseline GPU results above did not use this helper. The subsequent
numerical-round integration is qualified separately at the top of this file.
No measured reactive speedup is claimed.
Final collection verifies158 raw files,130 owned identities absent, eight
source capsules unchanged and collector retirement/lease/GPU/reference state.
[Core window contract and CPU qualification](ROUND.md).

## Current complete TensorFold reference before conversion — 2026-10-03

The corrected owner-supplied TensorFold recipe pins v0.6.1. All814 engine and27
recipe files are independently imported; only the default official patch is
applied without fuzz, yielding815 engine files. Original Apache/MIT/third-party
notices are preserved. The complete original HTTP/GPU cycle passes on
.158 before conversion resumes: 139 requests, 56 full greedy ID comparisons,
tool/image checks and the original 62.9K needle. Prose/code-reasoning C1 medians
are 53.83/65.31 tok/s; fresh 64K prefill is 2443.29 tok/s. Additional
2048-output occupied-context tests pass, three per point through64K; median
64K prefill/decode2425.78/44.07 tok/s. These use original TensorFold HTTP, not
the C entry or owned port. Original and added workloads are separated. Historical headline parity is not claimed. Production numerical/runtime code is unchanged;
the v0.3.6.3 reference remains preserved. See [source and qualification gate](TENSORFOLD-V061.md).
The superseded uncommitted vLLM import is removed from active source and retained
under ignored evidence; no vLLM runtime, GPU run, installation or commit occurs.

## Shared CUDA sampling and forward parity diagnostic — 2026-10-03

Owned CUDA sampling is connected through asynchronous execution ABI3 and the
shared C17 generator. Eligible greedy/top-k1..64 requests copy an immutable
eight-byte result instead of the 496640-byte vocabulary row. Full host fallback
preserves other valid settings. Fixed budgets, same two completion stages,
credits, cancellation, accept/discard and retirement remain in the core.
Benchmark `--sampling host|device` and report backend continuity expose the
control without HTTP-owned engine behavior.

Native .158 Debug/Release/ASan each pass 7/7 focused CTests; fresh full CUDA build,
2160 synthetic host/device vectors, generation/session GPU checks and bounded
sanitizers pass. All 26 original-model requests through 128K preserve full
native host/device IDs. Short prose medians give 29.87/29.83 decode token/s;
8K gives 28.21/28.68. One 128K pair gives 25.07/27.84 decode and
1575.53/1585.22 prefill. No stable short-context or causal reactive gain is
established; the long observation needs repeats.

Sampled prose differs from upstream at output21, already with host sampling.
Capturing original/native GPU BF16 logits at absolute position84 after identical
history gives max difference2.375/RMS0.333436. Applying the unchanged upstream
draw offline to each row reproduces native2582/original1144. Forward numerical
parity is therefore open, independently of the GPU sampler. Greedy counting
matches all256 original 128K IDs but does not close prose quality acceptance.

Two CPU compile failures exit2; exhaustive racecheck is stopped under owned
process control, supervisor125/container137. Corrected native builds and actual
T1/K64 bounded racecheck pass without rewriting prior receipts. Postflight at
1791035724779671775 ns verifies 151 files, 387 owned identities absent, collector
absent, all five capsules unchanged, lease available, GPU free and reference
stopped/configuration preserved. Model GPU/ACPI peaks75/86.4 C, minimum GPU
headroom10 C, no violations. No tuning, installation, deployment or .157 action.
See [full values, chart, diagnostic and limits](DGX-NATIVE-SAMPLING.md).

Next: locate the first forward activation/state difference, retain the complete
original optimized path and close numerical/performance gates. Native shared
batching/prefill, next-chunk PLE read-ahead, graph replay and tokenizer/shared
HTTP binding remain; custom MTP/vision remain with the other fork.

## Full-output AR/speculative controls — 2026-10-03

The same qualified source/executable/settings/prompt/seed and 256-output cap now
have AR controls through the C17 entry, changing only the request's draft flag.
Prose medians are 35.069621 AR /55.657664 speculative token/s, five measured
trials after one warmup. Predictable counting at 131072 physical IDs gives
31.811647/102.868931 decode and 2237.467962/2152.719996 prefill token/s in one
observation each. Every full 256 output ID agrees between modes, including the
sampled prose sequence. Across both campaigns all 21 sequences agree within
their workload. Observed mode differences retain separate serial-window,
temperature/JIT/filesystem and MTP-versus-lookup attribution limits.

Both control models/window exit0; no rebuild/source change. At 1791029967593587484 ns,
postflight verifies four owned identities absent, the same lease free, reference
stopped and GPU free,26 control files verified and 61 earlier speculative records
unchanged. GPU/ACPI peaks75/86.3 C with minimum driver headroom 9 C, no violations.
See [full counters, times and mode-control plots](TENSORFOLD-DECODE.md#ar-controls-with-the-same-256-outputs).
This fixes the original fast/serial baselines before conversion; final owned
C17/reactive execution and custom MTP/vision remain open.

## Complete speculative baseline and explicit draft mode — 2026-10-03

Both benchmark entries now accept `--drafts on|off`, passing the already
supported request flag to the unchanged imported engine. Default off preserves
the AR baseline. Native Debug/Release/ASan each pass three focused CTests,
including 18 refusals and four successful CPU-fixture draft-mode transfers.
The model/scheduler/numerical source is unchanged; no custom MTP implementation
is introduced into this fork.

Short prose (64 physical IDs, thinking on, temperature1, seed1234, C1, MTP6,
confidence0.6, prompt lookup on) completes one warmup plus five measured
256-output trials per entry. Decode medians are 55.578131 direct / 55.657664
C17 entry token/s, with overlapping ranges. Each trial accepts149/263 drafts,
106 rounds, 2.405660 outputs after first per round and zero cached-prefix tokens.
The 128K predictable counting prompt completes256 outputs per entry in one
observation: prefill2155.189137/2152.719996, decode102.730298/102.868931 token/s;
217/227 accepted,38 rounds,6.710526 outputs after first per round, cached0.
All14 complete sequences match between entries within each workload; the long
greedy prefix also matches32 qualified AR IDs. The counting result is not
long-context prose or an isolated MTP/lookup/context effect.

The 31 token/s reported previously used AR/drafts off and32 outputs. This
campaign exposes the original fast configuration, without equating differing
workloads to the recipe's62.4 prose headline or the separate vLLM/NVFP4 recipe.
See [all timings, counters, charts and limits](TENSORFOLD-DECODE.md).

Initial generic-tokenizer preparation fails before any GPU model arm
(container1/controller125); the original CUDA renderer/tokenizer correction and
all four model arms/window exit0. Failures remain retained. Final postflight
verifies140 identities absent, both checked capsules unchanged, the lease free
and61 collected files by hash. GPU/ACPI peaks77/87.7 C, minimum GPU headroom8 C;
all777 observations have no violations,182 record maximum fan power. TensorFold
HTTP stays stopped throughout, with full identity/configuration/mounts preserved.
The complete-path numerical baseline is fixed; autonomous C17/reactive ownership,
native MTP/vision, repeated context/concurrency and shared clients remain open.

## Complete-path 128K baseline and fan telemetry — 2026-10-03

Both unchanged imported-engine entries complete 131072 physical prompt tokens
and 32 greedy outputs at C1. Direct Python gives 58.336843 s prefill / 2246.813405
token/s and 30.854286 decode token/s; the C17 entry gives 58.519353 s / 2239.806041
and 30.964514 token/s. One observation per entry, no request warmup, drafts off,
zero reused-prefix tokens. The two sequences and the earlier owned C17/CUDA
128K sequence match. Native Debug/Release/ASan each pass three focused CTests.
This is delegated AR evidence, not native C17 or MTP-enabled target parity.

The owner directs observing installed dynamic fan power rather than rejecting
every ACPI reading above 85 C. The explicit read-only fan/firmware profile
continues at 12/12 with a 0.5-second polling target. GPU/ACPI peaks are 75/87.8 C,
minimum GPU headroom 9 C and no recorded policy violations. The rejected old
128K attempt preserves supervisor/window125 and actual model0 with32 outputs;
the earlier incomplete-output status is corrected. Model sources are unchanged.
See [all values and charts](TENSORFOLD-PATH.md#128k-complete-path-baseline) and
[telemetry contract](SPARK-THERMAL.md).

New window and model exits0. Final collection verifies139 recorded identities
absent, both capsules unchanged, the lease free and63 files by hash. The reference
was restored unchanged under the preceding policy. The owner then supersedes
automatic restoration: TensorFold stays stopped between experiments and starts
only when required for tests. The subsequent idle-stop receipt exits0 and
verifies GPU free and reference configuration preserved.

The additional owner-supplied Spark repository uses vLLM/NVFP4/MTP3, not the
imported TensorFold MLX4/int8 path. Its decode figures and TensorFold's published
62.4 token/s both use speculative generation and different workload protocols.
Next baseline work exposes AR/MTP selection and measures the unchanged original
speculative path. Custom MTP/vision porting remains with the other fork; final
C17/reactive ownership, repeated context/concurrency and shared clients are open.

## Complete TensorFold path before conversion — 2026-10-03

The owner explicitly requests importing and testing the complete path before
reordering it. Incremental numerical rewrites are paused. The independent
official import contains all362 original source/license/project files and
applies the recorded eight recipe patches, yielding373 hashed files. The
separate opt-in C17 entry embeds that full engine; the unchanged GPU kernels,
packing, native batching, scheduler, PLE SSD pipeline and sampler remain
upstream-owned. This delegation does not complete C17 model/reactive ownership.

Native Debug, Release and ASan/UBSan builds each pass two focused CPU CTests,
including14 CLI refusals. Process-lifetime interpreter/daemon ownership and
the embedded fixture's disabled leak detection are explicit. The original-model
direct-Python/C17-entry comparison completes with all12 sequences matching32
reference IDs. At8K/C1, five measured trials after one warmup give medians
2575.953/34.419 and2569.499/34.328 token/s. Observed differences of−0.25%/−0.26%
have overlapping ranges; the unchanged full path retains this baseline. First
startup includes cold JIT and is not comparable to the warmed second startup.
Internal timing excludes outer C argument/JSON transfers.

All corrected model/window exits0; initial import-root and snapshot bind-mount
failures remain preserved. The pinned reference returns healthy/idle and
unchanged. Final postflight verifies140 recorded identities absent,1110 source
files unchanged, the same lease free and58 collected files by hash. GPU/platform
peaks70/81.3C. See [all values, chart and limits](TENSORFOLD-PATH.md).
Long-context/concurrency, final C17/reactive ownership and shared-client binding
remain open; MTP/vision custom implementation remains with the other fork.

## HC decode fusion in the complete engine — 2026-10-03

The C17-owned dispatch now uses three kernels for eligible decode rows≤16,
preserving five-stage prefill/larger/generic fallback and every intermediate.
All41 native arms pass, including focused Debug/ASan3/3,16 synthetic/10 original
HC-weight cases, guards, graphs, resident fixtures and CUDA sanitizers. Fused and
decomposed intermediates match exactly; all13 full-model sequences match32 IDs.

The original8K/C1 repeated medians are1997.050→1991.581 prefill and
28.538→28.159 decode token/s. No throughput improvement is established.
The candidate trace confirms fusion but shows substantial fused-kernel cost.
The preceding baseline trace has6014 more calls; it is a different campaign,
not matched causal performance evidence. Reactive ownership, ABI, state,
metrics and thread counts remain unchanged. See [complete report](DGX-HC-FUSION.md).

All model/window exits0; TensorFold is restored healthy/idle and unchanged.
Postflight verifies90 owned identities absent, two immutable capsules, the lease
free and220 collected files by hash. The full port/performance target is still
open. Next work is profile-guided full-engine tuning, GPU sampling/graph replay,
native batching/shared workspace and tokenizer/HTTP binding, followed by the
repeated context/concurrency/client matrix. MTP/vision remain with the other fork.

## Exact HC writeback tree in the complete engine — 2026-10-03

The last five PSS levels now use one warp with the same FP32 pair order;
four-stream block barriers fall 40→20 without changing ABI, thread ownership,
launch count or reactive flow. The same new test objects pass against old/new
HC libraries at six geometries up to 2048 rows, including mixed exponents,
exact PSS/output, guards, in-place and graph checks. Native focused Debug/ASan
3/3, complete HC/guard/graph/resident fixtures and CUDA sanitizers pass.

At original 8K/C1 with fixed 16 I/O workers, one warmup and five measured fresh
sessions per arm give medians 1986.795→1999.399 prefill and 28.180→28.609 decode
token/s. This is a small observed difference, not a stable gain or parity claim.
All 13 sequences, including the separate single profile, match 32 reference IDs.
The profile assigns writeback 0.409 s of 4.108 s prefill and 0.014 s of 1.088 s
decode; dense/grouped projections remain larger costs. See
[full results and chart](DGX-HC-WRITEBACK.md).

Two relink-script failures and window exit 125 from v1-profile record reporting
are retained. All original model arms exit 0; independent strict collection
exits 0 without rerunning inference. TensorFold is restored healthy/idle and
unchanged. Final postflight verifies 69 identities absent, two immutable
capsules, the lease free and 192 collected files. MTP/vision remain with the
other fork. Fused HC, GPU sampling, native batching/shared workspace and
tokenizer/HTTP binding remain; the full port/performance target is still open.

## Resident whole-model trials — 2026-10-03

`--warmups`/`--repetitions` now keep one loaded weight owner and fixed I/O pool,
recreating/draining every session's KV/GDN/ngram/generator/flow state between
trials. The explicit CUDA v2 contract separates startup from trial timing and
stops on failure. The reporter retains all samples and one shared prompt,
validates complete ordered campaigns, and computes measured per-peer medians
without counting warmups or conflating generation wall with decode.

All18 original8K/C1 trial sequences match the reference. Five measured trials
at1/16/64 I/O workers give prefill1997.920/1995.162/1991.177 and decode
29.622/28.654/28.341 token/s medians. More workers show no warm-throughput gain
on this repetitive workload; preceding single-observation gains cannot be
generalized. Filesystem/GPU/allocator warming is uncontrolled, while KV state is
fresh. Default16 is retained pending broader workloads.

Native Debug/ASan41/41, synthetic CUDA and bench memcheck/initcheck pass. Final
focused Debug/ASan checks pass2/2, including19 report cases with2 optional plot
skips; actual CPU-stub/GPU-fixture records ingest correctly. Initial build exit2
and collector exit1 remain preserved and corrected, without a model rerun.
All model/window exits0; TensorFold returns healthy/idle with full configuration
and canonical mounts preserved. Postflight verifies62 identities absent, four
immutable capsules, the lease free and180 collected files by hash. See
[all timing rows, startup, figures and limits](DGX-RESIDENT-BENCH.md).
MTP/vision remain with the other fork. Numerical fast paths, GPU sampling,
native batching/shared workspace and client binding remain; the overall target
is unmet. No new long-context or matched TensorFold performance is qualified.

## Fixed C17 PLE pool and whole-model comparison — 2026-10-03

A shared, precreated 1..64-worker I/O pool now dispatches bounded affine4 read/
scatter batches while one inference owner continues the existing reactive flow.
All started reads drain before result publication or scratch reuse, including
failure/cancellation. The pool retains deterministic errors, join recovery and
buffer loans; weight geometry owns no scheduler. `--io-workers` and JSONL/CSV
metadata expose worker count and 512 KiB requested stacks, included in planning.

Native Debug/ASan suites pass 41/41; focused follow-up tests pass in both modes
(14 Python report cases, one optional plot skip). Original sparse PLE bytes and
statistics match at 1/16/64 workers. Complete synthetic GPU session/generation/
bench and session/generation memcheck/initcheck pass. The Release model is built
afresh from capsule8b0544c96d013392; follow-up capsule56ed32e52a7d6742 changes only
reporter/tests/docs, with production hashes unchanged.

At 8K/C1, the same binary measures 1781.327289 / 1983.577219 / 1993.593645 prefill
and 21.749929 / 26.952092 / 27.461912 decode token/s at 1 / 16 / 64 workers.
All output IDs agree. One observation per configuration; default16 remains
pending repeats. The separate trace confirms 16 concurrent preads and overlap;
PLE decode gaps fall from the preceding trace's 229.806 to 67.005 ms, while kernel
time is nearly unchanged. This measures I/O policy within the reactive engine,
not a new inference thread or a general reactive speedup.

All model arms exit0. Controller exit125 from the final Docker Mounts comparison
is retained; eight subsequent read-only checks verify the unchanged reference
healthy/idle. The missing failing inspect payload prevents reconstructing the
transient difference. A separate analyzer path error is also retained and fixed
without rerunning inference. Postflight verifies 144 files, 56 owned identities
absent, two capsules intact and the lease free. See [results](DGX-PLE-POOL.md).
MTP/vision stay with the other fork; complete fast paths, native batching, shared
clients and repeated long-context performance remain open.

## Vector cache loads in the complete model — 2026-10-03

The CUDA attention path now reads sixteen adjacent channels per thread, with
one int8 vector/scale or two BF16 vectors, and packs shared-memory writes.
Four-byte borrowed views preserve their fallback. Numerical order, guards,
C17 ABI, inference owner, I/O worker and asynchronous completion are unchanged.
Native original-oracle checks pass 13 int8 cases exactly plus five independent
BF16 controls; aligned/offset views, graph/fault/cache behavior, twelve tiled
block cases and CUDA memcheck/initcheck pass. Optional Nsight Compute counters
fail with ERR_NVGPUCTRPERM (exit1), retained without driver/privilege changes.

The original 8K/C1 unprofiled pair increases prefill from **1085.493943 to
1853.103281 token/s** (7.546795 to 4.420693 s) and decode from **18.838792 to
24.123102 token/s**. All 32 output IDs match the baseline and earlier reference.
One pair does not establish repeatability or performance parity. The baseline
128K run completes at 938.561397 prefill / 18.029622 decode token/s. The candidate
stops at ACPI85.0 C/GPU72 C, supervisor125 / child130, position110592 and zero
outputs. No candidate 128K throughput is derived from partial work.

The separate new trace reduces attention kernel totals from 3.689937 to
0.643140 s in prefill and 0.394240 to 0.042938 s in decode; its baseline trace
comes from the prior window with the same baseline binary. Decode has 0.230 s
of gaps at the PLE boundary, not yet isolated as read latency or scheduler cost.
Upstream SSDTable issues parallel read batches, whereas LIE currently serializes
the gather on one bounded I/O worker. The five-slot reference is eager, without
CUDA graph replay. Numerical gains do not establish a reactive speedup.

Source capsule a190e50fbddd04e9 and verified unchanged engine objects produce
the complete candidate. Postflight verifies 130 collected files, 52 owned
identities absent, three source capsules intact and the lease free. TensorFold
is restored with image/configuration/mounts preserved. See the
[complete timings, qualification and charts](DGX-ATTENTION-VECTOR.md).
MTP and vision remain with the other fork; PLE overlap, remaining fused paths,
native GPU batching, shared prefill workspace and tokenizer/client integration
remain base-engine work. The overall performance target is not met.

## Profiled whole-model attention layout — 2026-10-03

The owned base engine's 8K/C1 CUDA trace identifies attention chunks as the
largest kernel cost: 3.866 s in prefill and 0.400 s in decode. The CUDA port now
permutes private shared-memory tiles and loads aligned BF16 pairs in one word,
preserving every arithmetic operation, reduction order and C17 state contract.
No inference thread, host wait or runtime dependency is added.

Twelve int8 cases match the TensorFold compiled oracle byte-for-byte; five BF16
cases pass the independent FP64 control. Twelve full/tiled block cases and CUDA
memcheck/initcheck pass. The full 48-layer original model returns the same 32
IDs in baseline, candidate and candidate-profile runs. Unprofiled prefill is
7.733 → 7.462 s; decode is 18.78 → 19.09 token/s. Profiled attention prefill
falls to 3.690 s and decode to 0.394 s. One pair establishes no variance or
long-context gain; the TensorFold target remains unmet. See
[values, profiles, charts and qualification](DGX-ATTENTION-LAYOUT.md).

The profiler needs cross-session descendant tracking. An opt-in supervisor
mode proves live ancestry and pins signal identities with pidfds, retaining
the default process-group policy. Eleven native runner tests and nine admission
tests pass. Initial profiler rejection and two build-controller failures are
retained. No service configuration, dependency or host tuning is changed.

MTP/vision remain with the other fork. Remaining base work includes faster
attention operand loading, small-row HC fusion, decode graph replay, GPU sampling
candidates, native batching/shared workspace, PLE read-ahead and client binding.

## Bounded attention and original 8K/128K execution — 2026-10-03

The shared C17 graph keeps wide QKV/gating/projections and reuses QSA, selection
and attention scratch in 256-row tiles. Sticky device faults survive scratch
reuse and suppress the final projection. State acceptance, output credits and
thread counts are unchanged. Session device allocation falls by **706435056
bytes** at capacity262144/chunk2048.

Four focused CTests pass in native Debug and ASan/UBSan. Twelve synthetic GPU
cases compare full/tiled output, KV/index cache bytes and fault recovery exactly;
the existing 78-window graph regression and CUDA initcheck pass. An initial
fixture failure from zero-valued output and a controller response-file error
are retained; only fixture data/build orchestration needed correction.

Four original-model C1 arms now finish at 8K/128K with the same 32 output IDs
before/after. Prefill-to-sample is 7.801/7.623 s at 8K and 141.703/143.475 s at
128K. These single observations establish memory reduction and output
equivalence on this workload, not a prefill speedup or long-context quality.
See [complete measurements and scope](DGX-ATTENTION-TILES.md).

The 8K TensorFold reference agrees on all raw output IDs and is faster in this
single comparison: prefill 3.1538 s and decode 34.76 token/s, drafts off/cache 0.
The 128K HTTP client exits 125 (child signal 15) after ACPI sensors reach 85.2 C
against the 85 C limit, with GPU 72 C. There is no completed 128K reference rate.
The same container/configuration is restored and subsequently healthy/idle;
reference PID 114358/start 69887139 is retained. All 101 model/qualification files
and 18 reference files verify by hash; owned processes are absent and the lease
is free. The base-engine performance target remains unmet.

MTP/vision remain with the other fork. Native multisequence CUDA batching,
shared prefill workspace, next-chunk PLE read-ahead and shared-client binding
remain base-engine integration work here.

## Original model execution and integration scope — 2026-10-03

The C17/CUDA client loads the original affine4 checkpoint and executes all 48
text layers. Its 34-token prompt produces 32 greedy IDs identical to the
acquired TensorFold reference: load 124.666 s, prefill-to-sample 0.493 s,
31 decode intervals in 1.394 s (22.24 token/s). The successful window restores
TensorFold with the same configuration. This is a short smoke, with different
capacity and timing boundaries, not matched performance or long-context quality.
See the [receipt](benchmarks/2026-10-03/dgx-original-ar/verification.json).

The owner clarifies that **MTP and vision belong to another fork**. Continue
base-engine integration, native CUDA batching, prefill/workspace scheduling and
shared-client binding here. The mistakenly directed cache naming work is parked
under `evidence/dgx-cache-cli-r1/parked/`, outside the source changes. Do not
repeat or integrate that fork's cache task here.


## Bounded vocabulary-row memory — 2026-10-03

The C17 graph now plans head scratch and vocabulary output for an explicit
`logits_rows` capacity, independently of decoder `max_rows`. Zero preserves the
full-window path; AR sessions request one row. Oversized ALL windows are refused
before borrowing state or submitting work. Numerical kernels, thread counts and
the reactive lifecycle are unchanged. Direct full/multi-row heads remain usable.

All **24 native arms** pass: four focused Debug/ASan CTests, synthetic GPU
graph/session/generation/client checks, graph/session memcheck/initcheck and eight
matched original-model metadata plans. CPU graph coverage has 78 mode/capacity
cases, 12 admission refusals and 31 failure boundaries. GPU graph coverage has
78 windows; compact/full final-row logits and candidate fingerprints agree.
The 54-window session fixture agrees with 12 full-head controls, and all 75
generator output IDs agree with the manual-session predictions.

With the same physical prompts, int8 KV and temperature0, chunk2048 saves
**1016622080 bytes per session** (969.526 MiB). The 128K/C1 accounted plan falls
from 86956000472 to 85939378392 bytes; C5 falls from 116712641976 to
111629531576 bytes. The short34/chunk34 plan saves 16389120 bytes. Only device
session storage and the corresponding total change. These are metadata plans,
not runtime RSS/fit, original-model generation or context quality measurements.

The [receipt](benchmarks/2026-10-03/dgx-logits-memory/verification.json) verifies
105 collected files and both immutable source capsules. At
**2026-10-03 03:49:35.086330724 UTC**, all 48 owned identities are absent and the
same lease is free. Reference/model identities remain unchanged. GPU/platform
peaks are 48/57.7 C; minimum MemAvailable is 12850331648 bytes. One local plan
controller syntax error is retained; it happened before SSH and was corrected.

The owner now explicitly authorizes stopping TensorFold on dedicated `.158` for
experiments. The pending service-window approval is satisfied. Next is the
separate pinned original-model AR run and exact comparison against the acquired
reference, retaining the lease through child retirement and service restoration.
Tokenizer/HTTP, batching, MTP, vision, cache and matched long-context performance
remain requirements for the complete port.

## State-only intermediate prefill — 2026-10-03

Internal asynchronous execution ABI 2 distinguishes decode, prefill with logits
and prefill requiring state only. The shared generator defaults to state-only
intermediate prompt chunks; final prompt and decode windows retain sampling.
CUDA skips the terminal vocabulary head, D2H logits and second completion stage
while preserving decoder numerical validation, explicit acceptance, cancellation
and I/O/resource loans. The controller adds no thread or per-step allocation.
`--prefill-heads` retains the previous path; JSONL and CSV record the policy.
Full-window head/logit memory is still reserved. Numerical kernels are unchanged.

On `.158`, six focused native CTests pass in both Debug and ASan/UBSan with leak
detection. They include 30 graph mode/geometry cases and 31 fault boundaries,
54 session windows and 26 runtime boundaries, and 12 passing Python report
cases with one optional Matplotlib skip. Real GPU checks cover 63 graph windows,
54 session windows, 18 generation requests and four benchmark runs. All 75
published generator IDs match 15 manual-session reference predictions. With two
prompt15/chunk7 requests, actual head calls and logits copies each fall from
**14 to 10**. State-only prefixes preserve candidate fingerprints and subsequent
decode logits. Graph/generation memcheck and initcheck report zero errors.
This establishes work elimination and correctness on synthetic weights; original
model throughput and reactive overlap remain unmeasured.

The [receipt](benchmarks/2026-10-03/dgx-prefill-state/verification.json) binds
**18/18 native arms**, the immutable 600-file source capsule and **84 collected
files**. At **2026-10-03 03:41:30.100722185 UTC**, all 36 owned identities are
absent and the same lease is free. Reference/model identities remain unchanged.
GPU/platform peaks are 48/62.4 C; minimum MemAvailable is 12854185984 bytes.
The original 34-token metadata-only plan remains 79794587900 bytes. No original
tensor payload is read or reference service changed.

Next: original whole-model AR and matched performance once the existing service
window approval arrives. Graph memory reduction, bounded attention tiling and
GPU candidate extraction remain optimizations. Tokenizer/HTTP binding, native
batching, MTP, vision, RAM/optional SSD prefix state and long-context qualification
remain required to complete the port.

## CUDA raw reports and offline figures — 2026-10-03

The shared Python report tool now reads CUDA-v1 JSONL separately from the older
schemas. It validates completed ordered runs, physical input/output counts,
accepted frontiers, finite settings, timing bounds and budget admission. It
exports exact per-request/per-run CSV and JSON, with optional SVG/PNG scatter
figures. Prefill-to-sample, inter-output and generation-wall rates stay distinct;
no warmups/repetitions or averaging are inferred. Zero/one-output EOS has no
inter-output rate. Existing report directories and unqualified comparisons fail.

On `.158`, the focused CTest passes **12 Python cases, with one optional plot
case skipped** because Matplotlib is unavailable. Data fixtures also cover the
existing simplified/core/state reader dispatch. A previously qualified ASan/
UBSan CPU-stub client runs successfully with leak detection, and its emitted
C1/C2 records export through the new reader. Historical synthetic GPU records
also export natively. No original payload or new GPU computation occurs.

Figures are rendered and visually inspected locally from the collected GPU
fixture records; their CSV values are byte-identical to native output. The
final local styling fixes integer prompt ticks, labels and visible marker
outlines. All parser/metrics/dispatch functions retain the native-tested ASTs.
The figures explicitly say **NOT MODEL PERFORMANCE**, and CUDA-v1's missing
checkpoint/build/synthetic identity is visible in every artifact. Qualified
model comparisons still require a richer campaign identity.

The [receipt](benchmarks/2026-10-03/dgx-cuda-report/verification.json) retains
**eight native arms: seven pass and one protocol configure fails on unavailable
libuv metadata**. No dependency is installed. The initial controller assumption
about a prebuilt legacy fixture and two superseded visual drafts are also
preserved. At **2026-10-03 03:14:21.478639984 UTC**, all 16 owned identities are
absent, the same lease is free, both 594-file capsules are unchanged and 51
collected files verify. GPU/platform peaks are 45/47.7 C and minimum
MemAvailable is 14315552768 bytes. Reference/model identities remain unchanged.

Next: actual full-model LIE qualification once the existing service-window
approval arrives, then measured optimization, repeated workloads and qualified
comparison metadata. The port, HTTP integration, MTP, vision, batching, prefix
state and long-context gates remain incomplete.

## Optimized CUDA client and original AR reference — 2026-10-03

The separate `dgx-spark-cuda-release` preset retains optimized production C17
flags and enables assertions in test targets. Five focused native Release
CTests pass; synthetic GPU client C1/C2 and generation composition pass, as does
CUDA memcheck. The changed benchmark-owner fixture also passes ASan/UBSan with
leak detection. The first Release build failed on a fixture `snprintf` buffer
warning; the checked larger buffer fixes it without numerical code changes.

The supervisor now admits explicit full-model budgets only in an exclusive mode
that rejects the resident reference before launching a child. It can borrow an
outer lease without releasing that owner's lock, allowing a prepared service
window to span model execution and restoration. Final nine lifecycle and four
admission fixtures pass, plus a native borrowed-lease check. The prepared window
pins container/image/configuration, executable and physical prompt; its read-only
preflight passes. It has not stopped or restarted the reference service.

One original TensorFold AR reference uses **34 physical prompt tokens and 32
outputs**, temperature0, no MTP and no prefix reuse. Reported prefill/decode
times are **0.8164/3.4669 seconds**. These are one short-prompt reference's own
timings, not a matched LIE result or a repeated performance benchmark. Output
text retokenization reproduces the server's count and 48-bit token fingerprint.
The matching LIE metadata plan is **79794587900 bytes**; no original LIE model
payload has been loaded by this increment.

The [receipt](benchmarks/2026-10-03/dgx-release-reference/verification.json)
binds **20 native attempts: 18 passes, one retained initial build failure and
one expected exclusive-admission refusal**. Two controller coding errors are
also retained; neither caused an inference rerun. A separate read-only service
window preparation passes. At **2026-10-03 02:56:04.423655305 UTC**, all 40
recorded owned identities are absent, the same lease is free, four capsules
are unchanged and 103 collected files verify. GPU/platform peaks are 49/59.4 C;
minimum MemAvailable is 12757135360 bytes. Reference and model identities remain
unchanged. No `.157` activity, installation, tuning, deployment or publication.

Next: explicit authorization to temporarily stop/restore the pinned existing
reference, then actual full-model LIE AR qualification and matched performance.
The exclusive `.158` assignment needs no inter-thread ACK. Tokenizer/HTTP, MTP,
vision, native batching, RAM/optional SSD state and long-context quality remain
required; this checkpoint does not complete the port.

## CUDA physical-token benchmark client — 2026-10-03

The CUDA profile now builds [`synapse-lie-bench`](CUDA-BENCH.md) on the shared
C17 generation controller. It parses bounded physical-token files and immutable
sampling settings, computes memory before payload access and requires an explicit
execution budget. Metadata-only planning never initializes CUDA. Actual execution
loads all text groups, creates independent sessions sharing one I/O worker and
records exact input/output IDs plus load/setup/prefill-to-sample/first-token/
per-token/completion times. Output files are exclusive and JSON writes follow
the timed generation interval. Signals/timeouts use checked cancellation/retirement.

**40/40 native Debug and ASan/UBSan CTests** pass with leak detection. Parser
refusals, unchanged outputs on failure, budget admission, an injected calloc
failure and pre-load cancellation retire correctly. Synthetic C1/C2 GPU runs
produce the same five IDs in all three requests; CUDA memcheck/initcheck report
zero errors. The qualification build remains Debug for C17, so fixture timings
are not final performance measurements.

Four original metadata-only plans report **79765046020 bytes** for a small
capacity512/chunk7 run, **86956000952 bytes** for prompt131072/capacity262144,
**116712644376 bytes** for that context at C5, and **86956508664 bytes** for
prompt258000/C1. All use int8 KV and output_limit8. These are bounded allocation
plans with explicit exclusions, not proof of runtime memory fit or context quality.
No original model tensor payload is read, and the reference remains loaded.

The [receipt](benchmarks/2026-10-03/dgx-cuda-bench/verification.json) verifies
**22/22 native arms**, two 298-file capsules and **99 collected files**. At
**2026-10-03 02:32:45.639654454 UTC**, all 44 recorded owned identities are absent
and the same lease is free. Reference/model identities are unchanged.
GPU/platform peaks are 46/59.8 C; minimum MemAvailable is 12950450176 bytes.
No numerical kernel, dependency, public executor ABI or serving state is changed.

Next: original-model AR qualification and a separate optimized benchmark build,
then repeated matched contexts/concurrency and CUDA-schema plots. Tokenizer/chat,
production worker/HTTP binding, MTP, vision, native batching, CUDA RAM/optional
SSD prefix state and the 1M quality gate remain work.

## Shared asynchronous C17 generation — 2026-10-03

The [generic controller and CUDA binding](GENERATION.md) now connect copied
physical prompts, chunked prefill, keyed sampling, accepted input and bounded
native token publication. One output reservation spans all prompt chunks until
the first sample. Stop, length, cancellation, held consumer buffers and partial
submission failures preserve resource lifetimes. The last published token is
explicit pending input, separate from the absorbed position. The controller
adds no inference thread or per-step allocation. It is available through the
shared library; existing threaded worker/HTTP jobs still use the Gufo executor.

Final native **39/39 Debug and ASan/UBSan CTests** pass, including ten generic
failure/retirement boundaries and the CUDA composition with deferred runtime
stubs. The real GPU fixture runs **12 synthetic requests**, three cancelled and
nine producing five tokens. All **45 published IDs** match **15 manual-session
reference predictions** at prompts1/7/15, with two requests sharing one one-slot
I/O queue and worker. **CUDA memcheck/initcheck report zero errors**. This is
composition/lifetime qualification, not original-model quality or performance.

The [receipt](benchmarks/2026-10-03/dgx-generation/verification.json) verifies
**17/17 native attempts**, two 296-file source capsules and **75 collected files**.
The final capsule adds provider-cancellation propagation and stop-after-output
coverage; all final CPU/GPU checks use it. Postflight at
**2026-10-03 02:20:21.610569692 UTC** finds all 34 recorded owned identities
absent and the same lease free. Reference/model metadata remain unchanged.
GPU/platform peaks are 47/60.5 C; minimum MemAvailable is 12917846016 bytes.
No original checkpoint payload is read. No numerical kernel/dependency changes.

Next: a concrete original-model driver over this shared controller, with physical
IDs, preflight memory planning and separate load/prefill/decode timing. Tokenizer,
production worker/HTTP binding, native batching, MTP, vision, CUDA RAM/optional
SSD state, long-context qualification and matched performance remain required.
At that checkpoint intermediate prompt chunks still computed/read back their
head. The later state-only increment above removes that work; bounded attention
tiling remains pending.

## Shared C17 keyed sampling — 2026-10-03

The [sampler](SAMPLING.md) now implements deterministic greedy or top-k/top-p
Gumbel selection from completed BF16/F32 vocabulary rows, keyed by seed, absolute
position and token ID. Reordering/repeating candidate positions cannot advance
an RNG stream. Prompt-derived seeds use bounded streaming SHA-256. Creation
budgets one workspace; selection allocates nothing and preserves inputs/output
on refusal. The component contains no HTTP, model-family or CUDA types and is
linked by the shared core. Production model/core dispatch still must connect it
to accepted input state, cancellation and committed output credits.

On `.158`, final **37/37 Debug and ASan/UBSan CTests** pass with leak detection.
**436 choices, 128 uniform bit patterns and 22 prompt seeds** match the pinned
TensorFold host rule, including full-vocabulary 248320, ties, nucleus boundaries,
masks, temperature flooring and uint64 position extremes. Repeat-after-other-row
checks establish stateless replay. They do not qualify upstream CUDA top-k
truncation, original-model text or universal cross-math-library identity.

The [receipt](benchmarks/2026-10-03/dgx-sampling/verification.json) retains
**13 attempts (11 pass)**, two source capsules and **59 hash-verified files**.
The initial slow ASan attempt is retired by its verified own supervisor; a timed
debugger records fake-stack allocation through struct-value heap helpers.
Pointer comparisons/scalar swaps remove that overhead; final identical fixtures
finish in 0.43 seconds Debug/0.75 seconds ASan. Both nonzero attempts and the
diagnosis remain evidence. No sanitizer suppression or machine setting changes
are used for final qualification.

At **2026-10-03 01:52:39.401867222 UTC**, all 27 recorded owned identities are
absent and the same lease is free; reference/model metadata remain unchanged.
This increment executes no GPU work or original payload reads. MIT TensorFold
sampling ancestry and the isolated BSD-3-Clause NumPy reduction helper retain
their source hashes/notices. No NumPy/Python runtime is linked into LIE.

Next: tokenize/format original inputs and connect the shared CUDA session and
sampler to asynchronous model/core dispatch, then qualify original AR output.
GPU candidate extraction, MTP, vision, CUDA RAM/optional SSD state, long-context
quality and matched C1/concurrent performance remain required.

## Shared C17 CUDA Qwen session — 2026-10-03

The [session owner](CUDA-QWEN-SESSION.md) now binds one exact resident store to
its own graph/state, pinned staging and completion bridge. It admits all PLE
queue slots before mutation, submits reads before graph dispatch and advances
one bounded stage without a normal GPU/I/O wait or per-window allocation.
Graph status and asynchronous last-row logits use separate completion stages.
READY permits explicit whole-window acceptance/discard; sampled/output tokens
are not yet part of this contract. Shared I/O now supports named-ticket taking,
so one session cannot consume another's results or notification ownership.

**36/36 native Debug and ASan/UBSan CTests** pass with leak detection, including
**26 injected runtime boundaries** in the deferred owner fixture. The real GPU
fixture passes **47 managed windows** and **12 direct full-head comparisons**
across PP/TG 1/7/33-row cases. Two sessions share one I/O worker, reverse result
consumption and cancel independently; queue pressure refuses a third session
before mutation. An injected sparse-read error forbids acceptance and preserves
the accepted frontier. CUDA memcheck/initcheck report zero errors with identical
42 emitted window records; the other five windows are assertion/footer checks.

The [receipt](benchmarks/2026-10-03/dgx-session/verification.json) verifies
**11/11 attempts**, two source capsules and **50 collected files**. Production
code and the compiled CPU fixture are identical between capsules; only the GPU
direct control's n-gram head count changes before GPU qualification. Postflight
at **2026-10-03 01:13:49.716328386 UTC** finds all 22 owned identities absent and
the same lease free. Reference identity and model metadata/shard stats are
unchanged. GPU/platform peaks are 46/60.8 C; minimum sampled MemAvailable is
12809105408 bytes. No original checkpoint payload is read in this increment.

The session adds no inference/completion thread. Each session still has separate
scratch and a stream; interleaving is not native GPU batching or a throughput
result. Next: keyed sampling, tokenizer, asynchronous model/core integration and
committed output. Original full-model generation, MTP, vision, CUDA RAM/optional
SSD state, long-context qualification and matched performance remain required.

## Shared C17 CUDA completion notifications — 2026-10-03

The model-independent [completion bridge](CUDA-COMPLETION.md) now records a
CUDA event followed by a callback that only signals a generic C17 wake owner.
The owner polls notice/watchdog FDs and observes the event. Pending-only timer
wakes cover context errors that suppress callbacks; ticks never imply completion
or release. Tickets are monotonic. Late notices cannot complete newer work,
and close drains callback data before the borrowed stream can be destroyed.
No LIE inference/completion thread is added; CUDA runtime callback threads
remain separate. The generic wake core contains no model, HTTP or CUDA types.

The full synthetic graph now waits on completion FDs instead of synchronizing
the stream at each graph-completion boundary. Subsequent inspection transfers
still drain. All **54 window records and candidate fingerprints** match the
previous graph receipt exactly, including cancelled/faulted windows and recovery.
The real CUDA completion fixture passes **32 generations**, and memcheck passes
both it and the graph; graph initcheck also passes with zero errors.

**35/35 native Debug and ASan/UBSan CTests** pass with leak detection. A concurrent
fixture counts **10000 notices**; CPU runtime/syscall injections cover **19
failure/notification cases** (16 failures and three EINTR/EAGAIN controls).
Suppressed callbacks, delayed generations, early retirement and retained failures
are checked without inducing a real GPU context fault. No TSAN result is claimed.

The [receipt](benchmarks/2026-10-03/dgx-completion/verification.json) verifies
**25/25 attempts**, three capsules and **108 collected files**. Only the fixture
changes between capsules; production code is identical. Postflight at
**2026-10-03 00:32:26.969011 UTC** finds all 50 owned identities absent and the
same lease free. Reference identity and checkpoint metadata/shard stats are
unchanged. GPU/platform peaks are 45/61.8 C; minimum sampled MemAvailable is
13013073920 bytes. ACPI, admission estimates and reference coexistence retain
their telemetry/resource/performance limitations.

Next: bind checkpoint identity and compose graph, PLE scheduling, completion,
tokenizer/sampling and committed output in the shared model/core executor.
Original generation, MTP, vision, CUDA RAM/optional SSD state, long-context
quality and matched performance remain required. Event/callback/syscall cost,
duplicate state/bridge events and watchdog settings are unmeasured; this change
adds no throughput claim or completed-call executor capability.

## Complete staged C17 CUDA text graph — 2026-10-03

The [graph owner](CUDA-QWEN-GRAPH.md) now connects embedding, PLE, all decoder
layers and the final head on the state's stream. It pins shared weights, reuses
one budgeted workspace, holds the active state transaction and propagates device
guards without intermediate CPU waits. PLE exposes a resumable input requirement;
the caller retains sparse-read and pinned-host loans through GPU completion.
Logits require READY/zero status, retirement releases the hold, and acceptance
remains an explicit whole-window state operation. No inference thread is added.

**34/34 native Debug and ASan/UBSan CTests** pass with leak detection. The CPU
fixture validates 24 PP/TG, BF16/int8, full/last-row combinations at 1/17/33 rows
and injects 31 creation/submission/retirement failures. Its deferred CUDA stub
executes no numerical forward. The real GPU fixture loads a full synthetic
two-layer checkpoint with embedding, PLE and head, capacity64/window33/int8 KV.
Six PP/TG suites at 1/7/33 rows cover **54 windows**: 36 valid, 12 numerical faults
and six cancellations. Repeated discard/recovery is bitwise exact for logits
and candidate fingerprints; accepted prefixes survive failure, including after
the PP-to-TG transition. One real bounded I/O worker handles sparse gathers.

GPU memcheck/initcheck pass all windows; racecheck passes each one-row PP/TG
suite with zero hazards and one analysis worker. Final graph poisoning on failed
weight-view borrowing is covered by CPU/ASan injections and a full GPU regression;
the earlier sanitizer capsule has identical numerical kernels/descriptor wiring.
The [receipt](benchmarks/2026-10-03/dgx-graph/verification.json) verifies **22/22
attempts**, three capsules and **96 collected files**. Postflight at
**2026-10-02 23:55:36.491524 UTC** finds all 44 recorded owned identities absent
and the same lease free. Reference identity and checkpoint metadata/shard stats
are unchanged. GPU/platform peaks are 48/62.3 C; minimum sampled MemAvailable
is 12710055936 bytes. ACPI, admission estimates and loaded-reference coexistence
retain their telemetry/resource/performance limitations.

This is a complete synthetic GPU graph, not original-model generation or a
throughput result. The next integration is checkpoint-bound model/session
ownership, CUDA completion/error notification to the reactor, production PLE
read-ahead, tokenizer/sampling and committed output. Full-window attention
scratch, fused small-row HC, capture/replay, native batching, MTP preservation/
replay, vision, CUDA RAM/optional SSD state and matched long-context quality/
performance remain work. Executor ABI 2's completed-call semantics are unchanged.

## C17 CUDA text-session state and accepted frontier — 2026-10-03

The [session-state owner](CUDA-QWEN-STATE.md) now owns double recurrent,
convolution and PLE banks, append-only KV/index state, pinned IDs/control,
compute stream and completion event. Pure C17 planning checks device/pinned
budgets before resource creation. Begin/seal/event observation do not wait for
the GPU; explicit acceptance advances every bank, raw PLE history and the host
frontier together. Cancellation, failed numerics and external holds prevent
publication. Failed CUDA operations retain poisoned resources for retirement.

**33/33 native Debug and ASan/UBSan CTests** pass with leak detection. The
deferred-operation CPU fixture injects **30 failure boundaries**. Real CUDA and
memcheck pass the same three-layer byte-state lifecycle: capacity 64, window 33,
int8 KV and two PLE tails. Accepted prefixes/banks survive cancelled and failed
candidates, followed by recovery. There is no numerical model forward here.

Sixteen pure accounting cases cover 8K..1M capacity with BF16/int8 KV and rotary
axes. At 256K the planned device state is 7683514528/4663615648 bytes; at 1M it
is 30040203424/17960607904 bytes. These exclude weights, scratch and runtime,
and establish neither context quality nor memory fit. Only the small int8
fixture is allocated on GPU.

The [receipt](benchmarks/2026-10-03/dgx-session-state/verification.json) retains
**15 attempts (13 pass)**, three immutable capsules and **67 hash-verified files**.
Two failures remain recorded: compiler-rejected fixture indentation and an
accounting assertion corrected by assigning alignment padding to control bytes.
Postflight at **2026-10-02 23:13:58.606210 UTC** finds all 30 owned identities
absent and the same lease free. GPU/platform peaks are 47/61.9 C; minimum sampled
MemAvailable is 13966110720 bytes. Reference identity and checkpoint metadata/
shard stats remain unchanged. ACPI, coexistence and the 2048 MiB admission
estimate retain their telemetry/resource/performance limitations.

Next: compose the full graph with shared scratch, integrate device completion
with the reactor and schedule bounded PLE I/O. Tokenizer/sampling, MTP prefix
replay/caches, vision, RAM/optional SSD persistence, full quality/context tests
and matched performance remain required. No inference thread or throughput
claim is added; ABI 2 completed-call semantics remain unchanged.

## Shared bounded C17 I/O and asynchronous sparse PLE — 2026-10-03

The [shared I/O queue](IO.md) now provides fixed-capacity dispatch, completion
notifications, cooperative cancellation and explicit result loans outside HTTP
and CUDA. One blocking-I/O worker serves each queue; submission adds no thread
or allocation. Capacity remains occupied until downstream consumers finish,
including GPU transfers. Stop cancels admission/work but retains active reads
and borrowed buffers; close refuses early retirement. Heap admission precedes
resource creation, with thread stacks and caller buffers accounted separately.

The PLE adapter reuses checked sparse gather and keeps the original 32 GB table
on disk. **32/32 native Debug and ASan/UBSan CTests** pass with leak detection,
covering six resource failure boundaries, 33 synthetic read failures, active/
queued/ready cancellation and 2048 slot reuse cycles. Original synchronous and
worker reads compare exactly on CPU, under ASan and through GPU staging. One
token reads 16 unique rows/1600 bytes; 33 tokens read 280 unique rows/28000 bytes
and stage 52800 bytes. These cases use synthetic token histories. Each original
arm reads 59200 logical table bytes plus 280 shipped hash-constant bytes.

CUDA memcheck passes synthetic and original staging. Of **26 native attempts,
24 pass**; TSAN PIE and non-PIE both fail at startup with `unexpected memory
mapping` (CTest exit 8). Those failures remain retained: there is no TSAN pass
or race-detector coverage, and no ASLR or machine setting was changed. The
[receipt](benchmarks/2026-10-03/dgx-io/verification.json) records both immutable
capsules and **114 hash-verified collected files**. At **2026-10-02 22:40:10.758164
UTC**, all 52 recorded owned identities are absent and the same lease is free.
GPU/platform peaks are 46/61.3 C; minimum sampled MemAvailable is 14003666944
bytes. Reference identity and checkpoint metadata/shard stats are unchanged.
The 2048 MiB admission estimate is not a reservation or cap; ACPI and loaded
reference coexistence retain their telemetry/performance limitations.

The fixture proves off-owner reads and retained transfer ownership; it does not
measure read/GPU overlap or throughput. Next: full model/session ownership,
device completion and atomic accepted-frontier publication, scheduling this
queue alongside GPU layers. Tokenizer/sampling, MTP/vision, RAM/optional SSD
state, complete quality/context tests and matched performance remain required.
Executor ABI 2 retains its completed-call semantics.

## Device fault propagation between decoder layers — 2026-10-02

[Cross-layer guards](CUDA-LAYER-GUARDS.md) now carry an immutable device status
through DeltaNet, input projection/preparation and complete linear/attention
layers. A failed preceding layer suppresses downstream numerical reads and
candidate writes without a CPU status wait. Status/plan bookkeeping remains
explicit, and composed attention requires a valid initialized control frontier.
Existing ABI 1 structures and ordinary entry points remain unchanged.

**30/30 native Debug and ASan/UBSan CTests** pass with leak detection, plus the
expanded preparation fixture in both builds. GPU checks pass all **12 original
layer cases**, **12 uninitialized fault-chain cases**, **30 qmm cases** and
**20 DeltaNet cases**. Zero guards preserve exact arithmetic; nonzero guards
preserve candidates, with same-graph recovery. Linear weights use the shared
C17 loading owner. These are component checks with synthetic activations.

Memcheck, racecheck and initcheck all pass the primitive/fault-chain suites and
original 33-row linear/attention PP/TG; attention sanitizer history is sparse.
Racecheck uses one analysis worker except final attention prefill, which uses
two. After the one-worker linear prefill took 936.965 seconds, the first attention
prefill racecheck was deliberately interrupted through its verified owned
supervisor and rerun with two workers. Its real exit 125/child SIGTERM is retained,
alongside two corrected build failures; code and numerical checks are unchanged.

The [receipt](benchmarks/2026-10-02/dgx-layer-guards/verification.json) records
**55 native attempts (52 pass)**, five immutable capsules and **230 hash-verified
files**. At **22:05:22.335297 UTC**, all 111 recorded owned identities are absent and the
same lease is free. GPU/platform peaks are 50/70.6 C; minimum sampled
MemAvailable is 525959168 bytes during DeltaNet racecheck; no memory-headroom
or full-model-fit qualification is implied. Reference identity, six captured
reference kernels, checkpoint metadata and shard stats remain unchanged.
The final capsule differs from the GPU-qualified one only by two API comments.

This adds no inference thread or measured throughput gain. Next: full model/
session ownership, explicit completion, bounded PLE read-ahead and atomic state
publication; then complete generation, MTP/vision, RAM/optional SSD state,
quality, long contexts and matched performance. The existing executor ABI's
completed-call semantics must remain explicit at the asynchronous boundary.

## Shared C17 model weights and CUDA loading ownership — 2026-10-02

The [shared catalogue/loading owner](CUDA-MODEL-WEIGHTS.md) now collects every
text-backbone binding outside HTTP: embedding/head/final mixer, all 48 decoder
layers and PLE. Metadata-only binding produces checked per-group memory plans;
normalization and shipped hash verification are separate. CUDA loading retains
original quantization with bounded staging, budgets, immutable consumer loans,
pins and poisoned-store retirement after completion. No inference thread is added.

**30/30 native Debug and ASan/UBSan CTests** pass with leak detection. A small
complete two-layer fixture covers metadata-only binding, exact accounting,
verification revocation and late missing-tensor cleanup. A deferred-copy CUDA
stub verifies load failures and retained retirement without pretending to execute
numerics. Both device/host budgets refuse before source reads or allocation.

On GPU, six original groups (global; layers 0, 1, 3, 47; PLE) compare **7307456000
bytes exactly**, including every routed/shared expert. Shared gate expansion
matches an independent GPU FP64 reference. Each arm reads 7303608448 payload
bytes twice (load and comparison), plus 983040 norm and 280 constant bytes.
Peak loader allocations are 1623989440 device bytes and 794624000 host staging
bytes; these exclude context/runtime/catalogue/fixture allocations.

The complete original layer-zero PP/TG checks with 33 rows now also use this
shared store. Decomposed/chunk/graph equivalence, fault recovery and immutable
input state pass. This is one original-weight layer with synthetic activations,
not a complete model or a throughput result.

All **17 native attempts pass**, including original-load CUDA memcheck,
racecheck and initcheck and complete-layer PP/TG memcheck. The CPU runtime fixture
injects **42 failure boundaries**. The
[receipt](benchmarks/2026-10-02/dgx-model-weights/verification.json) retains two
immutable capsules and 74 hash-verified collected files. At **20:45:57 UTC**,
all 34 recorded owned identities are absent and the same lease is free. GPU/
platform peaks are 49/63.2 C; minimum sampled MemAvailable is 11088760832 bytes.
Reference identity, checkpoint metadata and shard stats are unchanged. ACPI,
coexistence and the 8192 MiB admission-estimate limitations remain explicit.

The text-backbone plan declares **78721167360 packed resident weight bytes**,
with **32000153600 table bytes on disk**. This is not a full-model memory-fit
claim: MTP, vision, sessions and runtime overhead are excluded. Loading is blocking
initialization; pins require completion enforced by the future session owner.
Next: whole-model/session/completion ownership, cross-layer device guards and
PLE read-ahead, followed by sampling, MTP/vision, RAM/optional SSD state, quality,
long contexts and matched reactive/concurrent performance.


## Original PLE sparse I/O and GPU branch — 2026-10-02

The [C17 PLE path](CUDA-PLE.md) now owns immutable n-gram indexing, shipped hash
constant verification, lazy table bindings and allocation-free sparse affine4
gather. Shared gather sorts/deduplicates selections, coalesces adjacent rows and
scatters them into the caller's order with a 1 MiB read window. The original
32000153600-byte table stays on disk. In the 33-token fixture, 528 selected head
rows become 368 unique rows and **36800 source bytes**; these are logical bytes,
not physical SSD traffic or a cold-cache performance result.

The GPU branch connects embedding, separate key/value projections, gating and
dilated convolution through a C17 contract with 27 canonical spans. All **six
original-weight cases** pass, PP/TG with 1/7/33 rows. Produced embeddings, group
sums, gated values, PSS, residuals and normalized rows match captured reference
kernels exactly. Both projections pass independent GPU FP64 envelopes; maximum
error/bound ratio is **0.00521740749**, not a model quality error. Two additional
synthetic 33-row cases pass. Every accepted prefix, uneven chunks, graph replay,
numerical faults/recovery, uninitialized guards and immutable inputs pass.

**28/28 native Debug and ASan/UBSan CTests** pass with leak detection. GPU
memcheck, racecheck and initcheck all pass original 33-row PP/TG cases without
errors or warnings. Racecheck uses one CPU analysis worker; the implementation
creates no new inference thread. Three failed exact comparisons remain retained:
the reference compiler fuses normalization into FFMA, and separate arithmetic
can move the later BF16 gate. The final kernel explicitly preserves that fused
operation; tolerances are unchanged and diagnostic instrumentation is removed.

The [receipt](benchmarks/2026-10-02/dgx-ple/verification.json) covers 40 native
attempts (37 pass, three numerical failures), five immutable capsules and 187
hash-verified files. At **19:57:20 UTC**, all 80 recorded owned process identities
are absent and the same lease is free. GPU/platform peaks are 51/64.8 C; minimum
sampled MemAvailable is 10710859776 bytes. Reference identity, checkpoint metadata
and shard stats remain unchanged. Each original arm reads 20623360 branch bytes,
280 hash-constant bytes, selected table rows and 983040 norm-calibration bytes.

This is component qualification with synthetic residual/history, not a complete
model forward, sampling, context support or matched throughput. Next: shared C
CUDA model/session/completion ownership, including bounded PLE read-ahead and
atomic accepted-frontier publication. MTP, vision, RAM/optional SSD model state,
full quality, long-context tests and matched reactive/concurrent performance
remain required. PLE disk access is separate from optional SSD KV persistence.

## Original token embedding and final vocabulary head — 2026-10-02

The [C17 embedding/head contracts](CUDA-MODEL-IO.md) now bind independent
original affine4 input/output matrices and compose the final HC mixer with
the full-vocabulary BF16 projection. Lookup dequantizes only selected token
rows; head reuses producer group sums. Device status guards suppress downstream
numerical reads/writes without CPU waits, extra inference threads or publication.
The weight binding retains original quantization and borrows the pinned index.

All **six original cases** pass: PP/TG with 1/7/33 rows and all **248320**
vocabulary outputs. Embedding matches an independent GPU FP64 byte/nibble
reference exactly; head matches decomposed composition and independent GPU
FP64 projection envelopes on produced mixed activations. Maximum error/bound
ratio is **0.00527743972**, not a model quality error. Eight synthetic arms
cover 1/2/4/8 stream copies and additional 32/64/96/160-dimensional embeddings.
Chunk/graph equality, boundary IDs, numerical faults, uninitialized guards,
same-graph recovery and unchanged weights/residual/PSS all pass.

**25/25 native Debug and ASan/UBSan CTests** pass with leak detection. GPU
memcheck passes original 33-row PP/TG; racecheck/initcheck pass original one-row
PP/TG over the full vocabulary. Synthetic 33-row cases pass all three tools.
The [receipt](benchmarks/2026-10-02/dgx-model-io/verification.json) retains
40 native attempts: 36 pass, one CPU fixture expectation failure, two racecheck
thermal stops and one racecheck timeout. Only the CPU fixture changed between
the two immutable 225-file capsules. Final original racecheck uses one decode
and two prefill analysis workers; these are sanitizer workers, not inference
threads. Numerical code and thermal thresholds were unchanged.

At **18:52:30 UTC**, all 83 recorded owned identities are absent and the same
lease is free; all 169 collected files verify by hash. Checkpoint metadata and
shard stats match the preceding qualification. GPU/platform peaks across all
attempts are 57/85.2 C, including the retained thermal stops; minimum sampled
MemAvailable is 8144764928 bytes. The reference remains loaded. Each original
arm reads 798740480 embedding/head/mixer bytes plus 983040 calibration bytes.

These are component checks with synthetic final residuals, not complete model
generation, sampling, context support or throughput. Next: PLE sparse row I/O,
GPU gating/convolution and accepted-prefix history, then the shared C CUDA
model/session/completion owner. MTP, vision, model-state RAM/optional SSD,
full quality and matched C1/concurrent performance remain required.

## Complete original-weight attention layer — 2026-10-02

The [C17 attention layer](CUDA-ATTN-LAYER.md) now connects both HC readouts,
the complete attention branch and all 513 routed/shared MoE entries. The final
ordered MoE combination is fused into residual/PSS writeback. Validation checks
96 canonical spans and the current device before submitting. Shared HC readout,
qmm explicit partials and deferred MoE now accept immutable device fault guards;
attention failure suppresses downstream numerical reads and final writes without
CPU waits, new threads or state-frontier publication.

All **12 original layer-3 cases** pass across PP/TG, 1/7/33 rows and dense/sparse
history. Complete output/PSS, attention intermediates and cache candidates match
the decomposed reference path using six captured attention kernels and an
independent selector. Router FP64/routing and final residual reference checks,
uneven chunks, graph replay, device rejection, faults/recovery and immutable
input/prefix checks pass. Activations/history remain synthetic; this is one
complete layer, not full-model generation or throughput evidence.

**23/23 native Debug and ASan/UBSan CTests** pass with leak detection. GPU
memcheck/racecheck/initcheck pass all 16 uninitialized HC/MoE guard cases and the
33-row original layer in both modes/history cases, with zero errors/warnings.
Existing qmm, HC and MoE regressions and original 33-row linear PP/TG checks pass.
The [receipt](benchmarks/2026-10-02/dgx-attn-layer/verification.json) retains
44 native arms, including one test-only compiler warning failure, two immutable
capsules and 186 verified files. Each original layer arm reads 1618998336 payload
bytes plus 983040 norm-calibration bytes, not the full model.

At 17:38:36 UTC, all 88 recorded owned identities are absent and the same lease
is free. GPU/platform peaks are 55/80.7 C; minimum sampled MemAvailable is
4490387456 bytes. The loaded reference and original checkpoint are preserved.

Next: embedding/head and PLE, then the shared C model/session/completion owner.
MTP, vision, RAM/optional SSD model state, full quality, long-context and matched
C1/concurrent performance remain required. The separate-kernel HC path retains
the reference's fused small-row path as a performance gate. GPU stream ordering
alone is not a measured reactive improvement.

## Original-weight native attention branch — 2026-10-02

The [C17 attention branch](CUDA-ATTN-BLOCK.md) now binds the original layer-3
matrices and norms, preserves affine4 quantization and submits both projections,
preparation, QSA, attention, gate and final candidate check on one borrowed
stream. All 45 canonical spans and connections are checked before enqueue.
The reusable qmm guard suppresses all operand reads/output writes on an upstream
fault; the output projection reuses the gate's group sums. No new thread, host
wait, allocation or state-frontier commit is introduced.

All **12 original-weight GPU cases** pass: PP/TG, 1/7/33 rows, dense/sparse
history. Six captured intermediate reference kernels, an independent selection
oracle and GPU FP64 projection envelopes qualify the numerical chain. Exact
partition/graph results, unchanged committed cache prefix, fault propagation and
same-graph recovery pass. Inputs/history remain synthetic; this is a branch
qualification, not complete model generation or performance.

**22/22 native Debug and ASan/UBSan CTests** pass with leak detection. GPU
memcheck/racecheck/initcheck pass both 33-row modes/history cases and all 30 qmm
guard cases with zero errors/warnings. The [receipt](benchmarks/2026-10-02/dgx-attn-block/verification.json)
retains 50 native arms, including one corrected test-oracle failure, three source
capsules and 211 verified files. No production arithmetic changed after that
failure; the test now preserves producer sums instead of recomputing them.

At 16:58:27 UTC all 100 recorded owned identities are absent and the same lease
is free. GPU/platform peaks are 56/75.9 C; minimum sampled MemAvailable is
11162796032 bytes. The loaded reference is preserved. Each original case reads
32155136 branch bytes plus 983040 norm-calibration bytes, not the full checkpoint.

Next: complete the attention layer with HC/MoE, then PLE, embedding/head and the
shared C reactive model/state/completion owner. MTP, vision, RAM/optional SSD
state, full quality and matched performance remain required. Enqueue ordering
alone does not establish reactive throughput gains or full-model 1M support.


## Native selected-key attention and gate — 2026-10-02

The [C17 attention/gate contracts](CUDA-ATTENTION.md) now own checked spans,
read-only BF16/int8 KV access, Tensor Core QK/PV, ordered chunk softmax/merge,
H32 output and gated group sums. Preparation/selection faults propagate to
attention and gate on the same stream. There is no new thread, host wait,
allocation or frontier commit. Captured selection -> attention -> gate also
passes injected score-fault suppression and recovery.

All **17 synthetic GPU cases** pass: 12 int8 cases match every compiled-reference
partial/output byte, while five BF16 cases pass an independent GPU FP64 oracle
(maximum absolute difference 0.000122070312). Gate/output group sums match the
compiled reference exactly in every case. Coverage includes 1/7/33 rows,
small/dense/sparse boundaries, 256K/1M capacity, graph/partition invariants,
read-only cache and ignored future/unselected poisoned slots.

**20/20 native Debug and ASan/UBSan CTests** pass, with leak detection enabled.
GPU memcheck/racecheck/initcheck pass both suites with zero errors/warnings.
The local build was refused before spawning a child at 94.125 C; no local CPU
qualification is claimed. The [receipt](benchmarks/2026-10-02/dgx-attention/verification.json)
binds six 190-file snapshots, 31 native attempts (27 pass, four retained failures)
and 147 verified files. Failures identified a missing CUDA include, the K32
MMA pair order and assembler fusion of normalization with H32; thresholds were
not relaxed. The diagnostic repeat and all failed source snapshots are retained.

At **16:11:04 UTC**, all 62 recorded owned identities are absent and the same
lease is free. GPU/platform peaks are 54/68.3 C; minimum sampled MemAvailable is
10521853952 bytes. The loaded reference remains unchanged. The chunk kernel
uses 44480 shared bytes versus 24576 in the captured reference; this is a future
performance concern, not a measured throughput result. No stack/local spills
are reported by the resource dump.

Next: original-weight attention projection/binding and complete attention layer,
then PLE, embedding/head and the shared reactive model/state/completion owner.
MTP, vision, RAM/optional SSD state, full quality and matched performance remain
required. Synthetic 1M cache addressing is not full-model 1M context support.


## Native Q/K/V preparation and H32/int8 cache writes — 2026-10-02

The [C17 preparation contract](CUDA-ATTENTION-PREP.md) now owns checked projected
row/cache spans, RMS/RoPE and BF16/int8 candidate writes. H32 and the midpoint
int8 quantizer are reusable numerical helpers outside model orchestration.
The prep status guards QSA pooling/scoring on the same CUDA stream, completing
an allocation-free, no-host-wait chain into selection. Cache prefix/suffix and
projected inputs stay unchanged; no thread or frontier commit is added.

All **18 native cases** pass, including 256K/1M positions, three rotary modes,
negative offsets, zero/impulse groups and variable-exponent inputs. The **14
int8 cases** match all compiled-reference output bytes; four BF16 cases pass
FP64 bounds with maximum absolute difference 0.001953125. Chunk/graph replay,
quantization-scale overflow, producer faults and the negative pooled-block
anchor are checked. This remains synthetic operator evidence: no complete
attention/model, full vision, context extension or performance result.

**19/19 Debug and ASan/UBSan CTests** pass locally and on ARM64; all 17 QSA
regressions pass. GPU memcheck/racecheck/initcheck pass every suite with zero
errors/warnings. The [receipt](benchmarks/2026-10-02/dgx-attn-prep/verification.json)
binds five 184-file snapshots, 34 attempts (31 pass, three retained test
expectation failures) and 153 verified files. Production kernels are unchanged
between the initial and final attempts; the final addition changes only the
GPU harness. At **15:19:04 UTC**, all 68 recorded owned identities are absent
and the same lease is free. GPU/platform peaks are 54/62.8 C; minimum sampled
MemAvailable is 9412501504 bytes. Reference coexistence and ACPI/admission
estimate limits remain explicit.

Next: quantized KV reads and attention reduction, gating/output projection and
the complete original-weight attention layer. PLE, embedding/head, shared
reactive completion/state ownership, MTP/vision, quality and matched target
performance remain required.


## QSA pooling, scoring and device fault propagation — 2026-10-02

The [QSA C17/CUDA path](CUDA-QSA.md#pool-and-score-contract--2026-10-02) now adds
newly completed key pooling, RMS/RoPE and four-head scores. Its rotary modes
cover text, text-after-image offsets and absolute t/h/w history, preserving a
partial block across unaligned chunks. A guarded selector consumes pool/score
faults on the same CUDA stream without a host wait. No allocation, thread or
state publication is added; committed pooled prefix storage remains unchanged.

All **17 native cases** pass, including 256K/1M positions and variable-exponent
inputs. Scores and text/offset pooling match the captured compiled reference
bit-for-bit; image-axis pooling has an independent GPU FP64 check. Observed
FP64 pool error after BF16 boundaries is zero and maximum isolated score error
is 7.62939453e-06. Chunk/graph replay, upstream faults, exact heap selection and
restoration pass. This is synthetic operator qualification, not attention/model
quality, full vision, context extension or PP/TG performance evidence.

**18/18 Debug and ASan/UBSan CTests** pass locally and on ARM64, plus all 18
selection regressions. Memcheck/racecheck/initcheck pass every small/long/stress
suite with zero errors/warnings. The [receipt](benchmarks/2026-10-02/dgx-qsa-score/verification.json)
binds three 177-file snapshots, 26 native attempts (25 pass, one retained test
build failure) and 113 verified evidence files. The final snapshot differs from
the base qualification only in two stress-test files; production/core sources
are identical. At **14:34:58 UTC**, all 52 owned process identities are absent
and the same lease is free. GPU/platform peaks are 54/69.4 C; minimum sampled
MemAvailable is 11889721344 bytes. Reference coexistence and ACPI/admission
estimate limitations remain explicit.

Next: Q/K/V/indexer preparation with H32/int8 KV, attention and the original
attention layer. PLE, embedding/head, shared reactive completion/state ownership,
MTP/vision, full-model quality and matched target performance remain required.

## Native QSA selection through 1M positions — 2026-10-02

The [C17/CUDA QSA selector](CUDA-QSA.md) now implements stable top-block
selection and incomplete tails, including the MiaAI recipe's tiled radix path.
The launch bound selects the algorithm independently of cache capacity and
current position. Device position remains dynamic under graphs; invalid windows
or consumed nonfinite scores refuse before any ID is written. Its enqueue API
has no allocation, host wait, extra thread or state publication.

All **18 native synthetic cases** pass exact independent GPU heap-oracle,
chunk, graph, fault and input-immutability comparisons. They include 256K/1M
positions, signed-zero/tie ordering, threshold crossing, tails and ignored score
padding. This qualifies selection only, not original-weight attention, context
quality or fresh-prefill throughput. Pooling/scoring and rotary/KV preparation
remain necessary before connecting the full attention layer.

**17/17 Debug and ASan/UBSan CTest** pass locally and on ARM64. Both suites pass
GPU memcheck/racecheck/initcheck with zero errors/warnings. An initial long-suite
launch failure is retained: 255 registers/thread prevented a 512-thread block.
The corrected capsule uses explicit launch bounds and narrow key comparisons;
its largest short variant reports 128 registers/16-byte stack, tiled 40/zero.
No performance claim is inferred from these resource counts.

The [receipt](benchmarks/2026-10-02/dgx-qsa-select/verification.json) binds two
171-file capsules, 20 attempts (19 pass, one retained failure) and 84 verified
evidence files. At **13:55:51 UTC** all 40 recorded owned identities are absent
and the lease is free. GPU/platform peaks are 48/63.4 C; minimum sampled
MemAvailable is 13179252736 bytes. Reference coexistence, ACPI limitations and
admission-estimate scope remain explicit. Full model/reactive ownership, PLE,
int8 KV, MTP/vision, quality and matched performance gates remain open.


## Complete first linear layer in C17 — 2026-10-02

The [linear-layer composition](CUDA-LINEAR-LAYER.md) now connects original
layer-zero HC → projected DeltaNet → HC → MoE under one C17 span/lifetime
contract. GDN reuses HC group sums and MoE combination moves into residual
writeback. A device fault guard suppresses invalid output; a separate candidate
check covers recurrent/convolution states, residuals and PSS before owner use.
Input states/residuals remain immutable, with no enqueue allocation, host wait,
new thread or implicit state publication. The MoE weight binding owns validated
routed/shared views; experts remain quantized and only the small shared gate
expands on the GPU.

All **six original-weight layer cases** pass at 1/7/33 rows PP/TG, reading
1623123968 layer bytes plus 983040 calibration bytes per case. Decomposed
operator equivalence, uneven chunks, two graph replays, immutable inputs and
all five candidate-fault conditions pass. Conditional router error/bound ratio
is at most 0.00956404. These are synthetic layer inputs, not full-model quality,
context coverage or a target throughput result.

**16/16 Debug and ASan/UBSan CTest** pass locally and on ARM64. Original 33-row
PP/TG memcheck/racecheck report zero errors/warnings; focused HC/GDN/MoE
regressions pass. All 23 native arms exit zero. A local receipt-format assertion
failure is retained and corrected without changing test criteria. The
[receipt](benchmarks/2026-10-02/dgx-linear-layer/verification.json) binds 164 source
files and 95 verified evidence files. At **13:26:49 UTC**, all 46 recorded owned
identities are absent and the lease is free. GPU/platform peaks are 55/79.2 C,
minimum sampled MemAvailable 4904964096 bytes; reference coexistence and ACPI/
admission-estimate limitations remain explicit.

Next: attention/QSA and PLE complete the missing layer kinds, then model
embedding/head and shared reactive completion/state ownership. Fused HC, int8
KV, MTP/vision, full-model quality and matched performance remain required.


## Original HC weights and normalization convention — 2026-10-02

The [C17 HC loader](CUDA-HC.md#original-weight-binding-and-native-result--2026-10-02)
now owns validated down/injection/up bindings, exact quantized row stacks and
finite BF16-to-F32 scale staging. A bounded detector checks all configured
attention HC normalization vectors and refuses missing/ambiguous data. It uses
the pinned scale/delta thresholds with conservative F32-reduction intervals.
The actual 48-layer checkpoint uses **direct scales**: calibration reads
983040 bytes and reports median 1.04090347 with interval [1.04026764,1.04153930].
This occurs during loading, without adding per-step GPU work or CPU forward.

All **ten original-weight cases** pass: first-layer attention HC at 1/7/33 rows,
MLP HC and final mixer at seven rows, each PP/TG. Attention/MLP each read 4142080
HC payload bytes, the mixer 4116480, plus the calibration bytes per arm. GPU
projection/reduction envelopes pass; conditional nonlinear difference is at
most one BF16 step. Exact chunk, graph, alias and input-immutability checks pass,
and all mixed outputs have nonzero amplitude. These are HC operators on synthetic
activations, not a complete transformer layer or model-quality/performance result.

All 14 synthetic regressions pass. **14/14 Debug and ASan/UBSan CTest** pass
locally and on ARM64 with leak detection. Original attention HC at 33 rows passes
PP/TG memcheck and racecheck with zero errors/warnings. All 36 native arms exit 0.
The [receipt](benchmarks/2026-10-02/dgx-hc-weights/verification.json) binds the
149-file capsule and 147 hash-verified files. Postflight at **12:39:15 UTC**
verifies all 72 recorded owned identities absent and the same lease free.
GPU/platform peaks are 50/61 C; minimum sampled MemAvailable is 11995750400 bytes.
Reference coexistence, ACPI limitations and admission estimates remain explicit.

Next: complete first-layer C17 graph/weight ownership and guarded output/state
publication. Fused HC, attention/QSA, PLE overlap, int8 KV, MTP/vision, full shared
reactive completion, model quality and matched performance remain required.

## C17 hyper-connection operators — 2026-10-02

The [HC composition](CUDA-HC.md) now owns normalization → down projection →
activation/injection → up projection → stream mixing in C17. Native writeback
supports no branch, a BF16 branch, ordered MoE slots and ordered F32 partials.
All spans are checked before enqueue; exact H/HOUT aliasing is explicit, with
no new thread, allocation, host wait or early publication. The additive qmm
partial API supplies the model's 32-slice down projection and borrows group sums.
Readout currently uses five submissions; small-row fusion and shared executor
completion integration remain work.

All **14 synthetic GPU cases** pass: model geometry at 1/7/17/33 rows plus final
mixer, one-stream and eight-stream variants in PP/TG. Each also exercises six
writeback modes/layouts. GPU FP64 projection/reduction checks pass with maximum
aggregate error/bound ratio **0.294312**. Conditional nonlinear scalar GPU checks
observe zero BF16-step difference (allowed one). Chunk partitioning, in-place
writeback, immutable inputs and repeated graphs are exact. The 30 qmm regression
cases pass; no original-weight HC, full-model or throughput claim follows.

**13/13 Debug and ASan/UBSan CTest** pass locally and on ARM64 with leak detection.
Model-shaped 33-row PP/TG memcheck/racecheck report zero errors/warnings. Three
failed attempts remain: two test indentation warnings in the first build, and
two chunk-equality failures caused by fixture copies submitted on the default
stream. The final fixture orders copies and kernels on the same nonblocking
stream; production numerical kernels and exact equality criteria are unchanged.

The [receipt](benchmarks/2026-10-02/dgx-hc/verification.json) binds four 146-file
capsules, all 38 native attempts and 158 hash-verified evidence files. Postflight
at **12:14:14 UTC** verifies all 76 recorded supervisor/child identities absent
and the same lease free. GPU/platform peaks are 50/64.7 C; minimum sampled
MemAvailable is 11930468352 bytes. ACPI limits, estimated admission budgets and
reference coexistence remain explicit. No deployment or publication.

Next: original HC weight binding and normalization-scale convention detection,
then complete first-layer composition. Attention/QSA, PLE, int8 KV, MTP/vision,
the full shared C reactive owner, model quality and matched performance remain
required to complete the port.

## Original-weight DeltaNet branch in C17 — 2026-10-02

The [projected DeltaNet branch](CUDA-GDN-BLOCK.md) now owns input projection →
recurrence/normalization → output projection in C17. Its model binding validates
and stacks QKV/Z/b/a directly from the read-only MLX checkpoint, preserving
quantized bits and fragment layout. Gate parameters widen BF16 to F32 exactly;
there is no CPU forward. The output projection reuses the GDN group sums instead
of launching a redundant sum kernel. Submission retains explicit spans, one
stream, immutable initial states and unpublished candidates, without allocation,
threads or host waits. Full executor completion integration remains pending.

All **six original-weight GPU cases** pass: PP/TG at 1/7/33 rows, using the complete
layer-zero DeltaNet branch with synthetic activations/nonzero initial states.
Each arm reads **36280768 payload bytes**. Independent GPU FP64 projection checks
pass, and the BF16 branch projections exactly round validated native FP32 output.
Maximum output-projection error/bound ratio is 0.003264; the input projection has
observed exact agreement for these nonzero test inputs. Maximum GDN state/output
error-to-tolerance ratios are 0.002214 / 0.1897. Uneven chunks, repeated full-branch
CUDA Graph replay, reused sums and initial-state immutability pass exact checks.
This is still not a complete transformer layer, token generation or performance.

The 30 synthetic qmm regression cases pass. **12/12 Debug and ASan/UBSan CTest**
pass locally and on ARM64 with leak detection. Full 33-row original PP/TG
memcheck and racecheck report zero errors/warnings. The final test capsule adds
nonzero amplitude diagnostics/assertions only; production sources and GPU
oracles are identical to the sanitizer-qualified capsule. All 27 native arms
exit 0. The [receipt](benchmarks/2026-10-02/dgx-gdn-block/verification.json) binds
two 138-file capsules and 112 hash-verified evidence files. Postflight at
**11:25:21 UTC** verifies all 54 recorded supervisor/child identities absent and
the same lease free. GPU/platform peaks are 53/72.3 C; minimum sampled
MemAvailable is 9422884864 bytes. ACPI limits and reference coexistence remain
explicit; admission budgets are estimates. No deployment or publication.

Next: hyper-connection normalization/readout/writeback and complete first-layer
composition, followed by attention/QSA and the full C-owned graph. PLE overlap,
int8 KV, MTP/vision, shared completion, model quality and matched performance
remain required to complete the port.

## C17 DeltaNet and candidate-state reconstruction — 2026-10-02

The [DeltaNet composition](CUDA-GDN.md) now submits native CUDA decode,
prefill and accepted-prefix replay through bounded C17 spans. Input recurrent
and convolution states remain immutable; separate candidates are published by
the future owner only after completion and numerical/fault checks. No per-call
allocation, thread creation or host wait is introduced. The selected numerical
kernels retain the pinned arithmetic; no TensorFold serving runtime is linked.

All **20 synthetic GPU cases** pass on GB10 (both head configurations, PP/TG,
1/2/7/33/65 rows). A scalar GPU front matches exactly; an independent FP64
recurrence stays within the declared test tolerances. Maximum state/output
error-to-tolerance ratios are 0.001546 / 0.4645, not mathematical error bounds.
Uneven chunks, decode-prefix reconstruction, original-state immutability and
CUDA Graph replay pass exact checks. Memory/race sanitizers report zero errors
and warnings. **10/10 Debug and ASan/UBSan CTest** pass locally and on ARM64,
with leak detection. Original weights, full-model inference, MTP quality and
performance parity are not covered by this increment.

The [receipt](benchmarks/2026-10-02/dgx-gdn/verification.json) binds two 130-file
capsules, 14 native admission attempts and 60 hash-verified evidence files.
Twelve attempts complete with exit 0. The first test build's outdated CUDA graph
signature exits 2 and is corrected; a premature CPU admission exits 125 before
child launch because the own racecheck lease is held. Both are retained. At
**10:53:50 UTC**, all 27 recorded supervisor/child identities are absent and the
same own lease is free. GPU/platform peaks are 51/64.3 C, with ACPI limitations.
Minimum sampled MemAvailable during racecheck is 937652224 bytes; the 2048 MiB
admission estimate is not a memory cap or sufficient sizing evidence for future
larger sanitizer workloads. The reference service remains present, with its
recorded identity. Source/evidence are persistent; no deployment/publication.

Next: bind original DeltaNet projections/parameters, hyper-connections and
normalization; then attention/QSA and the full C-owned graph. MTP sampling,
int8 KV, PLE overlap, vision, shared-owner completion integration, model quality
and the matched throughput target remain required.

## Complete C17 MoE branch on original first-layer weights — 2026-10-02

The [MoE composition](CUDA-MOE.md) now owns router → top-k → grouping → gate/up
→ down → combination in C17. A native CUDA translation replaces the reference's
Triton router/selection/combination, while preserving BF16 boundaries and
ordered arithmetic. All storage/streams are explicit; submission allocates
nothing and waits for no device. Nonfinite router input suppresses final output
through the completed plan fault flag. HTTP and executor ABI are unchanged.

Native tests pass **12 synthetic + 2 original-weight cases**. Original tests
use the complete first-layer 513-entry expert table and real router/shared
gate, with 17 synthetic activation rows and top-k 10. Each original arm reads
1578559040 payload bytes. All entries are loaded; selection coverage is limited
to the tested inputs. GPU scalar references independently check routing and
projections, and exact combination, batch/C1 and CUDA Graph replay checks pass.
The maximum original router error/bound ratio is 0.002559; prefill down's is
0.01369. There is no complete transformer layer, model generation or performance
result yet.

Debug and ASan/UBSan CTest pass **9/9 locally and on ARM64**, with leak detection.
Synthetic and original memcheck/racecheck report zero errors/warnings. The
first native build's missing math-constants include is corrected; exit 2 and
its source capsule remain retained. The [receipt](benchmarks/2026-10-02/dgx-moe/verification.json)
binds three 118-file capsules, 19 native arms and 80 hash-verified collected files.
The last capsule adds 2049-row synthetic graph coverage for wide grouped
planning; all production source hashes are identical to the original-weight
qualification capsule. At 10:25:21 UTC all 38 recorded supervisor/child identities are absent and the
same own lease is free. GPU/platform peaks are 51/74 C, subject to the recorded
ACPI limitation. TensorFold remains loaded and unchanged in observed identity.

Next: hyper-connection normalization/injection and DeltaNet state/operations,
then attention/QSA and the complete C-owned graph. PLE overlap, int8 KV, MTP,
vision, full-model quality and the matched performance target remain required.

## Grouped MoE projections and original-weight GPU checks — 2026-10-02

The [CUDA expert library](CUDA-EXPERTS.md) now provides native GPU grouping,
gate/up SwiGLU and down projections behind a checked C17 ABI. Explicit expert
plane views read rank-three tensors, and C17 packing preserves their affine4
words and BF16 parameters in the upstream expert layout. The owner supplies
all buffers/stream, reuses one plan for both projections and must inspect the
completed invalid-ID flag before publishing. No HTTP dependency, CPU forward,
per-call allocation, thread creation or whole-model delegation is introduced.

Native GB10 tests pass **12 synthetic PP/TG cases** and **2 original-weight
PP/TG cases**. The latter use nine matrices from layer-zero routed experts
0/511 and the shared expert: 9216000 raw payload bytes per arm, with synthetic
activations/routing. Gate outputs match the independent GPU oracle exactly in
the tested cases. Maximum original-weight down differences are 1.863e-9 for TG
and 1.304e-8 for PP. PP also passes an independent FP64 GPU accumulation bound;
the largest error/bound ratio is 0.01050. BF16 down exactly rounds the validated
native FP32 output. Selected-row batch/C1 results are bit-identical.

The first original attempt is retained with exit 2: a one-output-ULP BF16 check
failed near a cancellation zero. Only the test oracle changed, adding the
input-dependent FP64 check and exact conversion control; production kernels
are unchanged across source capsules. Synthetic and original-weight memcheck
report zero errors; racecheck reports zero errors/warnings. Debug and ASan/UBSan
CTest pass **8/8 on x86 and ARM64**, including leak detection.

The final review adds a C17 guard against signed loop-index overflow for an
extreme prepared launch capacity, with a regression fixture. The final native
build, CPU/sanitizer fixtures and GPU cases pass again; numerical kernels remain
unchanged. The [receipt](benchmarks/2026-10-02/dgx-experts/verification.json) binds
three 110-file source capsules, binaries, all 24 native attempts and 99 hash-verified
collected files. Postflight at 09:50:06 UTC verifies all 48 recorded owned
supervisor/child identities absent, unchanged source files and the same lease
free. GPU/platform peaks are 46/57.9 C; ACPI observations are not per-core CPU
qualification. TensorFold remains loaded. No `.157` action, foreign termination,
installation, tuning or deployment occurred.

Remaining: router selection/mixing, full tensor graph, DeltaNet/attention/QSA,
PLE overlap, int8 KV, MTP/vision, shared-owner completion integration, model
quality and matched performance. Operator batching and asynchronous enqueue are
not a measured reactive speedup or complete-model inference.

## Complete index and typed Qwen MLX configuration — 2026-10-02

The C17 weight library now opens a complete Safetensors index, pins its directory
and shard FDs, validates bidirectional tensor membership/total extents, applies
aggregate metadata/file limits, and resolves affine triplets across shards.
The [typed Qwen config reader](QWEN-MLX-CONFIG.md) preserves attention/RoPE,
DeltaNet, MoE/hyper-connections, QSA, PLE, EOS, MTP and vision geometry behind
a bounded, locale-neutral C parser. These are model facts, not runtime capabilities.

Native `.158` ASan/UBSan execution opens the actual downloaded checkpoint:
**22 shards, 3747 tensors, 953983 metadata bytes read**, 113209155128 declared
tensor bytes. No payload read or GPU context was requested. Header accounting
includes all 22 eight-byte length prefixes; it agrees with the earlier Python
audit's 527431 JSON header bytes. The checkpoint's 262144 context, 64 rotary
dimensions, one MTP layer and 27 vision layers parse successfully.

Debug and ASan/UBSan CTest pass **7/7 on x86 and ARM64**, with leak detection.
New tests cover wrong/missing/unlisted tensors, decoded duplicate keys, paths,
physical aliases, pinned directory/symlinks, mutation, short reads/EINTR, FD
cleanup, aggregate-byte refusal, typed geometry and unchanged failed outputs.
The initial local build refusal at 87.375 C is retained (no child, exit 125).
The [receipt](benchmarks/2026-10-02/dgx-index/verification.json) binds the 99-file
source capsule, native binaries, actual exits and 29 hash-verified collected files.

All seven remote arms exit 0 under fresh own lease/admission. Postflight finds
all 14 recorded supervisor/child identities absent and the same lease free;
TensorFold remains loaded. Source/build/evidence remain in persistent isolated
LIE paths. No install, tuning, foreign termination, deployment or inference.

Next: bind dense/expert model tensors, validate original-weight numerical
operators, then wire the C-owned Qwen graph/state. PLE overlap, QSA/KV, MTP,
vision, model quality and the matched performance target remain open.

## First native GB10 numerical port — 2026-10-02

The [CUDA affine32 slice](CUDA-QMM.md) exposes the selected TensorFold PP/TG
numerical kernels through a validated C17 ABI, with caller-owned streams and
buffer lifetimes. CUDA/C++ remains inside the opt-in numerical library; there
is no upstream serving runtime, HTTP dependency or CPU model fallback.

Native `.158` qualification passes 30/30 synthetic operators, including ragged
shapes, exact selected-row batch/C1 invariance, both output dtypes and split-K 8.
Compute Sanitizer reports zero memory errors and zero race errors/warnings.
Core CTest passes 5/5 Debug and 5/5 ASan/UBSan on both x86 and ARM64; the runner's
eight CPU failure fixtures pass on both. The local initial thermal refusal is
retained. See the [source/binary/result receipt](benchmarks/2026-10-02/dgx-cuda/verification.json).

All ten native arms use an independent own nonblocking lease and observed
admission. Postflight confirms 20 owned supervisor/child identities absent and
the unchanged lease free. The TensorFold reference stayed loaded; source/build/
evidence live in a persistent LIE-owned remote capsule. There was no install,
tuning, deployment, foreign termination, model-payload read or model benchmark.

Next: checkpoint index/config binding and original-weight operator comparison,
then the C-owned Qwen CUDA graph/state. The full port and matched performance
target remain open, including PLE/QSA/int8 KV, MTP, vision and concurrency.
The operator enqueue contract alone is not reactive inference or a speedup.

## Spark host ownership clarified — 2026-10-02

The operator dedicates `.158` exclusively to this worktree. Main/Q2 messaging
is no longer an ownership prerequisite for Spark work; fresh run admission and
the existing reference-service boundary remain. The local messaging connector
failure does not block development. [Recorded assignment](COORDINATION.md#dgx-spark-fork--dedicated-158-assignment-2026-10-02).
No remote operation, code change or new test run occurs in this policy update.

## C17 Safetensors/affine4 input slice — 2026-10-02

The DGX fork now has `lie_weights`: a dependency-free C17 shard reader and
affine4/group32 binding, row-range staging and TensorFold fragment packing.
Open reads bounded metadata only; payload reads are explicit. The packing keeps
quantized nibbles and BF16 scales/biases unchanged. The selected TensorFold
derivation retains its MIT notice. This library is available in the headless
composition and adds no HTTP behavior, thread, device launch, model forward or
executor/state capability. [API, ownership and remaining work](WEIGHTS.md).

The user's Strix clarification is confirmed against pinned Gufo source: ngram
tables already use on-demand `pread`, attempted `O_DIRECT`, an 8 MiB cache budget,
up to 32 I/O workers, and overlap with GPU layers before PLE. TensorFold's recipe
adds next-chunk read-ahead. C17 extraction must preserve the existing benefit;
any incremental speedup needs a matched comparison. The
[corrected analysis](TENSORFOLD-EXTRACTION.md#ple-io-overlap-the-first-prefill-target)
does not attribute the existing behavior to a new reactive feature.

Local Debug and ASan/UBSan CTest both pass **4/4** in `dgx-weights-r5`, including
the new parser/read/packing fixture and existing core/state regression tests.
Leak detection remains enabled; sanitizer execution uses the already qualified
outside-ptrace path. Build parallelism is capped at two. Thermal refusals are
retained in R2/R3/R4 (exit 125, child not launched; CPU 88.375/90.125/95.5 C).
Final successful builds/tests run below 85 C, with the existing lower per-sensor
limits unchanged. [Tracked verification](benchmarks/2026-10-02/dgx-weights/verification.json)
binds source/binaries, actual exits and evidence digests. No `.157` or `.158`
execution, original-weight payload access, CUDA build/run or performance claim.

Next: whole-checkpoint index/config binding and the raw-pointer CUDA affine32
primitive; then bounded PLE read-ahead and the rest of the Qwen graph. The main
thread's separate SSD qualification is not changed or merged by this fork.

## DGX Spark / TensorFold extraction fork — 2026-10-02

`feature/dgx-spark` is isolated from the SSD/core worktree at checkpoint
`07427b1`. The [platform audit](DGX-SPARK.md) and
[execution extraction](TENSORFOLD-EXTRACTION.md) pin TensorFold v0.3.6.3 and the
official Mia AI patches, distinguish the live `.158` eight-patch reference from
the current nine-patch recipe, and map the C17/model/CUDA boundaries. The existing
`.158:8000` service and its local edits are untouched. No benchmark request,
GPU build/run, model conversion, tensor payload hash/read, install or tuning.

Bounded metadata inspection verifies the declared shapes/extents/index of 3747
tensors in 22 existing Vontra MLX affine32 shards, reading 527431 header bytes.
PLE tables account for 32000153600 payload bytes. MTP and vision tensors exist;
their presence does not make them LIE capabilities. Header/stat checks are not
whole-weight integrity checks. Raw observations remain in `evidence/dgx-158-*`.

Prepared CMake profiles reject a false ARM compiler label and incompatible HIP
selection before archive/dependency discovery. `tools/inspect-safetensors.py`
provides a bounded metadata-only audit; no numerical library or public unused
device abstraction is added. C17 core/executor/state/metrics code is unchanged.

With the fork's explicit authorization for local non-performance checks,
`dgx-local-r1` passes 8 metadata fixtures, 7 configure checks and 3/3 headless CTest.
Debug and ASan/UBSan builds use at most two jobs. Initial sanitizer CTest exits 8:
all three tests encounter LeakSanitizer's ptrace restriction in the sandbox.
The unchanged binaries rerun outside sandbox tracing in `dgx-local-r2` pass
3/3 with leak detection still enabled. Every command and the failure are retained;
sampled CPU peaks stay below 69 C under the 85 C/lower-sensor-limit guard.
These local x86 synthetic checks are neither ARM execution nor CUDA inference.
The [tracked receipt](benchmarks/2026-10-02/dgx-spark-audit/verification.json)
includes source hashes, real exits and thermal samples' peaks; the same audit
directory retains the bounded model metadata and observed reference identity.

Next implementation: same-format C loader/packing and one C-boundary CUDA affine32
primitive, then the AR graph with PLE staging/QSA/KV, followed by MTP concurrent
verification and vision. Performance parity requires matched physical input,
configured slots, cache policy, MTP and sampling; it is not established here.


## C17 component state and default RAM retention — 2026-10-02

The user's clarification is implemented: RAM retention defaults on (4 GiB,
lazy allocation), SSD remains off and pending. State layout/allocation and
prefix lookup/budgets/LRU are extracted into C17; Qwen AR component geometry
is a C model module. HTTP and `--suite core` share the same engine cache.
No opaque Gufo serializer is used. The explicit friend-access variant changes
three declarations in two pinned headers, rebuilt separately; active numerical
execution remains delegated. Exact-generation resume, SSD, MTP and vision remain
pending. [State contract](STATE.md), [ABI](ABI.md) and [provenance](../third_party/README.md)
record this boundary.

New coverage includes headless capture/restore, domain/layout rejection,
independent clones, budget eviction, cancellation, fail-closed mutating faults,
cache-aware Chat/Responses and default-on/off bench graphs. `.157`
`reactive-cpu-r12` passes headless 3/3, Debug 26/26 and ASan/UBSan 26/26; all nine
configure/build/CTest commands exit 0. R11 also passed. R10 retains two failed
HTTP assertions that assumed cold/warm usage equality or selected usage from
the timing SSE frame; both expectations were corrected, without hiding failure.
Local compile failures R1/R3/R4 are retained alongside corrected R2/R5/R6 and
the successful HIP link receipts; no test or model ran on the editing host.

`--suite state` adds paired full-logit qualification (greedy, seeded sampling,
independent clone) with completed capture/restore/tail timings. GPU campaign
`state-gpu-r1` now passes **16/16 arms** under the [predeclared protocol](STATE-GPU-PROTOCOL.md).
Exact logits/output pass at 512/8192/131072 tokens and 4096-to-8192 extension;
cache-off frontiers match the pristine historical provider. Core warm-cache
TTFT falls from 98384.31 to 224.93 ms at 128K; whole-request throughput rises
from 1.24 to 24.08 tok/s. C8 aggregate complete-wall throughput rises from 51.14
to 106.02 tok/s, with effectively unchanged per-job TG and no added threads.
These are repeated identical-prefix savings, not faster fresh PP. Default-on
HTTP passes on port 8000. [Full values, cold samples, graphs and limits](STATE-GPU-RESULT.md)
are retained; SSD/MTP/vision remain pending.

Runtime checkpoint `4fe6231`; 153 GPU evidence files SHA-verified. Final postflight
at 04:06:08.842 UTC records 32 owned child/supervisor identities absent, KFD empty,
and four unchanged/free leases. Controller retirement was observed separately;
the window was returned to Q2 before offline analysis. No permanent listener,
publication or DS4 mutation.

## First core GPU regression passed — 2026-10-02

`core-gpu-r2` completes all 13 declared arms on `.157`, all exits 0, with the
successful baseline HTTP arm explicitly retained from failed R1. Baseline
`2ba01ed` and candidate engine `81c2f60` use identical official Gufo archives;
helpers are at `04a0642`. Tokens and executor PP/TG frontier hashes match;
core physical replay and HTTP request/output/usage/finish comparisons also pass.

Matched executor median changes stay within 1%. At 131072 fresh tokens, PP is
1347.00 -> 1342.70 tok/s; C8 pure TG is 106.98 -> 107.09 tok/s. The largest HTTP
first-text median increase is 0.35%. Direct C8 core records 128 eight-row batches
and 51.09 output tok/s over total wall, including prefill. These timing scopes
remain distinct; extraction does not introduce a new numerical/reactive gain.
Actual inference thread samples are 35 executor / 36 core-or-HTTP, with loader
totals 51/52. C8 adds no per-request owner threads.

CPU headless/Debug/ASan checks already pass on `.157` (`reactive-cpu-r9`). All
121 collected GPU files verify against their hashes. Closure at 02:13:52 UTC:
owned identities retired, empty KFD, four unchanged/free leases; the controller
and port 8000 are also retired. The window was returned to the Q2 thread.
Full tables, ranges, thread census, retained preflight failure and graphs:
[GPU result](CORE-GPU-RESULT.md). Pi itself was not rerun; numerical ownership,
RAM/SSD reuse, MTP/vision and 1M remain open. Earlier entries below are historical.

## First core GPU regression campaign prepared — 2026-10-02

The operator authorized the first extraction's original-weight GPU test. New
Release builds compare baseline `2ba01ed` and core `81c2f60`, with identical
verified official Gufo archives. `run-bench.py` now binds core input basename,
size and hash to the staged manifest; `smoke-model.py` accepts explicit private
ports and both supervisors record process thread/RSS observations. New fixture
checks cover malformed, ambiguous, changed and symlinked input declarations.

`.157` receipt `reactive-cpu-r8` passes headless 1/1, Debug 23/23 and ASan/UBSan
23/23; all nine configure/build/test exits are 0. The core benchmark suite now
has seven checks. No new engine/provider code changed after `81c2f60`.
The predeclared [GPU protocol](CORE-GPU-PROTOCOL.md) covers HTTP lifecycle and
latency, C1/2/4/8 and fresh 8192/131072-token prefill with exact physical replay.
GPU results are pending; source-bound CPU evidence is not GPU qualification.

`core-gpu-r1` completed the baseline HTTP performance/lifecycle arm, then the
candidate preflight refused port 8000 before model load. Both owned processes
retired, KFD was empty and all four locks were free. The preflight socket lacked
address reuse after server-side TCP close; a new private-port regression fixture
checks both active-listener refusal and retired TIME_WAIT reuse. The corrected
helper uses SO_REUSEADDR (not SO_REUSEPORT). R1 remains FAILED; its successful
baseline arm is retained with explicit hashes for the continuation.
`reactive-cpu-r9` passes headless 1/1, Debug 23/23 and ASan/UBSan 23/23,
including eight core-benchmark checks and the TCP regression. All exits are 0.

## Shared C17 core and direct benchmark implemented — 2026-10-02

`lie_core` now owns the existing reactive worker independently of the HTTP parser:
neutral deep-copied messages/tools, raw text/physical-token inputs, model/job
lifecycle, bounded admission, ready-row batching, demand, cancellation, snapshots
and retirement. The protocol library translates/frees parsed requests; no JSON
object or SSE state owns a core job. `lie/core.h` is experimental client API 1;
executor ABI 2 and the numerical Gufo pin remain unchanged.

`synapse-lie-bench --suite core` directly consumes those jobs and exports physical
input/output witnesses, per-job PP/decode call times, client first-token/total
latency and cohort throughput over total wall time, with optional plots. Historical
executor and HTTP modes retain their separate timing meanings. No new GPU rate is
claimed. Input copy and retained token witnesses add host cost that still needs
measurement. Tool-output semantic events, cache/MTP/vision and evaluation logits
remain open; the library extraction does not complete those engine features.

Coordinated `.157` receipt `reactive-cpu-r7`: headless build 1/1, full Debug 23/23,
ASan/UBSan 23/23; all nine commands exit 0. The six core benchmark tests include
actual graph export. Original-weight execution did not run; Pi/node were not
available to the private CPU runner. Full logs, exact source SHA-256 inventory
and runner remain under local `evidence/reactive-cpu-r7/`. See
[scope, limitations and next gates](CORE-EXTRACTION.md).

Next: bind the core input manifest in the coordinated supervisor, qualify the
refactor with the GPU, then implement RAM prefix reuse and complete hybrid state,
optional SSD, MTP/vision and measured model/numerical extraction. No deployment,
push, merge or dependency installation occurred. The earlier design-only entries
below describe their historical checkpoints, before this implementation.

## Reactive core invariant and historical thread audit — 2026-10-02

The shared-core extraction must retain reactive inference: bounded demand/output
credit, immediate ready-row scalar/native-batch dispatch, one device owner,
bounded prefill, cooperative cancellation and completed-work retirement for
every client. Synchronous provider calls remain a separate internal boundary;
moving ownership out of HTTP must not turn generation into an unbounded blocking
loop or duplicate scheduling in clients.

Source and archived harness inspection confirms one direct-benchmark model
caller, or one server device worker plus its HTTP main loop. C1/2/4/6/8 count
sequences, not CPU model threads. The earlier `performance-http-r1` process
observer contains 693 samples, all with 36 OS threads after warm-up. Gufo has
a separate PLE reader pool capped at 32; exact per-TID attribution was not
recorded. Later reactive/full-prefill campaigns did not record process thread
totals, so their application roles and measured older OS count stay distinct.
[Thread scope and receipt](INFERENCE-REACTIVE.md#thread-topology-of-the-retained-tests).
This is a read-only evidence audit and documentation update, with no new GPU
run, runtime change or performance result.

## Shared engine core required before cache implementation — 2026-10-02

The owner clarified that HTTP is a client/protocol layer; engine features must
live in one C17 core reusable by `synapse-lie-bench` and future `lie-chat` and
`lie-eval`. Corrected the architecture diagram, ownership contract and next-step
order accordingly. The core owns lifecycle, scheduling, state/cache, MTP/vision,
model semantics and typed execution observability. HTTP owns parsing and wire
projection. Direct physical-token input preserves benchmark/evaluation semantics.

Source audit confirms partial sharing today: `lie_inference` and `lie_flow` are
common, while `lie_runtime` combines worker and protocol files. The worker owns
`lie_chat_request`, including `json_owner` and transport options; the direct
benchmark independently manages sequences. A shared dispatcher does not yet
establish shared engine lifecycle/cache. The first implementation step is now
the extraction plus an actual direct-core benchmark consumer, before RAM/SSD
features. The executor diagnostic path remains a separately labelled scope.

This checkpoint updates requirements and documented boundaries only. No new
`lie_core` library, client, runtime API or cache implementation is claimed.
Validation: local documentation links/anchors and Git whitespace checks; no
runtime tests or GPU run in this increment. The ensuing ownership refactor
requires direct and HTTP tests plus ASan/UBSan on `.157`.

## C17 separation and cache/MTP/vision assessment — 2026-10-02

Documentation-only assessment: start separating engine policy, model-family
semantics and device/numerical capabilities now, before adding more session-state
features. The present C boundary still delegates model loading/binding,
tokenization, sampling, hybrid state and forward to Gufo C++ classes. Target
C17 ownership of these responsibilities in measured slices; complete removal
of retained C++/HIP kernels and runtime dependencies is a separate explicit gate.
No replacement, ABI symbol, cache flag, MTP or vision capability is implemented
by this assessment.

The first runtime deliverable is C-owned RAM prefix lifecycle/budgets and complete
version-qualified hybrid capture/restore, then optional default-off SSD storage
with explicit directory/quota and bounded staging/I/O. Contracts now include
verified MTP output bursts, rollback/RNG/predictor identity, image identity and
multimodal restart inputs. Existing Gufo snapshot support alone does not include
the external sampler or serialize image pixels. Model-family, weight packing
and platform support remain independent qualification axes; the parallel format
audit does not require a simultaneous engine rewrite.

Updated [backend assessment](BACKEND.md#separation-assessment--2026-10-02),
[architecture](ARCHITECTURE.md), [planned ABI](ABI.md#planned-state-mtp-vision-and-owned-execution-contracts),
[state design](STATE.md), metrics and README. Corrected stale one-row/no-batching
and pending-Pi statements against existing evidence. Validation is documentation
consistency and Git whitespace/link checks only; no source/build/model/GPU work,
new CPU fixture result or numerical/performance claim in this increment.

## Extended-context benchmark client and closure audit — 2026-10-02

The new HTTP `long-context` preset supplies varied deterministic numeric records
at 258794/524288/786432/1004581 prompt targets, output64, physical-count checks,
corpus export/replay, graphs and an hour socket timeout. Capacity and RoPE are
recorded operator declarations; they do not enable backend support. Comparisons
reject different declarations. Current LIE inference remains native 262144;
the pinned provider lacks YaRN and rejects greater capacities in two layers.
No new GPU run, model access, provider change or host tuning occurred.

Fresh `.157` fixtures in `reactive-cpu-r6` pass **21/21 debug and 21/21 ASan/UBSan**,
all six commands exit 0. The client contract includes a synthetic million-token
usage case, exact corpus replay, output-room rejection and scaling mismatch.
[CPU receipt](benchmarks/2026-10-02/long-context-cpu-receipt.json).
These are wire/accounting fixtures, not real million-token inference.

The [closure matrix](TEST-COVERAGE-LONG-CONTEXT.md) lists missing repetitions,
HTTP/cache protocols, MTP/quality/vision/loading/memory tests and the real 1M
implementation gates. It also explicitly distinguishes the measured 4.11x gain
over scalar interleaving from the unproven benefit over existing native batching.

## Full-prefill and HTTP campaign completed

`reactive-suite-r5` on `.157` passed 21:57:54–22:19:05 UTC, 2026-10-01.
Twelve direct samples (six sizes, n=2, no discarded warm-up) reach 258794
physical prompt tokens with TG128; each point preserves exact repeat output
and full PP/TG frontiers. Median full PP is 1531.83 at 8192, 1457.88 at 32768,
1354.82 at 131072 and 1270.51 at 258794 tok/s; corresponding TG at the last two
points is 24.73/23.89 tok/s. All actual outputs have 128 tokens.
HTTP adds six full-prefill observations, ten 256-token shape observations
(mean 25.88 output/complete-wall tok/s) and a two-turn 100K conversation.
The latter takes 69.76/71.79s, confirming full-history re-prefill without cache.
Three calibration requests per applicable HTTP preset stay outside averages.
All helper/model/client exits 0; controller/children absent, KFD empty, four
unchanged leases free. Thirty-three collected files match their hashes.
[Full values, times, plots and limits](FULL-PREFILL-HTTP-RESULT.md).


## HTTP 256K and direct Pi acceptance — completed with retained harness failures

Server and worker now admit context through 262144 total tokens, with a dedicated
context CLI parser rather than the 16-bit port parser. HTTP/parser body bounds
are 8 MiB, history bounds 1024 messages, default request deadline 600 seconds;
physical prompt plus requested output must fit, without truncation. The isolated
Pi profile advertises the same limits and a 630-second provider timeout.
`reactive-cpu-r4` on `.157` passed 20/20 debug and 20/20 ASan/UBSan, all six
command exits 0. New fixtures cover >1MiB Chat/Responses, exact byte/message
bounds, 256K chunk accounting and rejection before forward. These are CPU fixtures.
The HIP-linked `http256-r1` server now passes original-weight Chat/Responses at
262075 prompt tokens. Pi 0.87.1 on `.155` passed real read/edit/read over direct
HTTP `.157:8000` in 24.02 s, without a tunnel. Pi/Node remain absent on `.157`.
The firewall-blocked 19879 attempt and a later SCP-marker collection race are
retained as failed campaigns despite their separately passed capacity/Pi checks.
Both servers retired with exit 0, empty KFD and four unchanged free leases.
See [HTTP-256K-PI.md](HTTP-256K-PI.md) for exact evidence and limits.


## Reactive inference GPU comparison passed and persistent checkpoint

The source now lives at
`/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/openai-reactive-api`.
The old `/tmp/synapse-lie-pi-tools` copy was removed only after all 1608 files
matched and Git worktree registration was repaired across the filesystem move.
The prior benchmark/report/graph checkpoint is `ad02a01`.

The shared C17 `lie_inference` dispatcher now reserves output credit for ready
sequences and calls scalar or native batch decode immediately. It is used by
both the production worker and `synapse-lie-bench`; `--execution serial` keeps
the previous direct path for A/B. Server admission supports up to eight active
sequences, while one remains the default. ABI-2 layouts remain unchanged;
explicit additive admission and per-row completed-outcome entry points carry
no upstream types. New counters distinguish batch calls and selected rows.

Final `reactive-cpu-r3` passed 19/19 debug and 19/19 ASan/UBSan on `.157`,
including error-terminal metadata ordering; fixtures remain NOT-INFERENCE.
After the operator renewed the free GPU window, `reactive-suite-r2` passed
19:24:01–19:59:02 UTC on 2026-10-01 using code checkpoint `0e2bd45`.
Original-weight HTTP lifecycle, Responses, native tools and the seeded
heterogeneous serial/concurrent pair pass; the pair observes 32 native batches.
Direct serial/reactive comparisons use one warm-up and three measured samples
per point at C1/2/4/6/8 and occupied context 0/16K/128K. All physical/output IDs
and full PP/TG frontier hashes match. C8 decode is 107.15 versus 26.08 token/s
(4.11×); all C1 decode medians differ by at most 0.35%. Prefill remains sequential,
and no PP gain or new HTTP speedup is claimed.

All five helpers and GPU children exit 0; final postflight observes unchanged/free
leases, absent owned processes and empty KFD. All 43 archived files and 67 bound
source files verify. The earlier `reactive-suite-r1` refusal at 18:51:29 UTC
(occupied pipeline lease, exit 1, no model attempt) remains preserved.
See [REACTIVE-INFERENCE-RESULT.md](REACTIVE-INFERENCE-RESULT.md).

## Earlier simplified 128K and concurrency comparison

The reusable C17 `synapse-lie-bench` implements AR depth, concurrency, loading
and memory-estimate suites, JSONL evidence and optional SVG/PNG/CSV/JSON exports.
On `.157`, matched original-weight direct-executor single runs passed all eight
depths through physical prefix 131072 (133120 total prompt tokens). At that depth
LIE TG is 24.67 token/s versus direct Gufo 24.71; all physical/output IDs and full
frontier hashes match. Matched concurrency 1/2/4/6/8 passed: at eight users LIE
aggregates 26.07 versus native Gufo batch 107.03 token/s. That measured adapter
used single-row decode; the shared-dispatcher increment above addresses this gap.

Fresh CPU fixtures passed 18/18 debug and 18/18 ASan/UBSan, including the
small-context calibration regression and graph exports. The initial suite retains
its FAILED root and actual exit 1 before any multi sample; the corrected follow-up
ran only missing arms and completed PASS (all six helper/child exits 0).
Final owned PIDs are absent and no known lease holder is observed. These are
simplified direct AR measurements, not HTTP
128K/cache support, MTP or independent numerical qualification. See
[BENCHMARK-RESULTS.md](BENCHMARK-RESULTS.md) and
[CONTEXT-COMPARISON.md](CONTEXT-COMPARISON.md).

## Earlier serial-runtime performance and DS4 coverage

The `.157` GPU performance matrix passed on 2026-10-01: nine direct C1
measurements, 110 measured HTTP requests plus 22 warm-ups across 16 configurations,
24-client admission burst (8 completed, 16 capacity refusals), and the real-model
cancellation/backpressure/isolation suite. CPU fixtures passed 17/17 in debug
and 17/17 with ASan/UBSan on `.157`. Runtime binary remains the earlier API-qualified
`213c91e` build; harness changes add measured clients and prompt metadata.
All four leases were free/unchanged and owned processes absent at final postflight;
KFD was empty. No deployment or publication.

Direct PP medians are 999.65 / 1648.11 / 1608.97 token/s for physical prompt
counts 502 / 2042 / 8191; TG medians 26.87 / 26.07 / 25.98 token/s. C2 serving
roughly doubles request latency with similar aggregate throughput: no reactive
inference speedup is demonstrated. Full timings, sampled resources and limitations
are in [PERFORMANCE-RESULT.md](PERFORMANCE-RESULT.md).

[DS4-COVERAGE.md](DS4-COVERAGE.md) records the read-only comparison. Coverage is
not equivalent: vision, MTP, native batching, prefix/snapshot state, extended
sampling and long-context qualification remain among LIE's missing capabilities.
Neither API completeness nor DS4 historical numerical qualification is inherited.

## API implementation

Worktree `/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/openai-reactive-api`, branch `feature/openai-reactive-api`, created
from `develop`, then fast-forwarded to the existing native-tools base `e3d0c7a`.
The original worktree remains untouched; no merge, push or deployment.
On 2026-10-01 the linked worktree moved out of `/tmp` at the operator request;
all 1608 transferred files matched before removing the old copy. Benchmark
checkpoint: `ad02a01`. Historical evidence retains its original paths.

User direction: general OpenAI functionality, compatible clients through their
ordinary protocol; C reactive execution, tests on `.157` with GPU. New Responses
normalization/wire and sequence sampling build on the typed native tool API and
existing bounded flow. General API coverage remains incomplete; see
[the exact capability matrix](OPENAI-REACTIVE.md).

Remote `openai-reactive-cpu-r3`: all 16 CTest suites pass in debug and with
ASan/UBSan. Local HIP link succeeds against the pinned LIE-owned upstream build.
The earlier compile type mismatch (`int32` prompt versus upstream unsigned
sampler history) and its actual exit code are retained under
`evidence/openai-reactive-build-r2`; the adapter now explicitly copies the typed
history. Original-weight GPU runs `openai-reactive-gpu-r2/r3` passed lifecycle, Responses
JSON/SSE, seeded sampling and a native function round trip. Final server/helper
exits are 0; all four unchanged leases are free and KFD empty at postflight.
See [the precise result and limits](OPENAI-GPU.md).
These statements do not qualify independent numerics, performance or deployment.

# Resumption — original-weight serving smoke and C1 baseline, numerical gate open

Owner: synapse-lie fork; DS4 remains the other agent's project.
Repository: `/home/paperboy/workspace/projects/synapse-linux/synapse-lie` on `.155`.
Branch: `feature/initial-runtime`, from `develop` seed `ce3ce59`.
The runtime increment starts at `79625ce`; the resumed smoke/runner fix starts
at `b7de609`. No workflow or independent review is claimed.

## Current direction — Q2 withdrawn; operate Unsloth with Pi

The owner requested cancellation/replanning of the Q2 work, then prioritized
making the current Unsloth-backed runtime usable from Pi. Active implementation
was restored to **`4307486`**, removing Q2 overlays, fixtures and build helpers.
C17 runtime/server and the original UD adapter are retained unchanged. Historical
reports/evidence and qualified builds are preserved, not active Q2 support.
The [replacement plan](REPLAN.md) puts Pi tool operation first and any future Q2
reference measurement before another port. No new GPU result is implied by rollback.

Rollback is committed as **`ffca17e`**. A proportional baseline check passed 13
CPU suites with ASan/UBSan. A deferred Q2-restart task is in the Synapse backlog;
that capture does not authorize another port or GPU run.

## Server tools — implemented; native Pi CPU round trip passed

The owner rejected a Pi-specific bridge and required completion of the server.
The unexecuted client draft was withdrawn into `pi-client-bridge-rejected-r1`;
no global Pi configuration was changed. New C17 input/output parsing supports
OpenAI tool declarations, structured calls, correlated results, tool choices,
JSON/SSE results and bounded complete-turn validation. The original native Qwen
template is used through an additive C ABI entry point. No numerical kernels,
weights, source dependency or DS4 artifact changed.

`server-tools-final-cpu-r1`: **15 CPU suites pass with ASan/UBSan**, including
nested nonfinite-value rejection and buffered-tool cancellation/error accounting.
The new production candidate `build/server-tools-linked-r2/synapse-lie-server` links unchanged pinned
provider archives; **16 CPU suites pass**, including the actual Qwen formatter.
All compilation/tests are serial/local and GPU-masked. `server-tools-pi-cpu-r4`
proves the installed Pi's **standard OpenAI provider** consumed a structured call,
executed its real `read`, returned the file content and received a final reply
from the synthetic server. It is not model inference. The earlier Pi fixture
failed because 4096 context equaled Pi's fixed safety margin, reducing the output
budget to one token; raw trace/exit and diagnosis remain. The normal profile now
uses matching server/client context 32768, without changing Pi itself.

The actual Unsloth tool session, 32768-context memory/correctness and updated
serving/PP/TG behavior remain untested. No model/GPU run, remote staging, permanent
listener or new lease was started. Current coordination is required before that
next gate. [Exact scope and setup](SERVER-TOOLS.md).

The Q2 sections below are dated records of the now-withdrawn experiment.

## Historical first real Q2 model test — matched performance never established

`q2-model-first-gpu-r1` completed at **2026-10-01 10:15:04 UTC** on `.157`.
The actual antirez Q2 loaded in **11.638 s**, answered exactly `4`, and generated
128 tokens counting from 1 through 46, with finite checked frontier logits.
The second fresh session had **458 physical prompt tokens**, **368.18 PP tok/s**
and **19.79 TG tok/s**. No benchmark warmup/repetitions or matched comparison:
these results do not prove preserved performance versus the historical UD ~26.

Only an isolated test overlay/executable was enabled. Production upload/link
refusals are unchanged. After the operator dedicated the machine to the model,
the proposed 53.5 GB cumulative allocation cap and 32 GiB reserve were removed
before execution. PLE stays disk-addressed with direct-I/O-only test readers;
reported/cumulative bytes are not an independent resident peak. No CPU forward.

Actual binary: `q2-model-first-relink-r1`, using unchanged HIP archives from
`q2-model-first-build-r2`. Both retain Git base `c0d6c6d` plus their source diffs;
no source-SHA inventory was added. All four leases, current preflight and start/end
registration were used; child/supervisor exited 0 and model stat/artifacts stayed
unchanged. At **10:18:10 UTC** both identities were retired, KFD empty and the four
unchanged leases free. No pending GPU job or standing authorization remains.
See [scope, timings and evidence](Q2-FIRST-MODEL.md). Next is matched UD/Q2
performance and independent quality, not another synthetic-only model verdict.

## Earlier Q2 preflight change closed — local build/tests only

The private `Executor::Create` now validates the entire Q2 descriptor profile
before construction or HIP calls. All gate/up/down expert counts and nonempty
storage must match, alongside geometry, layer count and workspace capacity;
up-only mixed formats are also detected. The C17 planner has 720 single-field
rejection fixtures. No kernel arithmetic, `RowScratch`, upload refusal or
production provider change is included.

`q2-admission-linked-r1`: serial masked HIP build/link and host checks pass.
`q2-admission-close-r1`: all 17 CTest suites pass under GCC, Clang and ASan/UBSan;
source identity uses base commit `82df5dd` plus `source.patch`. Earlier RED logs
remain in `q2-admission-dev-r1`. Closure is deliberately limited to the existing
change: no additional memory subsystem or qualification campaign was started.

At that preflight closure, Q2 model loading and PP/TG were **NOT RUN**;
executor/model integration and necessary memory admission remained unfinished. The previous 24+64 GPU results
belong to their recorded binaries, not this newly compiled candidate. No remote
work, GPU run, model access, DS4 change or publication occurred in this closure.
Details: [Q2-HIP.md](Q2-HIP.md#latest-source-closure--executor-profile-preflight).

## Q2 extended operators — two fixes, 24 + 64 controls pass

The renewed GPU window exposed two genuine arithmetic losses: IQ2 vector
integer division discarded fractional eighths; Q2 MMA rounded scale/minimum
products back to half. Both RED failures and raw outputs are retained. The
private, hash-guarded fixes preserve the original tolerance, bounds, workspace
allocation and production refusal.

`q2-operator-extended-green-r3` passes **24/24** (15 IQ2, 9 Q2), including all IQ2
grid entries, varied weight half mantissas, 640/2560 output widths, last expert
511, requested tile widths 16–80, capacity extremes and workspace reuse.
The offline audit checks **1,725,239 raw outputs**, zero mismatches, maximum
absolute error **3.0517578125e-5**. `q2-operator-legacy-green-r1` additionally
passes the **64 original grid-zero controls** on the corrected candidate.
These are operator fixtures, not original-UD model regression or model inference.

A stale source-receipt SHA field in three cloned manifests is explicitly retained
and documented, with additive verified build/source bindings; the audit is not
an unqualified manifest-consistency PASS. See [Q2-EXTENDED.md](Q2-EXTENDED.md).
At 08:14:28 UTC the four GPU attempts' process identities were retired, KFD empty
and all four unchanged leases free. No model payload, benchmark, deployment,
remote build, tuning or DS4 change occurred. Executor integration, arbitrary
activations, memory admission and independent full-model numerics still block
Q2 model loading; antirez and updated-server PP/TG remain NOT RUN.

## Earlier Q2 initial GPU operators — 64/64 pass, model admission still closed

After the fresh `hai la finestra libera` handover, `.157` passed the fixed
`q2-operator-gpu-r1` synthetic suite at **2026-10-01 07:03:42–07:03:46 UTC**
(supervisor scope, not timing/throughput). All four existing leases were held
nonblockingly. The unchanged r5 probe from `dc5ef28` completed 36 IQ2 and 28 Q2
cases with maximum reported absolute errors 4.76837158e-7 and 0 respectively,
within the predeclared tolerance. Padding/output guards pass; no retries.

Raw case records, empty stderr, nine telemetry samples and start/end registration
are retained and pass offline audit. Child/supervisor exit 0, binary/DSOs/power
settings unchanged; owned PIDs absent/KFD empty at 07:04:44, known leases free at
07:07:03 UTC. Desktop clients/denied FD observations remain visibility limits,
not proof of universal exclusivity. No model access, remote build, deployment,
install, tuning or DS4 changes. Full GPU output arrays were not emitted.

**Scope is limited:** grid-zero IQ2, synthetic power-of-two scales/activations,
small ragged output shapes and tiled width 16. Full codebook/shape qualification,
Executor/RowScratch integration, matched UD regression, role-aware memory
admission and independent full-model parity remain. Model upload/runtime gates
stay closed; antirez and new-server PP/TG remain not run. See [Q2-HIP.md](Q2-HIP.md).

## Earlier Q2 HIP implementation — compiled, before the GPU run

The private candidate now routes IQ2_XXS gate/up (vector, paired/grouped and
prefill tiled) and Q2_K down (vector/tiled). Logical 640-float rows are read with
stride 640 directly into zero-padded quantized storage, while weight stride
remains physical 768. No additional FP32 padded copy/kernel is introduced.
C17 planning reserves one executor-owned workspace for quantization, ID maps,
rank/count and grouped-vector scratch; the new projections do not grow a pool
or global ID-map allocation during forward. Shape/format choices stay on the
host, with specialized dot-product kernels and necessary GPU tail guards.

`q2-route-linked-r5` passes HIP compile/link, the shared upstream formatting
script and masked host refusal/scalar-golden checks. The MMQ TU retains the
upstream C++17/gfx1151/NO_VMM flags. The host recipe received formatting-only
changes; eight host cases still pass all compiler/sanitizer variants.
Seventeen default CPU suites pass in `q2-route-cpu-r2`. Delivery audit r2 checks
all final hashes, production refusal and saved-header GCC/Clang binding again.
Its earlier diff-rendering error on an unchanged binary fixture is retained.
All original sources/builds remain intact.

At this implementation receipt, GPU work was still **not run**. The later
64-case run above advances only the initial operator gate; its scalar expression
covers Q2 affine blocks and IQ2 grid-zero sign/scale cases, not the full codebook.
Runtime admission remains disabled pending broader format/shape checks,
full-model memory admission/reference qualification and PP/TG. See
[Q2-HIP.md](Q2-HIP.md). No reactive speedup or cache capability is claimed.

## Q2 compatibility started — private host path passes, GPU path remains closed

The requested Q2-first implementation now has a private, hash-guarded
transitional provider variant: IQ2_XXS/Q2_K storage and binding, F16 HC inject,
physical 768/logical 640 down-input separation, and MXFP4 descriptor recognition
for the unused stored predictor. No `.deps`, model or qualified build was changed.
This extends delegated Gufo; it is not an autonomous LIE C17 model executor.

A full actual-header-derived binder test uncovered another concrete blocker:
missing `rope.dimension_sections`. The failure is preserved. A narrowly identified
text-AR Q2 rule uses canonical [11,11,10,0] sections from the independently fetched
official pinned Qwen config, without replacing malformed explicit metadata or
editing weights. Source/configuration licenses and identities remain separate.

The same actual **11025350 header bytes / 1256 descriptors** now bind all **48 AR
layers** through `ModelWeights::Bind` with GCC and Clang. Declared payload regions
are PROT_NONE in an anonymous virtual view: no weight values or model forward.
Eight synthetic host contract cases also pass GCC/Clang/ASan/UBSan; the source
materializer has seven contract tests. The original source remains pristine.

**This is not yet GPU Q2 compatibility, full-model loading, numerical
qualification or a benchmark.** Runtime linkage is expressly forbidden for this
host variant and device upload has a pre-allocation Q2 refusal. The subsequent
HIP candidate above implements the routing/padding; GPU qualification,
role-aware memory admission and numerical/model/performance gates remain. See
[Q2-COMPATIBILITY.md](Q2-COMPATIBILITY.md). Cache work stays behind this path.

## Antirez prefill/decode benchmark — format admission work

The operator explicitly requires **full prefill and decode benchmarks for the
antirez model**, not substituted UD-Q4_K_XL numbers. Both protected Q2/Q4 files
were inspected read-only at 2026-10-01 03:35/03:42 UTC, bounded to 24 MiB of
metadata/descriptors per file. All inherited stat identities match; no tensor
payload, model load, GPU execution, weight hash/conversion or DS4 modification.

Concrete layout: Q2 has 96 IQ2_XXS AR gate/up tensors and 48 Q2_K down tensors
with physical input 768 versus logical 640. Q4 has Q4_K gate/up and MXFP4 down,
not uniform Q4_0. Both carry one predictor layer and a 102400491520-byte BF16
PLE table; file size is not a measured all-resident GPU budget. MXFP4 geometry was
identified from independently fetched official upstream source, not a sibling
project import. Initial unknown-type observations are preserved.

The pristine pinned Gufo reader rejects MXFP4 in a CPU in-memory fixture probe;
it occurs in both actual files. Binder restrictions (including F16 HC inject),
padded geometry and routed PP/TG dispatch need additional implementation and
qualification. **Antirez LIE PP/TG remains NOT RUN / blocked**, not zero and not
inherited from a DS4 run. No GPU attempt was made against a known parser blocker.
The [per-format benchmark gate](ANTIREZ-BENCHMARKS.md) specifies full fresh PP
512/2048/8192 targets and TG128, C1 direct-ABI and separate HTTP/server lanes,
matched references, numerical/admission gates and all-sample retention.

The formerly untested `tools/gguf-layout.py` draft now has fifteen synthetic
storage/parser tests and a registered CTest suite. RED reproduced invalid bool/
alignment acceptance and FIFO blocking; the corrected reader is bounded,
regular-file-only, identity checked and explicit about incomplete unknown-type
geometry. `antirez-layout-green-r1/r2`: fourteen suites pass GCC/Clang/ASan/UBSan
and Gufo header checks. These are not inference. Native provider/server numerics
and the C17 executor benchmark were not changed by this discovery increment.
RAM prefix reuse and optional/default-off SSD persistence remain unimplemented.

## Latest GPU result — original-weight lifecycle passed

`t0-model-lifecycle-r1`, **23:01:13–23:01:44 UTC**, used source `efcb7fb` and the
HIP-linked `t0-lifecycle-linked-r1` server. All four actual leases, DSO/model/
binary preflight, start/end registration and owned shutdown passed. It is
`MODEL_HTTP_LIFECYCLE_PASS_NOT_NUMERICAL_QUALIFICATION`.

Six JSON/SSE cases preserve READY/4/caffè 🙂, usage and EOS, with valid per-request
PP/TG timings and one timing finish per SSE. Additional cases observed first
cancellation in prefill/decode dispatch, clean retirement, an unread TCP client
stalled at 65 generated tokens for at least 0.511 s, an unaffected arithmetic peer
and matching post-cancellation recovery. Final: **9 completed, 3 cancelled,
0 failed, 79 generated**, no queued/active/blocked jobs; 12 prefill and 89 decode
calls all returned. Server/helper exit 0; binary and five model stat identities
unchanged; no full weight hash. No foreign client observed, KFD empty after exit.
At 23:05:36 UTC, owned processes were absent and all known leases had no holders.

All 228 lifecycle events, raw responses and 29 telemetry samples are retained;
offline audit exit 0. This is a scoped real-model server result, **not** kernel
preemption, native batching, independent numerical equivalence, capacity testing
or a fresh performance baseline. Neither RAM prefix reuse nor SSD is implemented.
Details/identities: [T0-LIFECYCLE.md](T0-LIFECYCLE.md). No deployment or retry left.

## Source increment — executor guards and lifecycle protocol

A fresh read-only target check at **22:09 UTC** observed an active DS4 Q4 benchmark
campaign, KFD activity and all four leases occupied, including the enclosing
pipeline lease. No formal ACK was present. Receipt: `t0-lifecycle-activity-r1`.
No LIE GPU attempt, staging, lock acquisition, heavyweight I/O or foreign process
intervention followed; no background wait/retry. This is a dated observation,
not permission to enter gaps in that campaign.

The C worker now validates returned positions, token/count/stop ranges and text
sizes before publication. Unexpected provider errors or malformed successful
returns fail the runtime and its peers without retry, rather than allowing
uncertain state to remain ready. Controlled CPU fixtures expose the old invalid-
position bug (RED runtime exit -6, `t0-worker-frontier-red-r1`), then test thirteen
fault modes and prefill/decode cancellation with consumer release before return.
Dispatch counters/phase and output-credit stalls are now visible via management;
these are owner intervals, not proof of GPU-kernel preemption.

`tools/serving_checks.py` is intermediate Python qualification tooling, not the
planned C17 benchmark. The explicit `http-lifecycle-v1` suite in the existing
lease-gated supervisor validates JSON/SSE timings, disconnects during observed
prefill/decode dispatch, sustained TCP backpressure, matching fresh/interleaved
peer responses and clean recovery/accounting. Missed windows are INCONCLUSIVE;
all observations and failures are retained. Hash/settings gates precede model
launch. CPU synthetic coverage passes; the subsequent real-model result is
recorded separately above. Protocol and exact boundaries: [T0-LIFECYCLE.md](T0-LIFECYCLE.md).

The default-off optional SSD requirement is retained in commit `7f6a32`, with
RAM reuse independent of persistence. Neither prefix reuse nor SSD is implemented
by this server-hardening increment. Antirez Q2/Q4 and the independent pristine
numerical comparator remain open. The GGUF inspector was an untested draft at
this lifecycle source commit; its later validation is recorded above.

Initial local receipts: `t0-worker-frontier-green-r1` (twelve suites) and
`t0-lifecycle-helper-r1` (initial thirteen suites), GCC/Clang/ASan/UBSan/header only.
Final CPU closures `t0-lifecycle-closure-r1/r2` pass all thirteen suites;
`t0-lifecycle-linked-r1` links HIP and passes masked/no-model/synthetic checks.
Server SHA256: `f71dbe74f95415bbfe1880a2de1804b73adc3ea24eaab371a6308eaaf8b5db0a`.
The second CPU closure additionally covers exact-verified-byte helper loading.
All of these remain separate from GPU qualification.

At **22:42 UTC**, the operator supplied a new GPU window (`hai a disposizione
gpu`). A fresh read-only probe `t0-lifecycle-activity-r2` observed empty KFD,
GPU busy 0%, no inference/model handles and no holders of the four known leases.
No formal ACK was present. This permits preparing a one-shot attempt, not bypassing
nonblocking lease acquisition/admission or claiming global exclusivity.

## Previous source increment — request timing, no new GPU run

User direction: definitive `synapse-lie-bench` in C17; Python may serve intermediate
development/graphs while server functionality takes priority. Pinned Gufo method
review: `fd1710b5fd090880722e0681a868df2006595c73`, separate from the unchanged
provider pin. [BENCHMARKING.md](BENCHMARKING.md) records exact experiment semantics
and current gaps. No upstream benchmark script was run; the complete named tool
is not implemented. Antirez Q2/Q4 discovery remains unqualified and separate;
the previously written `tools/gguf-layout.py` is still an untested draft.

C worker snapshots and JSON/SSE now expose versioned per-request PP/TG executor-
call timing. Physical input deltas are counted once; EOS detection consumes time
but not an output token. Queue, other-session and credit stalls are not phase
compute time. Invalid clocks latch null duration/rates without retrying inference.
Timing/accounting precedes terminal publication; failure/cancellation cannot
produce a successful timing record. No numerical/adapter/executor ABI changes,
new GPU barriers, prefix reuse, MTP, native batching or aggregate latency metrics.

The HTTP regression failed against the prior qualified CPU fixture binary with
`KeyError: 'lie_timings'` (`t0-request-timings-red-r1`, exit 1). Initial eleven-suite
GCC/Clang/ASan/UBSan/header verification passed (`t0-request-timings-green-r1`).
Final eleven-suite GCC/Clang/ASan/UBSan/header closure passed, additionally checking
partial prefill failure and zero-output rates (`t0-request-timings-closure-r1`).
The new private `t0-request-timings-linked-r1` also passed HIP adapter linking,
build-info, no-model and all synthetic tests, with GPU visibility masked.
Server SHA256: `cf6da02e33b6f8c840bbd5693daf9ec74d8cbb2b287e9cead4f9857f194a16f5`.
Test-only link-time clock wrapping
covers completed counts, queue/credit exclusion, in-flight cancellation, EOS,
clock failure/regression/overflow and zero-resolution division. No model access
or GPU execution; previous measured binaries/baselines remain unchanged. This
source-only increment had no new GPU run at its commit. The later lifecycle
run above exercises these timings on the GPU; a new performance baseline remains
unmeasured.

## Latest target result — C1 baseline, 2026-09-30 20:52 UTC

The user's explicit prefill/decode request produced a new C17 direct-executor
harness and leased supervisor, without changing the adapter or numerical sources.
`t0-c1-perf-r2` completed one warmup and three measured fresh-session runs for each
actual prompt size 502/2042/8191, all TG128, common context9216/chunk2048. Median
PP: **988.68 / 1642.65 / 1607.13 tok/s**. Median TG: **26.851 / 26.049 / 25.965 tok/s**.
Full finite PP/TG frontier logits and outputs matched warmup exactly. All nine
measured samples are retained; no profile/tuning/HTTP or outlier removal.

Child/helper exit 0, original stats and artifact hashes unchanged, no foreign GPU
client observed, KFD empty after retirement. Existing governor `powersave`, EPP
`balance_performance`, GPU DPM `auto` were retained. This is a C1 embedded-provider
baseline, not independent numerical qualification or a reactive speedup. Exact
scope, ranges and all conditions: [C1-BASELINE.md](C1-BASELINE.md).

`t0-c1-perf-r1` had failed before model launch on an absent optional sysfs power
attribute, not a GPU/model error. Its failure and the focused CPU RED/GREEN are
preserved; unavailable telemetry is now explicit null/error. No workload or
admission control was weakened. Code commits `cbb06fc` (harness) and `7f85ef8`
(supervisor fix); ten CPU suites pass, including eleven benchmark contract cases,
with GCC/Clang/ASan/UBSan (`t0-perf-cpu-r3`). HIP/no-model receipt:
`t0-perf-linked-r1`; final documentation/source CPU closure: `t0-perf-closure-r1`.

## Previous target result — serving smoke, 2026-09-30 20:07 UTC

A fresh operator handover (machines free, resume LIE) and read-only observation
preceded successful acquisition of all four existing leases. `t0-model-smoke-r3`
passed target binary/DSO preflight but hit a Python runner name collision directly
after server launch; no inference was observed, helper exit 1/child exit -15.
That failure is retained. `http_client` now avoids the collision, with four
CPU-only HTTP regression cases added as the ninth CTest suite. Focused RED/GREEN
and GCC/Clang/ASan/UBSan/header checks passed (`t0-smoke-runner-fix-r1`).

`t0-model-smoke-r4` then passed **all six original-weight requests**: READY, 4 and
`caffè 🙂`, each nonstream and SSE with identical content/usage/stop, one DONE,
clean retirement and server/helper exit 0. Totals: six completed requests, ten
emitted tokens, zero failed/cancelled. No foreign GPU clients were observed;
KFD was empty after shutdown, and binary/model identities were unchanged.
Executed build remains `t0-linked-r4`; no C/C++ runtime source changed.
See [T0-SMOKE.md](T0-SMOKE.md) and its exact receipts. No pristine numerical,
broad quality, concurrency, cancellation-in-flight or performance qualification follows.

## Previous target admissions — 2026-09-30 18:53 UTC

Following the operator's explicit go-ahead after the idle-node inspection,
`tools/smoke-model.py` and the unchanged `t0-linked-r4` binary were staged under
private LIE run directories on `.157`. Two attempts at 18:49 and 18:51 refused
admission on a busy DS4 download lock, exit 1, **before any LIE model open**.
No target model/DSO smoke or inference was performed. At 18:53 a DS4 `native-perf`
warm-up was using the GPU at 98%, with download/qualification/shared locks held.
Do not enter between its benchmark phases. No background retry is scheduled.

See [T0-SMOKE.md](T0-SMOKE.md) for the exact operator-window scope, predeclared
requests, observations and preserved `t0-model-smoke-r1/r2` receipts. Staging a
private test binary is not a service installation or a working-model result.

## Policy and actual status

The user permits embedded Gufo for T0, followed by requirement-driven T1/T2
refactoring toward an autonomous C backend. The older reference-only prohibition
is superseded, not the autonomy goal. See BACKEND.md and INFERENCE-REACTIVE.md.

**The HIP-linked executable has now performed bounded original-weight GPU
inference through C HTTP/SSE, worker, flow and provider binding.** The first real
serving smoke passed, while the complete T0 acceptance gate (including pristine
numerical comparison and real cancellation/backpressure) remains open. Separate
synthetic tests are still distinct from this actual-model evidence.

## Implemented in this increment

- `src/worker.c`: one pthread device owner, eight bounded admissions, one active
  sequence by default or two explicitly configured interleaved single-row
  sequences. Round-based chunk/step scheduling; never native batching by claim.
- Independent worker and consumer references keep jobs alive after disconnect.
  Short metadata gates protect publication and cancellation-latch versus
  sequence detachment. No GPU wait is held under these gates or on the HTTP loop.
- Eight token slots per job, 256 bytes each. Decode reserves/begins before work;
  SSE releases/replenishes credits only after uv_write completion. Nonstream
  reserves a bounded aggregate sink. Active admission is not a measured RAM fit.
- Text request validation and copied ownership; pinned Qwen renderer, thinking
  disabled, context admission before session creation/forward, greedy AR only.
  Streaming UTF-8 replacement decoding is independent of token boundaries.
- Real nonstream JSON and SSE formatting, usage/finish/error terminals, queue
  refusal, disconnect, request deadline and shutdown lifetime handling.
- ABI 2 adds chat preparation and provider metadata/selection. Gufo types remain
  inside the adapter. The neutral worker opens the selected composition binding;
  `lie_gufo_open` remains explicitly Gufo, not renamed into an ownership claim.
- For loaded-runtime backend failure, adapter drains device work before returning
  failure/allowing retirement. Undrainable device failure exits 70 without retry
  or core dump. This exceptional hardware path is compile/link checked, not GPU
  fault-tested. Successful calls have no added device-wide barrier.
- Diagnostics disclose engine, source pin, build label, delegated/synthetic/none
  ownership and unsupported capabilities. `--build-info` opens no model.
  Hardware qualification is false. Worker counters are not remote-delivery ACKs.
- Opt-in `LIE_GUFO_RUNTIME`; real libraries from independently fetched upstream.
  A LIE-owned Qwen-only CMake scope uses the upstream model target and unchanged
  source. It is not the full upstream release build. No numerical port exists.

No tools, native batching, MTP, vision, prefix reuse, RAM/SSD restore or CUDA is
exposed. Unknown memory/latency/throughput/cache metrics remain null. Default
no-model startup still has readiness 503, empty models and chat 503. The synthetic
provider is only in test executables and reports `NOT-INFERENCE`.

## Preserved build/verification evidence

All paths below are local `evidence/` directories; labels are occupied. Receipts
record actual process exit codes, logs and source/binary identities.

| Label | Observed result / scope |
|---|---|
| `gufo-host-r1` | Full upstream configure failed, exit 1: missing rocWMMA header. No install or fake header. |
| `gufo-qwen-host-r1` | Qwen subset archives built, no execution. |
| `t0-runtime-r1` | Eight CPU/synthetic suites passed with GCC, Clang, ASan/UBSan; Gufo header object passed. Before final cancellation/error refinements. |
| `t0-linked-r1` | Link failed, exit 1: omitted upstream sample/argmax translation unit and curl link dependency. Failure preserved. |
| `gufo-qwen-host-r2` | New private subset build includes real upstream sampling unit and curl dependency; original source unchanged. |
| `t0-linked-r2` | Real HIP adapter linked; eight CPU/synthetic suites and no-model smoke passed. No weight/model/GPU execution. Before final refinements. |

`t0-runtime-r2` passed all eight suites in GCC/Clang/ASan/UBSan at
18:11:53–18:12:10 UTC, including the final binding/error/lifetime refinements.
`t0-linked-r3` passed real linking, `--build-info`, no-model and synthetic tests at
18:12:19–18:12:26 UTC, with no model access/GPU execution. Its binary SHA256 is
`b7b42150d070bf91915d2859ce66b71fed2d386f4a7f12682d5e1736309fd1d6`.

The runtime closure labels are **`t0-runtime-r3`** and **`t0-linked-r4`**.
The resumed runner/documentation closure is **`t0-smoke-closure-r1`** (CPU only).
Their `result.json` and delivery receipts, not a label or build target, establish
success and exact source identity. Label-owned build directories preserve earlier artifacts. Local link verification
masks GPU visibility, isolates HOME/cache/temp, records ELF dependencies and
never supplies `--model` to the real server.

Seventeen current default CPU suites: `chat-parser-wire`, `worker-synthetic`, `worker-timing-contract`,
`worker-executor-contract`, `reactive-flow`, `metrics`, `monitor-parser`,
`executor-c-layout`, `http-monitor`, `http-synthetic`, `model-smoke-helper`,
`serving-lifecycle-helper`, `executor-bench-contract`, `gguf-layout-contract`,
`q2-source-contract`, `q2-route-plan`, `q2-hip-source-contract`.
The eight Q2 host C++ cases are a separate optional suite,
not part of the linked production provider. All contract/helper checks
use CPU clock/HTTP/executor fixtures only, never GPU/model execution.
The synthetic suites exercise in-flight cancellation with a barrier, owner-thread
checks, context refusal, queue saturation, a stalled peer, real TCP backpressure,
UTF-8 split/invalid bytes, JSON/SSE equivalence, deadline, poison, error terminal,
FD cleanup and shutdown. They are not GPU/numerical/quality evidence. ASan/UBSan
covers first-party CPU paths and the fixture, not the GPU kernels.
No TSan, independent review or promtool pass is claimed.

Earlier `cpu-closure-r1/r2`, `reactive-closure-r1`, `backend-scope-r1`,
`backend-evolution-r1`, guard refusals and their delivery receipts remain historical
and unchanged. The old policy/guard result is not reinterpreted retrospectively.

## Coordination: resumed window

The 20:01 UTC observation (`t0-node-activity-r2`) followed the operator's fresh
handover. No DS4 ACK was present; none was written for its owner. Both r3 and r4
held pipeline/download/qualification/shared leases, with actual start/end records.
The successful serving r4 exited at 20:07:42 UTC and released its leases.
A later explicit measurement request admitted `t0-c1-perf-r2`, with its own
start/end records and clean exit at 20:52:07 UTC. No foreign process, DS4
source/build/cache/service/profile, model or qualified artifact was modified.
No deployment or background retry is left running.

This operator window is not permanent shared-runner adoption. Further GPU work
requires a current handover/lease, fresh preflight and register entries; idle
hardware or SSH alone is not authorization. See COORDINATION.md.

## Next work under a fresh admitted run

1. Fresh identity/memory/storage preflight; stat the original five read-only files
   against inventory, without assuming old values are live or rehashing weights.
2. Build a private independently pinned pristine comparator; retain compiler,
   flags, source, binary and target DSO identities. Prefer local serial compilation;
   remote GPU compilation needs separate coordination. Full upstream configure's
   missing rocWMMA dependency remains a blocker, not permission to install it.
   Local workspace visibility on `.157` must not be assumed.
3. Original-weight C1 short-context AR: validate physical prompt IDs, completed
   frontiers and output against the independent reference. Bounded HTTP/SSE,
   UTF-8, cancellation, pressure/isolation and retirement now pass in the lifecycle
   run above; this does not replace the numerical comparator or GPU failure gates.
   Define any extended protocol and oracle before execution. No rollout.
4. Only with a correct baseline, collect separate pure-inference traces and test
   a falsifiable internal-reactive change. Completed PP/TG, concurrency and serving
   improvements remain separate; no benefit has been measured yet.
5. T1/T2 refactoring, native C2/4/8, tool continuity, complete RAM/SSD state and
   MTP remain separate gates; CUDA follows qualified AMD work. SSD save/restore is
   a required **optional, default-off** feature with explicit enable, private
   directory and quota controls; RAM prefix reuse must work independently. The
   clarified [state contract](STATE.md) is design only, not a working CLI flag.

Do not reintroduce the historical assistant-imposed 32 GiB reserve as a user
requirement, call the DS4 300K stop an OOM, or import DS4's benchmarks/quality into
LIE. The monitor/UI is still development en_US; v0.1 is not release-ready.

## Full-prompt and served benchmark increment — 2026-10-01

Added C17 `fresh` suite at capacity 262144, all-new PP sizes through 258794 and
actual TG128; report comparison keys/graphs now distinguish full prompt sizes.
Added `synapse-lie-bench --suite http`, an explicitly separate Python client
harness with calibrated full-prefill, ten original prompt shapes, actual
multi-turn history, exact corpus export/replay, usage/TTFT/wall timings and plots.
No server/cache/MTP configuration or tool execution is performed by this client.
`.157` `reactive-cpu-r5`: 21/21 debug and 21/21 ASan/UBSan; six command exits 0.
Raw source hashes/receipts: `evidence/bench-comparable-cpu-r1/`. The subsequent Pi
profile port-only edit selects 8000 at the user's request. The full-prefill and
HTTP benchmark GPU qualification follows these CPU checks, not implied by them.
Detailed reactive attribution is in `docs/INFERENCE-REACTIVE.md`.

## Reactive and long-prefill audit

`docs/INFERENCE-REACTIVE.md` maps reactor, flow credits, worker, shared inference
dispatcher and synchronous adapter boundaries to code and actual evidence.
The C8 4.11x result is attributed to ready-row dispatch plus native batching;
C1 stays within 0.35%, PP remains sequential and no matched HTTP tail-latency
improvement is claimed. `docs/PREFILL-ANALYSIS.md` records actual pinned-source
candidates, including causal block scoring and repeated host prefix scans,
without claiming a profile or implementing speculative optimizations. The
user-requested external comparison research is retained privately in
`evidence/prefill-research-r1/`; public product documentation stays independent.

## Selected MLX cold-load source mapping — 2026-10-10

Closed the source-conversion gate for `qwen4_exp/cuda/weights.py`'s selected
world-one MLX path. `_Reader.layer_names`, per-layer `queue/drop/release` and
`ReadAhead.queue` run grouping map to `lie_qwen_weight_ahead_layer`,
`lie_weight_runs_build`, `lie_weight_ahead_drop/collect` and `release_pages`;
both preserve insertion/path order, the 1 MiB gap, 128 MiB run cap, two-layer
queue window and every-eighth-layer cache release. Decoder/PLE → mixer → head →
RoPE order, GPU norm means, HC tiled-down/tiled-up/norm/fragment-down/fragment-up
preparation and affine4 words/scales/bias offsets map to the native loader,
`lie_cuda_qwen_hc_prepare` and affine4 packers. No selected MLX source mismatch
remained, so no code edit was needed for this file. Installed-byte and peak
memory acceptance stays open. No build or test was run.

## Five-stream synthetic warm prompt length — 2026-10-10

`MultiDecoder.warm` uses `prefill_rows + WARM_TAIL + 1` with
`WARM_TAIL=18`, clipped by `capacity-depth-2`. `cuda_qwen_warm.c` had been
changed to add only 18; it now retains the final row and uses the pinned +19
length. The one-stream `decode.warm` uses the same +19 formula clipped by
capacity and keeps the State at `entry_end(prompt)=max(1,rows-1)`; the serial C
owner now passes that cut and releases it before reset. Both warm-count source
steps are corrected. Source inspection closes the startup gate: the selected
SSD route skips PLE page prefetch/locking and collective graph capture, then
retires the synthetic request before request admission. The serial facade
orders page readiness, optional graph warm, synthetic warm/reset and request
creation before `READY`. The 48/48 source-file correspondence ledger is
unchanged; remaining algorithmic gates stay open. No build or test was run.

## Selected multi-stream admission source mapping — 2026-10-10

The selected `MultiDecoder.admit/_make_room` decisions map to the C17 cache
policy and collective prefix owner: clipped output count, LIFO free slot,
prompt-plus-depth growth, alone-mode admission, longest prefix/fork selection,
oldest-kept eviction, oldest-first round growth, waiting and newest-stream
termination. The native caller now calls `lie_stream_fail` when the policy
reports the ended slot, then retires its State; previously only benchmark-side
outcome flags changed. This closes the Admission source gate, while prompt,
grammar and shared-GPU failure correspondence remains open. File ledger stays
48/48; no build or test was run.

## MultiDecoder round timing boundary — 2026-10-10

In the patched `MultiDecoder.round`, the adaptive timing sample begins after
grammar filtering and before decode-window construction and `_pieces/_pass_rows`.
The C collective benchmark previously started it after prompt selection and
forecast, excluding native scheduling work from the next pass-size estimate.
The no-grammar timer now starts before request-window preparation, and the
grammar-enabled extension starts after grammar filtering; both include prompt
selection and forecast. Static comparison also confirms `_fill` continuation
and foreground-arrival handling against the selected all-foreground client
profile. This closes the Prompt scheduling source gate. Background scheduling
and runtime multi-request acceptance remain separate. No build or test was run;
the source-file ledger remains 48/48, and the top-level gate is now 6 checked,
10 open.

## Selected no-draft prompt staging — 2026-10-10

Static comparison of `forward.py::stage` and the collective prompt path closes
the selected prompt-preparation gate: prompt read-ahead order, IDs upload,
per-segment SSD PLE gather, HOST plane fill, DEVICE copy order and ending-row
selection correspond. The upstream `_point/_cuts` branch returns no cuts when
drafting is disabled; C correctly omits the MTP absorb and kept-point snapshot
path. MTP cut/snapshot work and the broader GDN/State gates remain open. No
build or test was run; the source-file ledger remains 48/48, and the top-level
gate is now 7 checked, 9 open.

## Selected no-draft GDN replay and State publication — 2026-10-10

Static comparison closes the selected GDN source gate. `gdn_multi.py`'s
`Scratch`, `Tables`, `block` and `keep` correspond to the native two-bank
F32-Q/K/G/beta, BF16-V scratch, per-stream indexed convolution windows,
chain plan, selected recurrent-State pointers and front → pending replay/tree
→ back sequence. Accepted prefixes retain the first `len(path)` rows; native
acceptance queues the same convolution shift before publishing the pending
rows and scratch parity for the successor. The recurrent-State bank selector
remains independent of scratch parity, as in the pinned `State.cur` path.
Drafting is disabled for this baseline, so `MultiDecoder._point/_cuts` produce
no prompt cuts or kept-point snapshots. MTP/draft snapshots and queued-fault
qualification remain outside this source gate. The 48/48 source-file ledger is
unchanged; the top-level source gate is now 8 checked, 8 open. No build or test
was run.

## Selected text attention and QSA source operations — 2026-10-10

The `attention.py` attention/QSA operations now close their source-conversion
gate against the existing native CUDA owners: KV8 Q/K/V preparation,
four-token pooling and indexer scoring, stable top-512 block selection with
lower-ID ties and the unfinished tail, 64-key online-softmax tiles within
512-key chunks, and ordered partial merge with the KV8 H32 output restoration.
`attn_multi.py` supplies the selected stream-local absolute positions and
dense/sparse/chunk bounds. This records the already implemented native path;
no kernel edit was needed in this source review. Generated layout, current
numerical/fault acceptance and performance remain later gates. The file
correspondence ledger remains 48/48; the source-conversion gate is now 9
checked, 7 open. No build or test was run.

## Selected text RoPE source operations — 2026-10-10

Static comparison closes the selected MODE0 RoPE source gate. `glue.py`'s
attention preparation and `attention.py`'s QSA pool use absolute token
positions, half-rotation partner channels, an independent partner normalization
and BF16 rounding boundary, then position/frequency trig and signed partner
combination. The native attention-prep and QSA-pool paths preserve these
operations before KV8 H32/quantization or pooled-key publication. Image rotary
modes remain outside this text profile; compiled trig lowering, FTZ and
numerical acceptance remain later gates. The file correspondence ledger stays
48/48; the source-conversion gate is now 10 checked, 6 open. No build or test
was run.

## Selected HC prefill source operations — 2026-10-10

Static comparison closes the selected HC prefill source gate. `forward.py`
considers write/norm fusion only for prompt rows above 16 and eligible tiled
up/mix only for 4-stream D2560/LOW320 batches of at least 512 rows; each path
uses its separate per-device byte check and falls back to the released kernels
on failure. The native collective retains these gates. The writeback, norm,
group32 projection, BF16 gate/product, stream accumulation and grouped-sum
boundaries map to the existing CUDA bodies. Compiler arithmetic and output
qualification remain later acceptance; no build or test was run. The file
correspondence ledger remains 48/48; the source-conversion gate is now 11
checked, 5 open.

## Selected HC decode source operations — 2026-10-10

Static comparison closes the selected HC decode source gate for
D2560/S4/LOW320: SK32/GPI2 down and GPI2 up order, normalized BF16 input,
tiled group32 operand coordinates, affine scale/bias accumulation, activation
and stream mix map to the native implementation. The native paired async ring
uses four group entries and the recorded down/up wait allowances; compiler
register payload and exact scheduled prefetch remain separate acceptance.
Generated values and performance remain later gates. The file correspondence
ledger remains 48/48; the source-conversion gate is now 12 checked, 4 open. No
build or test was run.

## Selected TensorFold MoE routing source mapping — 2026-10-10

`tensorfold/cuda/moe.py` is now checked against the native router, selector,
grouped experts and HC pending-writeback path. The selected route preserves
FP32 router logits, lower-ID top-k ties, BF16 normalized routed weights,
shared-gate BF16 sigmoid, expert/pair order, gate/up-before-down execution,
and slot-order deferred combination. Existing QMM/expert source review covers
the selected group32 weight layout, decode/prefill arithmetic and precision
boundaries. No numerical source change was needed because those operations are
already present in C/CUDA. This closes one source-conversion gate; it does not
claim a new file rewrite or runtime qualification. File correspondence stays
48/48; the operation gate is now **13 checked, 3 open**. No build or test was
run.

## Accepted-prefix PLE tail commit correction — 2026-10-10

The selected `forward.commit` shifts PLE tail state by the accepted `keep`
count. Native `commit_role` used the full candidate segment row count for that
shift, which could retain unaccepted decode suffix rows after early stop. It
now bounds both the staged `NROW` span and the shift by the segment's validated
accepted prefix; full prompt commits still use every row. This is a concrete
source-parity correction in `src/cuda_qwen_collective_forward.c`. No build or
test was run under the conversion freeze. The broader KV/PLE State gate remains
open; file correspondence stays 48/48 and operation-gate count stays 13/16.

## `kvcache.py` fixed-state initialization parity — 2026-10-10

The selected serving portion of `qwen4_exp/cuda/kvcache.py` creates zeroed
K/V arrays and F16 scales; BF16 keeps one dummy scale for each plane. Fixed C
State previously left its cache arena uninitialized and omitted those dummy
scales. Its layout now reserves both two-byte scales, and creation zeros K, V,
scales, index keys and pooled rows; BF16 scale spans remain hidden from
numerical views. The dynamic owner already zeroes initial/new planes and
retains only the requested prefix during resize. `clone` and reference
quantization in this module are test helpers, not serving operations. This
completes the serving operations of this source file, not the larger State
commit/rollback/restore group. No build or test was run. File correspondence
remains 48/48; the operation gate remains 13 checked, 3 open.

## `state.py` selected no-draft lifecycle closeout — 2026-10-10

Compared the selected `qwen4_exp/cuda/state.py` constructor, position,
`cache_bytes/layer_bytes`, default 8192-row `ensure`, `resize` and `reset` with
the C17 State, cache-policy and ordered cache-storage owners. Fixed-state cache
zero initialization now matches the original constructor; growth uses the same
rounded extent and preserves committed KV/index rows plus `ceil(pos/ratio)`
pooled blocks; reset retains cache buffers while clearing recurrent,
convolution and PLE state and restoring EOS history. Source caller checks in
`multi.py` show `snapshot/restore/copy_prefix` require draft/prefix reuse, so
they remain outside the selected no-draft slice with MTP. No further source
edit was needed for this file. Cross-file accepted-prefix commit/rollback and
PLE-history ordering remain open. No build or test was run; the 48/48 file
correspondence count and 13 checked/3 open operation-gate count are unchanged.

## `forward.py` accepted-prefix commit closeout — 2026-10-10

Compared the selected no-MTP/no-vision `forward.py` stage, compute dispatch
and commit path with the C collective owners. Staging/read-ahead, layer and
final-projection order are covered by the existing per-operation source
entries. `forward.commit` rejects any `keep` outside `1..R` and requires
`keep == R` for prompt chunks. Native `commit_role` already used the accepted
prefix for PLE tail rows; it now also rejects partial prompt commits before
enqueuing any position/tail mutation. `cut_snapshot` is draft-only and stays
with MTP. The source file is closed for the selected path; cross-file
rollback/fault and end-to-end ordering remain open. No build or test was run.
This source review does not change the historical 48/48 source correspondence
ledger or the operation gate (13 checked, 3 open).

## Selected `multi.py` no-draft source closeout — 2026-10-10

Closed the selected no-MTP/no-vision text path against the pinned
`MultiDecoder`: admission and room policy, prompt ordering/fill, standalone and
mixed prompt passes, ending-row sampling order, accepted decode prefix and
slot retirement map to the C17 owners. Corrected the C boundary so prompt
staging failures retire only selected prompt slots after an ordered queue
drain, preserving staged decode work; prompt-only compute/absorb failures now
follow the same request-local path. Mixed-forward failures and structural or
undrainable CUDA faults remain owner-fatal. The original-request and collective
benchmark clients consume the failed-slot result and reset those States.
This source review does not change the historical 48/48 source correspondence
ledger or the operation gate (13 checked, 3 open). No build or test was run
under the conversion freeze.

## Selected `kvquant.py` KV8 source closeout — 2026-10-10

Compared the pinned `kvquant.py` H32 stages, max-absolute scale plus epsilon,
round-to-nearest reciprocal, floor-grid int8 code path, FP16 scale storage,
and midpoint dequantization/BF16 boundary with `kv_math.cuh`,
`attn_prep.cu` and the attention KV8 reader. The selected operations and
storage order correspond; no code edit was needed. The optional packed-KV4
branch is outside this profile. This review does not change the historical
48/48 source correspondence ledger or the operation gate (13 checked, 3 open).
No build or test was run.

## Selected `attention.py` source closeout — 2026-10-10

Compared the selected KV8 text path in `attention.py` with `attention.cu`,
`qsa_score.cu` and `qsa_select.cu`: 512-key chunk bounds, 64-key tiles,
online-softmax rescaling, BF16 probability rounding, ordered chunk merge and
H32 restoration match. The QSA path preserves ratio-four pooling, per-head
ReLU score accumulation, the 512-block stable selection/tie rule, unfinished
tail order and the small/tiled selection dispatch. No selected operation
needed a code correction. Optional KV4 and image rotary modes stay outside this
profile. This review does not change the historical 48/48 source
correspondence ledger or the operation gate (13 checked, 3 open). No build or
test was run.

## Selected `attn_multi.py` source closeout — 2026-10-10

Compared the selected no-MTP/no-vision multistream path with
`cuda_attn_multi.c`, `cuda_attn_multi_contract.c` and the native attention
multi-dispatch. The per-layer six-pointer table keeps K, V, K/V scales, index
keys and pooled keys in the same stream order; each row uses its stream-local
absolute position and cache; QSA selection runs only for streams beyond the
same ratio-four/top-512 threshold; chunk count uses the maximum cohort end and
the same sparse cap; chunks and merge retain row-local lengths. The selected
source mapping already matched, so no code edit was needed. This review does
not change the historical 48/48 source correspondence ledger or the operation
gate (13 checked, 3 open). No build or test was run.

## Selected `gdn_multi.py` source closeout — 2026-10-10

Compared `Scratch`, `Tables`, `block` and `keep` with the native GDN cycle,
table packer and collective acceptance. The two parity banks and their Q/K/V/G/
beta dtypes and indexing match; the per-stream convolution windows, per-layer
Conv/State pointers and linear tree plan match; pending rows refer to the prior
parity bank; and accepted-prefix packing retains the first `kept` rows while
flipping scratch parity. Native submission preserves front → pending fold/tree
→ back order. The existing implementation matched, so no code edit was needed.
This source review does not change the historical 48/48 source correspondence
ledger or the operation gate (13 checked, 3 open). No build or test was run.

## Selected `decode.py` source closeout — 2026-10-10

Compared the selected single-rank, no-MTP/no-vision serial path with the C17
prefill, sample/decode and prompt-warm owners. Prompt pieces end at the lesser
of the configured chunk boundary and next stop, preserve the keep point, and
request logits only for the final prompt piece; serial decode forwards and
commits one pending token at `State.pos + 1` per round with the same count/EOS
termination order. Warm uses `min(prefill_rows + 18 + 1, capacity)`, keeps
`max(1, rows - 1)`, completes the synthetic prefill/sample, then resets State.
Those selected operations already matched, so no code edit was needed. Grammar,
MTP and vision branches remain outside this closeout. File-by-file closeout is
This source review does not change the historical 48/48 source correspondence
ledger or the operation gate (13 checked, 3 open). No build or test was run.

## Selected `gdn_io.py` source closeout — 2026-10-10

Compared the wrapper's optional Q/K/V/G/beta allocation, `front` argument
order, returned scratch tuple and `back` arguments with
`lie_cuda_gdn_io` and `gdn_multi_io.cu`. The indexed four-tap convolution
windows, Q/K normalization, gate/beta equations, BF16 V, gated RMSNorm/output
roundings and FP32 32-channel sums match the selected source path. Native
owners provide the same scratch roles through validated spans; no code edit was
needed. This review does not change the historical 48/48 source correspondence
ledger or the operation gate (13 checked, 3 open). No build or test was run.

## Selected `gdn.py` source closeout — 2026-10-10

Compared the selected serial chain wrapper with `cuda_gdn.c`, the GDN
contracts and the native decode/prefill kernels. The projection, convolution
state/weights, recurrent input/output, epsilon, output and FP32 group-sum roles
map to the same front → chain → back sequence; normalized FP32 Q/K/G/beta and
BF16 V scratch retain their declared geometry. The serial C entry omits a
convolution-tail launch because the caller shifts only the accepted prefix at
commit, preserving the original `forward.commit` order. No selected operation
needed a code edit. Draft replay remains outside the no-MTP profile.
This source review does not change the historical 48/48 source correspondence
ledger or the operation gate (13 checked, 3 open). No build or test was run.

## Selected `glue.py` source closeout — 2026-10-10

Reviewed the selected calls from `forward.py` against the native embedding,
HC, attention and PLE owners. Token lookup; HC writeback, norm, activation,
ordered mix and group sums; MODE0/KV8 Q/K/index preparation and attention
output gating; and affine4 PLE embedding, gate and convolution retain the
recorded rounding, reduction and residual order. `moe_partial`, MTP RMSNorm/
stream addition, image RoPE and optional BF16 PLE table dispatch are outside
this profile. The selected source maps already cover the active calls, so no
code edit was needed. This review does not change the historical 48/48 source
correspondence ledger or the operation gate (13 checked, 3 open). No build or
test was run.

## Algorithmic parity closure roadmap — 2026-10-10

Expanded the remaining KV/PLE State, failure-path and end-to-end source gates
into file/function-specific tasks in [the existing conversion gate](SOURCE-CONVERSION-GATE.md).
The historical 48/48 file-correspondence ledger and the 13-checked/3-open
operation-gate status are unchanged. Source-only work continues; no build or
test was run under the conversion freeze.

## `decode.py::round` accepted-prefix source parity — 2026-10-10

Compared TensorFold's `cuda.streams.accept` and `MultiDecoder.round` with
`draft_accept.c`, `cuda_qwen_collective_verify.c`, `cuda_qwen_requests.c` and
`cuda_qwen_collective_forward.c`. First matching child, EOS and output-room
stops, `tokens[path[1:]] + terminal`, committed input prefix, full executed-row
count, accepted position frontier, grammar advance and emission order match.
The decode-acceptance subtask is checked in `SOURCE-CONVERSION-GATE.md`; the
broader State transaction stays open. No code change, build or test was needed
for this source-level comparison.

## `gdn_multi.py::keep` accepted-row parity — 2026-10-10

Compared `gdn_multi.keep`, `Tables` and `block` with the C pending-row and GDN
cycle owners. Both retain each segment's first accepted row IDs, flip the
scratch parity, fold the prior bank on the next round, and shift convolution
windows by the accepted counts. C publishes the host frontier after ordered
DEVICE enqueue and retains the old cycle/tables through its reactive completion
boundary. This selected-path item is checked; terminal-stream removal remains
open. No code edit, build or test was needed for this source comparison.

## `multi.py` grammar-failure boundary parity — 2026-10-10

Compared all three selected `Constraint` failure points with the C request and
collective owners. `window` errors fail and retire only their Stream before
staging; `mask` errors escape the pinned round before acceptance, while C
poisons the owner because forward may have changed recurrent device State;
`advance` errors occur after prefix commit, preserve that prefix, fail only the
Stream and suppress its output. These three roadmap items are checked. Shared
GPU fault cleanup and complete cross-file ordering remain open. No build or
test was run.

## Prompt/decode/mixed accepted-state publication — 2026-10-10

Compared the pinned `forward.commit`, `MultiDecoder._absorb` and
`MultiDecoder.round` ordering with `commit_role`, `publish_role`,
`lie_qcol_commit_prompt` and `lie_qcol_accept_prefix`. Prompt-only commits the
complete prompt piece; decode-only shifts PLE tail, position and rolling PLE
history by the accepted input prefix; mixed commits prompt State before decode
sampling and later accepts the decode prefix. The host history uses exactly the
same token IDs as the committed rows, and host position publication occurs at
the same enqueue boundary as upstream `State.set_pos`; queued GDN resources
remain held through the reactive completion boundary. No source mismatch was
found, so no code edit was needed. The per-slot publication checkbox is closed
in [the fixed conversion gate](SOURCE-CONVERSION-GATE.md). This is source
correspondence only: no build or test was run.

## Terminal State reuse after accepted work — 2026-10-10

Compared `Stream.take`, `MultiDecoder.round/finish`, `_shrink`, `State.reset`
and `decode.prefill_begin` with request emission, collective retirement,
cache-policy finish/shrink and new admission. The selected no-MTP/no-vision
path drops held GDN rows, resets recurrent/convolution/PLE and position
metadata, and returns an unkept State to the free pool; new admission resets it
before prompt work. KV storage remains allocated on both sides, but position
zero excludes old rows until overwritten. C retains queued GDN cycle and table
loans until its acceptance poll; ordered reset and subsequent work remain on
the same stream. The terminal State-reuse checkbox is closed in [the fixed
conversion gate](SOURCE-CONVERSION-GATE.md). No source mismatch or code change
was needed. This is not runtime evidence; no build or test was run.
Draft-specific kept-prefix restore remains outside this baseline.

## KV/PLE State transaction source gate — 2026-10-10

Closed the selected no-MTP/no-vision accepted-State transaction after mapping
prompt-only, decode-only and mixed position/history publication, accepted PLE
tail and GDN rows, request completion, queued GDN retirement, cache-policy
release and State reset before reuse. The source mapping and its two child
closures are recorded in [the fixed conversion gate](SOURCE-CONVERSION-GATE.md)
and [the algorithm parity ledger](ALGORITHM-PARITY.md). The source-operation
gate advances from 13/16 to 14/16; shared GPU failure and end-to-end ledgers
remain open. No build or test was run.

## Shared CUDA/device failure mapping — 2026-10-10

Compared preflight and post-enqueue failures, device completion observation
and GDN acceptance with the pinned `_pass`/`MultiDecoder.round` exception
boundaries. C validates selected windows and staging readiness before queue
submission; recoverable prompt preparation and grammar-window/advance errors
remain request-local. Errors in a shared forward or after partial device/GDN
commit poison the owner because accepted device State may already have changed;
the owner retains tickets and loans through drain/close. This matches the
source's round-level propagation where the state cannot be rolled back. The
shared CUDA/device failure checkbox is closed in [the fixed conversion
gate](SOURCE-CONVERSION-GATE.md). The source-operation gate remains 14/16 with
cancellation/close and end-to-end mapping open. No build or test was run.

## Cancellation and partial-work close lifecycle — 2026-10-10

Traced prompt PLE cancellation through cancel/observe/release and the drain of
queued HOST-to-DEVICE copies. Collective close synchronizes its owned CUDA
stream, settles or retains the queued GDN ticket, retires PLE/completion loans,
aborts and closes sampler and grammar-mask tickets on their owning queues, then
releases State slots and shared pins. A PLE result that is not ready or a failed
drain keeps the owner alive for retry; it does not free a still-borrowed loan.
This LIE lifecycle has no direct upstream cancellation operation. The
cancellation/close checkbox is closed in [the fixed conversion
gate](SOURCE-CONVERSION-GATE.md); the failure-path parent and end-to-end source
gate remain open. No build or test was run.

## Failure-path source gate — 2026-10-10

Closed the selected failure-path parent after mapping prompt I/O/compute
recovery, grammar window/mask/advance boundaries, shared CUDA faults and
partial-work cancellation/close. Request-local failures retire only their
affected Streams where the pinned source recovers; failures after shared device
State may have changed poison the collective and retain resources through
drain. The fixed gate advances from 14/16 to 15/16; only the end-to-end ledger
remains open. No build or test was run.

## Prompt-only end-to-end source flow — 2026-10-10

Mapped `MultiDecoder._fill/_pass` through PLE read-ahead, staging, `compute`,
final-row extraction, full prompt commit and `_joined` first-token sampling to
the collective prompt-read-ahead, `stage`, layer/final-projection, commit and
request-sampling owners. HOST PLE/ID data is copied to the DEVICE role before
the staging event; host position/history publishes at commit enqueue, while
the checked completion gates sample and output. Existing HC, Attention/RoPE,
QMM and final-projection ledgers carry the BF16/F32 conversion details. The
reactive waits preserve the source dependencies and do not change operation
order. The prompt-only flow checkbox is closed in [the fixed conversion
gate](SOURCE-CONVERSION-GATE.md); no build or test was run.

## Decode-only end-to-end source flow — 2026-10-10

Mapped the pinned `MultiDecoder.round` order—grammar window, one-row no-MTP
stage, GDN/attention tables, forward, grammar mask, sample, EOS/room acceptance,
GDN keep, accepted-prefix commit, grammar advance and `Stream.take`—to native
decode selection, grammar preparation, collective stage/forward, sample,
`verify_sampled`, accepted State commit and request emission. The accepted
prefix advances recurrent/convolution, PLE tail/history and position; the
sampled token is emitted only after request commit/grammar handling. Existing
operation ledgers cover BF16/F32 and rounding boundaries. Reactive completion
does not change the dependency order. The decode-only flow checkbox is closed
in [the fixed conversion gate](SOURCE-CONVERSION-GATE.md); no build or test was
run.

## Selected-path TensorFold → C/CUDA source crosswalk — 2026-10-10

Added the phase crosswalk to the existing [algorithm parity ledger](ALGORITHM-PARITY.md): pinned selected caller, C/CUDA owner, State/order mapping and the corresponding BF16/F32/quantization ledgers are now indexed together. It explicitly scopes out MTP, vision, TP2/ModelOpt alternatives and HTTP/frontend work, and labels LIE reactive/fault/resource ownership as additions. This closes the final child item under the end-to-end source ledger; its parent sign-off remains the one open top-level item (15/16). Historical 48/48 file correspondence is not an algorithm-parity percentage. Generated-code, numerical, fault-injection and performance acceptance remain unclaimed. No build or test was run.

## Selected patched TensorFold source-conversion gate closed — 2026-10-10

Closed the end-to-end parent after its prompt-only, decode-only, mixed-flow and
source-crosswalk children were recorded. The fixed source-conversion gate is
now **16/16 top-level items checked** for its explicitly selected five-stream,
world-one, affine4/group32, SSD-PLE, KV8, no-MTP/no-vision profile. This is the
source-operation/caller-order conversion checkpoint; it is not numerical
acceptance of the current binary. Generated-code/layout inspection, numerical
State/logit/token comparison, injected-fault qualification and performance
remain open in [the algorithm parity ledger](ALGORITHM-PARITY.md). The 48/48
historical file correspondence count is not the completion measure. No build,
CTest, sanitizer, GPU run or benchmark was run.

## Selected-path numerical-operation and launch/source audit — 2026-10-10

Closed the remaining source-only audit item in the existing algorithm parity
ledger. The selected caller crosswalk and the 16/16 conversion gate cover
cold-load/startup, prompt-only, decode-only and mixed execution, selected
dispatch and launch geometry, State/commit ordering and numerical conversion
boundaries. A direct comparison of the pinned n-gram and SSD PLE row path with
the native C owners, plus the PLE embed/gate/convolution kernels, found no
remaining selected source-operation mismatch. The selected source conversion
is complete; the matching selected-path source-correspondence checkbox in
`ALGORITHM-PARITY.md` is now closed. The historical 48/48 count remains file
mapping coverage, while 16/16 is the operation-level conversion gate.
Generated-code, installed-artifact, numerical State/logit/token, fault/lifetime
and performance acceptance are still open. No build, test, sanitizer, GPU run
or benchmark was run.

## Current-source C1 State/logit harness — 2026-10-10

The recorded five-stream 8K/64K State/logit receipts use an earlier build.
Read-only hash comparison finds 62 differences across 732 common runtime
files versus the current source, so those receipts do not qualify this
worktree. Updated the existing C1 runner to transport and hash the full current
source, build it afresh for either context, and compare the same 692 State/logit
fields plus output IDs. Local syntax checks cover the runner, remote controller,
build script and independent postflight script; no remote build, GPU run or
benchmark was started. The source conversion gate remains 16/16; no numerical
parity checkbox is closed by this harness change.

Source review of TensorFold's pinned CUDA `sample_streams/sample_rows` found
that `top_k=0` reads all vocabulary values, then runs the ordinary host
`choose_rows` rule in stream-group insertion order. The C collective had sent
this case through the separate quantized nucleus flow before other groups.
Sampling grouping and resource admission now represent it as a full-vocabulary
group, using the existing exact C `choose_rows` path. No roadmap checkbox was
changed; no build or test was run.

## ModelOpt TP1 head/dense initial audit — superseded, 2026-10-10

The initial read of `weights.py::load` and `dense()` was incomplete and led to
incorrect head and dense dispatch claims. Those claims and the corresponding
native change were corrected by the later
[full source re-read](#modelopt-densehead-dispatch-correction--2026-10-10).
The final source behavior is recorded there and in the existing ModelOpt
correspondence ledger. No test or build result came from the initial audit.

## ModelOpt PLE global scale selection source correction — 2026-10-10

Compared `host_table.py::open_table` with the ModelOpt PLE catalogue and load
caller. The source requires global `weight_scale` for FP8 tables and
`weight_scale_2` for NVFP4; NVFP4 does not consume global `weight_scale`, and
BF16/affine4 consume neither. The C catalogue had treated these scalars as
optional and could pass `weight_scale` through on NVFP4. It now binds the
format-specific required scalar and leaves unused scale views empty. The
ModelOpt PLE binding uses identity as the GPU BF16 embedding scale, because
`stage_ple_rows` has already applied FP8 or NVFP4 scaling before
`glue.ple_embed_bf16`; the mapped host-table owner reads and applies the
format-specific scalar. Updated the existing PLE ledger. No build, test or GPU
run was made.

## ModelOpt dense/head dispatch correction — 2026-10-10

A full read of the pinned `weights.py::dense`, `face`, `weight_bf16` and
`load` paths corrected the previous source audit. E4M3 dense weights select
128x128 block FP8 when `.weight_scale_inv` exists; otherwise U8
`.weight_scale` selects MXFP8. Unscaled dense linears accept only BF16/F16/F32.
The head follows a separate conditional: block FP8 when its
`.weight_scale_inv` exists, otherwise `weight_bf16()`'s plain BF16/F16/F32
cast. Restored those dispatches in the C catalogue and head binder, including
block-scale geometry validation, and corrected the existing correspondence
ledger. The earlier ModelOpt dense/head correction text above is superseded.
No roadmap checkbox is closed by this fix; no build, test or GPU run was made.

The same source pass checked `moe_nvfp4`'s routed checkpoint tensors. The
source requires U8 expert codes, validates scale-array shapes in the packer,
then views scale storage as U8 without restricting its original one-byte dtype.
The C catalogue now admits BOOL, U8, I8 and E4M3 scale bytes while retaining
the U8-only code check. This preserves the source's byte interpretation; the
selected checkpoint dtype remains unbound. No roadmap checkbox is closed and
no build, test or GPU run was made.

## Correction: TensorFold CUDA `top_k=0` sampling branch — 2026-10-10

The preceding `top_k=0` note misread the pinned CUDA caller. In
`cuda/sampling.py::sample_streams`, positive-temperature streams with
`top_k=0` are passed to `nucleus_rows` individually, in stream order, before
the remaining candidate-count groups launch; `sample_rows` selects the same
nucleus path. Restored `lie_sampling_groups_plan`'s nucleus list for this
branch. The existing CUDA sampling owner then runs its admitted nucleus mass,
shares and host draw path before launching the ordinary groups, matching that
caller order. The existing HOST metadata fixture already expresses this
contract. The earlier claim that this branch used full-vocabulary
`choose_rows` was incorrect and is superseded here. No roadmap item changed;
no build, test or GPU run was made.

## Matched current-source performance window r7 — 2026-10-10

On `.158`, the exact current C/CUDA source build (`synapse-lie-bench`, binary
SHA-256 `ab6bebca99d72c642c7142e5deb62ae4af8fe9968d7b196400115a96f0791310`)
was compared directly with the pinned patched TensorFold v0.6.1 engine. The
native metadata plan confirmed collective flow, KV8, 2048-row prefill and SSD
PLE. Each completed context used the same physical prompt, one warmup, three
measured trials and 256 output tokens. Full output IDs matched on all four
paired warmup/measured trials at 8K, 64K and 128K.

Median native/TensorFold rates were 2597/2284 prefill-to-first-token tok/s and
32.2/35.6 decode tok/s at 8K; 2384/2552 and 30.7/33.0 at 64K; and 2159/2309
and 30.4/32.2 at 128K. This is +13.7% prefill at 8K, −6.6% at 64K and −6.5%
at 128K; decode is −9.4%, −7.2% and −5.8%, respectively. Per-trial timings,
min/max ranges, output-ID hashes and the chart are in
[`summary.md`](../evidence/mlx-current-performance-summary-r7/summary.md),
[`rates.csv`](../evidence/mlx-current-performance-summary-r7/rates.csv) and
[`throughput.png`](../evidence/mlx-current-performance-summary-r7/throughput.png).

The 260095-token original arm did not complete its first trial: the owned
thermal supervisor stopped it when GPU firmware margin reached its 5°C guard
with fans at 12/12 (GPU sample 81°C, hottest sensor 90°C). No 260K throughput
result or native 260K arm is claimed. The window closed with GPU free, owned
containers absent, the original reference identity and model metadata
unchanged, and the lease released. This partial benchmark does not close
performance parity or qualify HTTP, concurrency, MTP or vision-input behavior;
the existing parity checklist remains unchanged.
