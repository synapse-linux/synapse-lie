<!-- SPDX-License-Identifier: MIT -->
# Provenance and dependency boundaries

FP8/NVFP4 PLE selected-row conversion follows the independently retained
TensorFold v0.6.1 `host_table.FP8Table/NVFP4Table/open_table` and
`cuda/nvfp4/format.py` at `17c73e189f5e6a5304cda7ea37f086f9c49b4788`,
with the pinned official recipe already applied. Derived C code keeps MIT AND
Apache-2.0 and retained upstream LICENSE/NOTICE. No upstream source,
checkpoint or dependency is modified; first-party contracts remain MIT.
[Mapping](../docs/ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

BF16 PLE binding/gather/staging/embedding translates the same independently
retained TensorFold v0.6.1 `host_table.BF16Table/_copy_rows/open_table`,
`cuda/forward.stage_ple_rows/ple_block`, `cuda/glue._ple_embed_bf16` and the
requested-SSD startup guards in `cuda/engine.py` and `cuda/weights.py`.
The pin remains `17c73e189f5e6a5304cda7ea37f086f9c49b4788` with the already
applied official default recipe at `4c0dea8e`. Derived C/CUDA sources retain
MIT AND Apache-2.0 and the original LICENSE/NOTICE; public contracts and
synthetic fixtures remain first-party MIT. No upstream source, model payload
or dependency is modified. [Mapping](../docs/ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

The shared SSD byte algorithm in `src/row_read.c` translates independently
retained TensorFold `SSDTable.gather/_reads/_fill` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, under MIT AND Apache-2.0 with the
original LICENSE/NOTICE in `tensorfold-v061-path/`. PLE binding, RAM/SSD
selection and segment staging follow that same pinned `host_table.py` and
`cuda/forward.py`; recipe controls remain pinned at `4c0dea8e`. Sorted-unique
IDs and inverse positions are expressed in C; no NumPy sorting implementation
is copied. Generic file/queue/admission/lifetime contracts and fixtures are
first-party MIT. No upstream file, model payload, dependency or numerical
kernel is changed. [Mapping](../docs/ALGORITHM-PARITY.md#ple-storage-and-segment-source-conversion--2026-10-09).

PLE optional table-scale loading, flat/nested shard selection and ordered
affine4/BF16 scaling derive from independently retained TensorFold v0.6.1
`weights.py`, `host_table.py`, `forward.py` and `glue.py` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. Derived C/CUDA files retain MIT AND
Apache-2.0 and the original LICENSE/NOTICE. Scalar `.float()` uses retained
PyTorch `9186a08b2c12b534aa935ca92e3f94834939c06a` Copy/CUDALoops/DynamicCast
definitions under BSD-3-Clause. The generator expands private dtype facades
(including CUDA F16 storage/conversions), leaving extracted numeric bodies
unchanged; no Torch runtime or original type crosses the C ABI. Contracts,
ownership and fixtures remain first-party MIT. No upstream source is modified.
[Source mapping](../docs/ALGORITHM-PARITY.md#ple-table-scale-source-conversion).

The native four-bit KV numerical source derives from independently retained
TensorFold v0.6.1 `kvquant.py`, `glue.py` and `attention.py` at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`. `kernels/cuda/kv_math.cuh`,
`attn_prep.cu` and `attention.cu` retain MIT AND Apache-2.0 and the upstream
LICENSE/NOTICE in `tensorfold-v061-path`. Existing older MIT derivations retain
their attribution. C17 format admission, State accounting and CLI wiring remain
first-party MIT. No original source or checkpoint is modified and no dependency
is installed. [Derivation and native transport scope](../docs/ALGORITHM-PARITY.md#four-bit-kv-source-conversion).

Current selected QMM/expert source review uses independently retained official
TensorFold v0.6.1 text and leaves numerical bodies and their original licenses/
notices unchanged. Direct body diffs record native guards and actual dispatch;
no compiler, model or qualified historical artifact is changed or re-executed.
[Scope](../docs/CUDA-QMM-EXPERT-SOURCE-AUDIT.md),
[identities](tensorfold-qmm-expert-selected-source-audit.json).

Private `kernels/cuda/triton_f32.cuh` is first-party MIT and specifies FP32
operations from the retained official Triton NVIDIA elementwise lowering at
`f797708c0626e5f9840ca5b0a98790e2c7cb09ad`. No compiler source is linked.
Existing TensorFold-derived numerical callers keep MIT AND Apache-2.0 and
their original notices. Native original CUDA GDN/expert math is preserved.
Shared normalization extraction retains existing native FMA/separate mean and
root/FTZ bindings; it does not establish installed generated-math identity.
[Scope](../docs/CUDA-TRITON-F32-SOURCE.md),
[source identities](tensorfold-triton-f32-source-audit.json).
[Normalization extraction identities](tensorfold-normalization-source-audit.json).

Selected HC paired raw-input kernels derive from frozen TensorFold HC source
under MIT AND Apache-2.0 with retained LICENSE/NOTICE. New private ring policy
and shared F32/bitwise transport are MIT. The independently retained official
Triton source supplies direct-load distance/buffer policy; no compiler source
is linked or installed. [Scope](../docs/CUDA-HC-DECODE-PAIRED-SOURCE.md),
[source identities](tensorfold-hc-decode-paired-source-audit.json).

Selected HC complete dot producers, N-first warp/register mapping, direct
post-dot parameters/XS and launch axes retain the frozen TensorFold numerical
license/notice boundary. The retained official Triton reference supplies layout
and staging policy source; no compiler source is linked into the engine.
[Current source scope](../docs/CUDA-HC-DECODE-STAGING-SOURCE.md),
[identities](tensorfold-hc-decode-staging-source-audit.json).

Selected original HC decode now consumes existing tiled down/up arrays with
unpadded group-major parameters. `kernels/cuda/qmm_tiled_operand.cuh` and the
numerical branch retain MIT AND Apache-2.0 with frozen TensorFold v0.6.1
LICENSE/NOTICE; shared C17 admission/binding remains MIT. This manual source
derivation is uncompiled/unrun and is not current model/performance qualification.
[Scope](../docs/CUDA-HC-DECODE-TILED-SOURCE.md),
[source identities](tensorfold-hc-decode-tiled-source-audit.json).

Shared C17 prompt normalization now translates TensorFold v0.6.1
`server/messages.py` at `17c73e189f5e6a5304cda7ea37f086f9c49b4788`.
`src/prompt_messages.c` retains MIT AND Apache-2.0 plus the original capsule
LICENSE/NOTICE. Public contracts/native ownership are MIT. The existing C JSON
reader/serializer is extracted into `json_document.c` for grammar and prompt
input; original CPython numerical source/licenses and arithmetic bindings stay.
No new SDK/interpreter/JSON-C dependency is installed or required by these
components. Source is uncompiled/unselected and checks remain postponed.
[Current source scope](../docs/PROMPT-MESSAGES-SOURCE.md),
[source identities](tensorfold-prompt-messages-source-audit.json).

Current selected MoE constants/parallel weights and standalone combination
geometry derive from v0.6.1 `cuda/moe.py` at
17c73e189f5e6a5304cda7ea37f086f9c49b4788. The numerical file retains
MIT AND Apache-2.0 plus original LICENSE/NOTICE and earlier MIT attribution.
GDN and grouped expert bodies reviewed here stay unchanged at their recorded
derivations. `tensorfold-moe-source-audit.json` records current source identities
and the remaining generated-pipeline scope; historical qualification receipts
and frozen vendor files are preserved. [Current source](../docs/CUDA-MOE.md).

Separate HC norm/activation/mix now derive their geometry and ordered selected
shape specialization from frozen v0.6.1 glue.py at
17c73e189f5e6a5304cda7ea37f086f9c49b4788. `kernels/cuda/hc.cu` retains
MIT AND Apache-2.0, original LICENSE/NOTICE and the earlier MIT notice. The
shared native group32 helper retains its recorded MIT basis. First-party C17
controls and frozen vendor files stay. Current source identities and deferred
acceptance are recorded in `tensorfold-hc-vector-source-audit.json`;
[source scope](../docs/CUDA-HC.md).

The current numerical QMM fragment header retains the complete frozen v0.6.1
body at17c73e189f5e6a5304cda7ea37f086f9c49b4788. Decode reuses original LaneTile
and architecture branches; both files retain MIT AND Apache-2.0 with the
original LICENSE/NOTICE and earlier MIT notice. First-party C17 controls remain
MIT. Current derivation supersedes the initial numerical basis without changing
frozen vendor files or historical receipts. No build/test/SDK/model action ran.
`tensorfold-qmm-decode-v061-audit.json` records exact source identities;
[reviewed correspondence and limits](../docs/CUDA-QMM-DECODE-V061.md).

Current group32 QMM launch wrappers reuse a first-party MIT C17 setup registry
owned by their CUDA memory parent. This replaces native per-launch configuration
with once-per-kernel configuration for selected serial/twin/MTP/collective paths.
Numerical bodies and frozen vendor sources are unchanged by this increment.
Original v0.6.1 prefill retains MIT AND Apache-2.0 and its LICENSE/NOTICE;
the earlier decode derivation retains its recorded MIT basis. Checked failure
and parent lifetime differ from upstream static booleans. Current source digest
and uncompiled/unqualified scope are recorded in
`tensorfold-qmm-prefill-v061-audit.json` and
`../docs/benchmarks/2026-10-08/kernel-setup-source/checkpoint.json`.
[Shared setup contract](../docs/KERNEL-SETUP.md).

The uncompiled calibration extension independently retains official
PyTorch9186a08b2c ReduceMomentKernel.cu in `pytorch-9186a08b2c-mean`, with original
URL/bytes/SHA256 and the already-retained upstream BSD3 license. Complete
MeanOps is isolated in reduce_mean_pinned.cuh beside the existing ReduceOp;
shared F32 mean, I64 arange/add and C17 bindings retain MIT AND BSD-3-Clause.
TensorFold GDN/calibration/global-RoPE/window translations retain MIT AND
Apache-2.0 at17c73e189f5e6a5304cda7ea37f086f9c49b4788 with LICENSE/NOTICE.

The logprob arange extractor now selects the specific NVIDIA branch instead of
the first unrelated header #else. Its materialized thread-count definition and
provenance hashes change to original CUDA64; other worklets and old frozen
capsules remain unchanged. No installed dependency, model, remote build or
GPU run is changed. Source generation is not SDK/numerical/performance evidence.
[Weight preparation scope](../docs/CUDA-WEIGHT-READ-AHEAD.md).

The uncompiled native weight row selector reuses original numerical bodies in
logprob_rows_pinned.cuh, logprob_gather_pinned.cuh and gather_pinned.cuh for
opaque U32/BF16 copies. Original PyTorch9186a08b2c SmallIndex/gather control is
instantiated with C17 vocabulary geometry; no body or frozen capsule changes.
New selection source carries MIT AND BSD-3-Clause and references existing
candidates/logprobs/index-gather licenses. Remaining typed TensorFold component
translations retain MIT AND Apache-2.0 and pinned v061 LICENSE/NOTICE. Source
inspection is not build/SDK/model/performance acceptance.
[Weight preparation scope](../docs/CUDA-WEIGHT-READ-AHEAD.md).

The current uncompiled weight-preparation extension uses only the already
independently retained TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788
and PyTorch9186a08b2c allocator policy capsule. No upstream or model artifact
is modified or refetched. C17 native stream pools/events/ownership are MIT;
algorithmic get/fallback/HC/GDN/MTP translations and selected weight kernels
carry MIT AND Apache-2.0, referencing the frozen TensorFold LICENSE/NOTICE.
Typed source projection is first-party metadata code. The standalone shared
allocator does not link Torch/ATen. No new dependency, build or test is invoked;
whole-model selection/numerical/performance acceptance remains open.
[Current weight source scope](../docs/CUDA-WEIGHT-READ-AHEAD.md).

The original Torch grammar CUDA mask now materializes16 selected definitions
plus63 inherited pointwise bodies, with only uniform kernel guards and an
additive private Byte=0/U8 cast facade. Four official pinned files (LICENSE,
TensorAdvancedIndexing.cpp, PadNd.cpp, AccumulateType.h) are independently fetched
in pytorch-9186a08b2c-grammar-mask with URL/bytes/SHA256. All previous frozen
PyTorch/TensorFold/XGrammar/DLPack bytes and materializations remain unchanged.
Original clone/pad/memcpy/advanced index/control are retained; no fused mask,
ATen runtime or CPU numerical model operation. First-party C17 lifetime/resource
policy is MIT; original numerical source keeps BSD3 attribution. The initial
failed materialization1 is preserved; corrected source0 is not compile/SDK/GPU/
algorithm/performance acceptance. [Scope](../docs/CUDA-GRAMMAR-MASK.md).

Original optional XGrammar0.2.8, commit97787376faee5ed8466cfad57c99855e4ce2f6aa,
is retained independently in xgrammar-97787376fa:271 unchanged official files
and Apache2 license, including picojson's original embedded BSD2 notice. Its
mandatory DLPack gitlinkbbd2f4d32427e548797929af08cfe2a9cbb3cf12 supplies37
unchanged official files/Apache2 license. source.json inventories retain each
path/bytes/SHA256 and archive/URL identity; no frozen vendor byte is patched.
Only original non-TVM C++ compiler/matcher sources are optionally built behind
a private C ABI; C17 owns control/window/lifetimes. Default absence refuses
compilation, never substitutes another matcher. No dependency installation or
compile/SDK/GPU/model acceptance occurs. Candidate version is not installed
reference identity. [Source and qualification boundary](../docs/GRAMMAR-CONSTRAINT.md).

Original first-dimension vectorized gather now retains independently fetched
IndexKernelUtils.cu/LICENSE at PyTorch9186a08b2c in the index-gather capsule,
with exact official URL/bytes/SHA256. Ten selected memory/eligibility/vector
definitions retain exact source/materialized hashes; original numerical bodies
are unchanged except a uniform execution guard. Existing generic gather's ten
numerical definitions/guard transforms remain identical; its private selected
index-size/stride facade now supports first-dimension metadata too. All existing
frozen vendor bytes stay unchanged. Plain C17 owns contracts/geometry/dispatch;
attributed numerical CUDA methods retain BSD3 notices and no ATen/Python runtime.
No compile/SDK/GPU/numerical/performance acceptance follows.
[Coverage and pending qualification](../docs/CUDA-LOGPROB-ROW-GATHER.md).

The unqualified C17 concrete raw-logprob capture/controller translates the
retained TensorFold17c73e18 cuda.logprobs.capture and qwen4_exp.cuda.multi
capture-before-commit/_joined order. It composes the existing attributed
PyTorch9186a08b2c numerical bindings and unchanged original LSE artifacts.
No frozen vendor bytes change and no new runtime Python/ATen dependency enters.
Core admission/lifetime/reactive completion and client selection are first-party
MIT; numerical methods retain their original MIT/BSD3 notices. Source completion
does not establish installed artifact/SDK/GPU/whole-algorithm acceptance.
[Current composition boundary](../docs/CUDA-LOGPROB-CAPTURE.md).

Raw-logprob numerical source independently retains ten official fixed-pin
PyTorch files in pytorch-9186a08b2c-logprobs, including LICENSE/URL/bytes/SHA256.
New materializations retain original worklets/SmallIndex and uniform guards,
under MIT AND BSD-3-Clause with exact selected-text hashes. Existing frozen
vendor bytes remain unchanged. The original TensorFold raw LSE source is not
rewritten: a prepared build-only generator emits unchanged compiled numerical
artifacts and C17 descriptors. It is NOT executed/qualified here; no Python/
Triton/ATen runtime inference dependency is introduced. Installed compiler/
artifact/SDK/numerical/native-fit acceptance remain open; the concrete capture
owner above now advances the integration gap in source.
[Source and dependency boundaries](../docs/CUDA-LOGPROB-NUMERICAL.md).

Unqualified logprob prerequisites add signed-I64 selection/sort using retained
PyTorch9186a08b2c integer radix trait, integral _isnan and Sort/NumericLimits
bounds. Frozen source/license bytes and pinned numerical bodies stay unchanged;
source/text hashes/transforms are in kernels/cuda/logprob_i64_source.json. The
MIT C17 collector translates TensorFold17c73e18 engine.probabilities.Probabilities.
No ATen/Python runtime enters its API; that87aacbe8 component checkpoint alone
did not supply complete GPU capture.
[Unqualified scope](../docs/CUDA-LOGPROB-COMPONENTS.md).

Unqualified MIT C17 copy-index/Stream/request control translates frozen
TensorFold17c73e18 qwen3_5.cuda.decode.CopyIndex and its qwen4_exp.cuda.multi
admit/_draft_all call sites. Frozen bytes and TensorFold-LICENSE stay unchanged.
Open-addressing storage retains original immutable tuple/occurrence semantics;
it adds no Python/NumPy/ATen runtime, GPU numerical kernel or HTTP-owned state.
The shared warm/bench source selects default0 configuration, not a qualified
performance gain. [Scope](../docs/CUDA-COPY-DRAFTING.md).

Current unqualified serial prompt/initial-MTP and confidence0 mapped sampling
control translates frozen TensorFold17c73e18 `_joined`, `draft`, `absorb` and
`sample_mapped`. New numerical vector indexing translates selected
IndexKernel.cu at the existing PyTorch9186a08b2c pin, under MIT AND BSD-3-Clause.
The exact official19,557-byte raw file, URL and SHA256 are retained in that
vendor tree/source.json with its existing BSD3 license. No production Python/
ATen/NumPy dependency or upstream type enters the C ABI. Source availability
is not compilation, numerical, installed-vendor or performance qualification.
[Current source contract](../docs/CUDA-PROMPT-JOIN.md).

The additive initial packet/sampler source follows unchanged TensorFold
Engine.sample_draft at17c73e18: separate LSE-before-selection, top_k0 full draft
vocabulary and3/2*k+1 packet layouts. Reused CUDA reduction/top-k numerical
source retains its recorded provenance/licenses; the new typed concat is MIT.
Original AST controls use explicit completed endpoints and frozen bytes, not
Torch/model forward or GPU/vendor equivalence. [Scope](../docs/CUDA-INITIAL-PACKET.md).

MIT C17 request/Stream control translates frozen TensorFold17c73e18
cuda.streams.Stream and qwen4_exp.cuda.multi.MultiDecoder.round ordering.
Unchanged original AST runs only HOST metadata and inert numerical/grammar
endpoints. Current MTP absorption corrects a prior caller error: sampled physical
tokens feed mtp_stage, while gdn_multi.keep indices feed held recurrent State.
Old source/receipts remain historical; no new third-party code/runtime or
numerical definitions are imported. [Scope](../docs/CUDA-REQUEST-ROUND.md).

MIT C17 nucleus shares composition translates frozen TensorFold17c73e18
cuda.sampling._shares one_rank, unmapped control against unchanged numerical
components. Four untouched official PyTorch9186a08b2c files preserve URL/bytes/
SHA records for zero/fill, tensor construction and transfer frontiers. Original
AST methods execute only inert HOST dtype/shape/stride facades; no Torch
production runtime, tensor math, main model or performance acceptance follows.
[Current scope](../docs/CUDA-NUCLEUS-SHARES.md).

Original PyTorch9186a08b2c cat source retains17 definitions from Shape.cu and
MemoryAccess.cuh; four execution kernels gain uniform guards. Three untouched
official indexing files extend the URL/bytes/SHA inventory at the same pin.
Generated numerical source/translated C17 selectors retain MIT AND BSD-3-Clause
and original BSD3 notice. Private opaque types/metadata remain inside numerical
code; no ATen runtime or upstream type is added to the C ABI. Original HOST
methods compile over inert endpoints only; template syntax/source hashes do
not confer CUDA bit-copy, model, main sampling or performance parity.
[Current scope](../docs/CUDA-CAT.md).

MIT C17 nucleus mass composition translates the unchanged TensorFold17c73e18
`cuda.sampling.nucleus_rows` prefix through its shared numerical components.
No existing CUDA numerical body or runtime dependency changes. Original
TensorFold AST runs over inert shape/dtype facades only; independently compiled
original PyTorch9186a08b2c TensorIterator metadata retains BSD3 attribution in
its persistent HOST fixture. Controls/source hashes do not qualify CUDA math,
main request integration, model fit or performance. [Scope](../docs/CUDA-NUCLEUS-MASS.md).

Original PyTorch9186a08b2c pointwise/CUDALoops numeric source now retains63
definitions across18 official files. Twenty-two untouched source files extend
the same recorded URL/byte/SHA inventory, including BFloat16 header-only
implementation and original ufunc add/generators. Private sampling-domain dtype
facades add no ATen runtime or upstream types to C ABI. Three selected kernels
gain uniform guards. Generated numerical source/translated C17 control remain
MIT AND BSD-3-Clause, with original BSD3 notice; first-party contracts and
dispatchers remain MIT. Original scalar reciprocal lifting and separate numeric
operations are retained. HOST tests/template syntax/source hashes do not confer
CUDA arithmetic, model, main integration or performance parity.
[Current scope](../docs/CUDA-POINTWISE.md).

Original PyTorch9186a08b2c scatter/gather assignment, opaque8 type,128x8 kernel,
OffsetCalculator/dividers and device lambda are mechanically retained in the
new gather port. Five independently fetched official files (ScatterGatherKernel,
IndexKernelUtils, Copy, Loops, TensorIterator header) extend the recorded source
inventory at the same commit. Original TensorIterator/TensorTopK control and
same-device native allocator copy guide the C17 composition; BSD3 notices remain
in both capsules. No Torch/ATen production runtime is added. HOST checks and
source hashes confer no CUDA math/vendor/model/performance acceptance.
[Current scope](../docs/CUDA-TOPK-ORDER.md).

Original small/large sort gains shared C17 control with21 mechanically retained
PyTorch9186a08b2c definitions. Six official files (Sort.cpp/SortStable.cu and
CUB declarations/pair/key wrappers/reference) are independently fetched at the
same pin, retaining URL/byte/SHA inventory and original BSD3 notice. Generated
numerical source/translated selectors remain MIT AND BSD-3-Clause; first-party
contracts/dispatchers are MIT. Two original unguarded kernels are occupancy-only;
six selected declarations add uniform guards. Existing55 numerical source files
stay unchanged. No ATen runtime, sibling code, remote/GPU/model action or full
algorithm/performance acceptance follows. [Current scope](../docs/CUDA-SORT.md).

Current reduction/top-k original numerical source now compiles on the
ARM64/SM121 SDK, preserving all33/35 extracted original definition hashes.
Changes are private sum submission wrappers, compiler constexpr/lambda support
and U32 sort-stride deduction; original numerical bodies/notices are unchanged.
No ATen runtime/model execution or vendor/math/performance equivalence follows.
[SDK provenance and exact scope](../docs/CUDA-SAMPLING-SDK.md).

The official PyTorch9186a08b2c capsule gains five untouched files for original
BF16 argmax, function traits, typed loads, integer divider and numeric helpers.
URL/byte/SHA inventory and original BSD3 notice are retained. Shared C17 geometry
and typed owner accompany33 mechanically preserved original definitions,
including complete ReduceOp; existing F32 reductions select the same class.
Translated/generated source retains MIT AND BSD-3-Clause; first-party public
contracts/dispatchers are MIT. Raw preprocessor branch over-extraction and a
superseded ROCM-only shuffle are preserved as rejected source, never CUDA/GPU
qualified. No ATen runtime or sibling project source is linked/imported.
HOST/source checks leave SDK/vendor/math/main producer acceptance open.
[Current provenance and scope](../docs/CUDA-REDUCE.md).

Shared C17 F32/F64 top-k geometry/submission preserves original NVIDIA
selectors, typed radix widths and the nucleus1024 CUB medium result sort.
Official PyTorch9186a08b2c capsule gains four independently fetched original
sort/accessor files at the same recorded pin. The generator retains35 original
definitions, adding only uniform guards to eight CUDA declarations. Original
BSD3 notices/source bytes remain; no ATen/Torch runtime or sibling artifact is
imported. HOST metadata/source checks leave SDK/vendor/GPU/performance open.
[Exact current scope](../docs/CUDA-TOPK-F64.md).

MIT C17 `nucleus.c`/`sampling_groups.c` translate frozen TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788 `cuda.sampling._draw` and
`sample_streams` control. TensorFold's MIT notice remains in TensorFold-LICENSE
and the source capsule. Exact binary64 Fraction cutoff uses first-party C17
integer arithmetic; original physical-ID keyed draws use the existing C
sampling core. Unchanged original AST methods run only over explicit completed
HOST packets/inert tensor metadata, not CPU neural forward or GPU arithmetic.
[Qualified boundary](../docs/MAIN-SAMPLING.md).

MIT C17 `draft_accept.c` and collective verification translate frozen
TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788 `cuda.streams.accept`,
`gdn_multi.keep`, `MultiDecoder.round` and `forward.commit(states=False)`.
Original MIT notices remain in TensorFold-LICENSE and the source capsule.
Unchanged original AST methods run only over HOST token/tree/State metadata
fixtures; no neural forward or Torch/Python production delegation is added.
[Qualified boundary](../docs/CUDA-MAIN-VERIFY.md).

The MIT C17 packet owner and collective admission/binding translate frozen
TensorFold17c73e18 `_picks` tensor/sampling order and preserve its default head
IDs. Small typed CUDA copy/cast/concatenation kernels are first-party code;
original top-k and reduction source retains its separate BSD3 notices. No
Torch/Python production runtime is delegated. The unchanged original `_picks`
and `choose_rows` run over explicit completed packet fixtures for HOST-only
qualification. CUDA/vendor arithmetic and whole-engine/performance acceptance
remain open. [Exact scope](../docs/CUDA-DRAFT-PACKET.md).

The MIT C17 collective draft binding translates frozen TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788 `MultiDecoder._draft_all`, now using
verified sampled physical tokens. The earlier literal `gdn_multi.keep` caller
binding was wrong; those row operands only feed recurrent State. Attributed numerical ports and TensorFold/
NumPy notices remain. Original AST methods compare actual C17 staging/table/
owner traces over inert numerical endpoints and explicit picks. No CPU model
forward or production Python is added. GPU packet production and complete
algorithm/performance acceptance remain open. [Scope](../docs/CUDA-MTP-DRAFT.md).

The shared C17 `draft_chain.c`/`draft_sampling.c` translate original
`MultiDecoder._draft_all`/`_picks` HOST rules from frozen TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788. The additive physical-ID/min-p
sampling branch follows its `engine/exact_sampling.py`; TensorFold MIT notices
remain in `TensorFold-LICENSE`. The existing attributed NumPy pairwise reducer
and BSD3 notice remain unchanged. Checked generic C17 ABI, budgets, loans,
fixtures and AST oracle are first-party MIT. The oracle uses installed NumPy
only at the test boundary, replacing numerical forward/candidate production
with explicit fixtures. No Python/NumPy production dependency, CPU model
forward or live CUDA draft integration is introduced.
[Exact scope and remaining gates](../docs/DRAFT-POLICY.md).

C17 stage/prompt absorption translates frozen TensorFold
17c73e189f5e6a5304cda7ea37f086f9c49b4788 `mtp_stage`/`MultiDecoder._absorb`.
Numerical modules/MIT notices remain intact. AST HOST control executes unchanged
methods over inert metadata and compares actual C order, adding no production
Python dependency or CPU forward. [Scope](../docs/CUDA-MTP-ABSORB.md).

Private C17 collective MTP composition translates mtp.py/forward.py at frozen
TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788. Existing attributed CUDA
operators/notices remain unchanged; no production Python runtime or CPU forward
is added. Default draft experts retain decode/F32 slots and the original head
branches. HOST wiring/lifetime/sanitizer controls qualify composition only;
staging/warm/cut selection and CUDA acceptance remain open.
[Source and qualification scope](../docs/CUDA-MTP-FORWARD.md).

The default-draft C table derives from TensorFold qwen4_exp/cuda/draft_vocab.txt
at 17c73e189f5e6a5304cda7ea37f086f9c49b4788, SHA256
88d5b483a849ae9245b78b69f41f11cdfc8b5c024f0786c1c8196263857cc93e.
Original MIT attribution/notices remain in the generated table. The first-party
C17 catalogue/loading composition translates default selection/clipping from
weight_types.py/weights.py and reuses existing bit-preserving affine4 gather/
packing. No production Python dependency, requantization or CPU forward occurs.
HOST tests compare the complete set, sparse payload/map and loading lifetime;
CUDA MTP integration/performance remain open. [Receipt and scope](../docs/CUDA-DRAFT-HEAD.md).

New reusable CUDA RMS/stream-add source translates frozen17c73e18 TensorFold
`glue.py` _rmsnorm/_add_streams; the C17 input sequence translates mtp.py
mtp_compute's input portion. Original MIT attribution/notices remain intact.
Read-only existing baseline TTGIR/PTX/SASS and matching frozen-source hashes
guide reduction/rounding choices. Actual-C17 binding/descriptor/sanitizer checks
pass; new CUDA compilation/arithmetic and full MTP/warm/cut selection remain
open. No PyTorch runtime is introduced into production.
[Exact input-stage scope](../docs/CUDA-MTP-INPUT.md).

The first-party MIT C17 MTP catalogue/loading composition translates frozen
TensorFold `qwen4_exp/cuda/weights.py` MTPW names and norm convention at pin
17c73e189f5e6a5304cda7ea37f086f9c49b4788. It composes existing attributed
affine4/HC/attention/MoE bindings without requantization or numerical changes.
Original MIT notices remain intact. Four focused HOST byte/lifetime controls
and client object compilation qualify loading only; reduced draft head,
numerical MTP, warm/cut and fresh CUDA/performance acceptance remain open.
[Receipt](../docs/benchmarks/2026-10-06/mtp-weights/verification.json).

The first-party MIT shared C17 forecast policy translates unchanged original
MultiDecoder `_read_ahead` selection/width. Collective `begin_prefetched` retains
original decode-gather/forecast/prompt-gather order. Frozen original source and
MIT notice remain intact; HOST oracles execute integer/list metadata only.
Existing numerical CUDA and read-ahead worker implementations are unchanged.
This latest forecast increment is HOST-qualified. Preceding `a0dd250a` builds
on CUDA and matches all 256 original greedy outputs; seeded stochastic,
full state/logits and performance parity remain open.

The first-party MIT collective sampling-position binding translates frozen
TensorFold `cuda/sampling.py` and MultiDecoder `_joined`/`round`: absolute prompt
length or State position+1+verify row. Core metadata owns the mapping; clients
attach no RNG position formula. Existing samplers/numerical kernels remain
unchanged. Mixed and multi-row HOST/sanitizer controls qualify metadata only;
the corrected binding still requires real GPU/original-weight comparison.

The first-party MIT model/platform-neutral prompt policy independently
translates frozen TensorFold `prompt_plan.pass_limit` and MultiDecoder
`_order`/`_pieces`/`_timed`; production collective bindings own passed counters
and actual prompt-join order. Unchanged original bodies execute only over
integer/time HOST scheduling metadata, with no Torch/model runtime. Source pin
17c73e18 and upstream notices remain unchanged. Focused HOST/sanitizer checks
qualify scheduling/ownership; this later increment has no new GPU qualification.

The shared C17 collective executor independently translates the official frozen
TensorFold v0.6.1 `multi.py`/`forward.py` orchestration, composing the existing
attributed numerical ports and original buffer/GDN/State owners. Upstream pin
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, recipe pins, frozen sources and
licenses/notices remain unchanged. The new first-party MIT CUDA control file
only fills/copies control data and observes/combines faults; it replaces no
numerical operator. Production introduces no Python/Torch model runtime.
The collective target now compiles/links on the real SDK and matches all
256 greedy IDs in one C1 8K original-weight control. Its unchanged qualified
HC write/norm object was reused with identical source/dependencies/options;
new C17 and CUDA control units were compiled from current source. Full model
state/logit, algorithm and performance qualification remains open.
[Current integration scope](../docs/CUDA-QWEN-COLLECTIVE.md).

The current collective policy binding independently connects original
MultiDecoder admission/count/growth ordering and State cache-byte geometry
at that same frozen pin to the existing generic C17 cache policy. Original
sources/licenses/numerical kernels remain unchanged; production introduces
no Python environment/runtime access. ABI2 makes request admission explicit.
Source `872ef87f` builds/runs on the real SDK and preserves 256/256 original
outputs at C1 8K/256. Its incremental builder retains 102 verified archives
and 255 project dependencies, compiles six C17 units and recompiles no numerical
CUDA source. Positive first-trial timing observations do not establish whole-
algorithm/performance parity. A later first-party correction preserves the
original grow-then-reset order before admission publication; only focused
HOST/sanitizer qualification applies to that correction. Frozen sources and
upstream licenses remain unchanged; GPU pressure/full-state gates stay open.

The complete original window geometry and C17 resource group independently
translate official TensorFold state.py Buffers/_MoECfg, attention.py
AttnScratch, cuda/moe.py MoEBuffers and cuda/experts.py Plan/max_items, plus
gdn.py widths and the five MultiDecoder buffer-construction statements. Their
unchanged bodies/statements run only over inert HOST metadata endpoints.
Production owns allocations/loans and introduces no Python/Torch dependency.
Official source/recipe pins/licenses/notices and existing numerical CUDA bodies
remain unchanged. New prompt-window integer initialization is first-party CUDA
source, still SDK/device-unqualified. [Scope](../docs/ORIGINAL-BUFFERS.md).

The C17 pre-MoE/cohort/joined-expert policy and generic guarded-copy contract
are first-party MIT. Five official frozen TensorFold orchestration bodies
execute unchanged over inert HOST endpoints to qualify joined row/order/views;
no Python model runtime or source is substituted into production. Original
pins/licenses/notices and numerical kernels remain unchanged. An added peer
finite-state observation kernel remains unqualified on the CUDA SDK.
[Current mixed-stage scope](../docs/MIXED-MOE.md).

The C17 available/live memory policy and Linux/CUDA adapters independently
reproduce official TensorFold capacity and torch_live arithmetic. Four actual
capacity method bodies and the actual MemoryGate module execute unchanged
only in HOST fixtures; original pins/licenses/notices remain unchanged. 57
focused CTests and 1,920 preserved original capacity/live records pass, with
bounded Linux/parser/query fault controls. Production introduces no Torch/
Python model runtime or numerical CUDA changes. Whole-cohort, fresh GPU/full
algorithm and performance qualification remain open. [Scope](../docs/MEMORY-LIVE.md).

The shared CUDA queue/allocator owner and additive resource constructors are
first-party MIT C17. The underlying default native allocator algorithm remains
attributed to the recorded PyTorch9186a08b2c source/license; no Torch dependency
or Python model executor is introduced. Existing official TensorFold model/
recipe pins, frozen sources/notices and numerical CUDA bodies remain unchanged.
48 HOST CTests and 72 unchanged-original cache/three admission controls qualify
resource ownership; exact allocation layouts, full algorithm and fresh GPU/
performance acceptance remain open. [Contract](../docs/CUDA-MEMORY.md).

The shared C17 cache resource policy independently reproduces original
MultiDecoder growth/shrink/kept-eviction/room-pressure/finish/output clipping.
Eight original methods compile with unchanged bodies/decorators; MemoryGate
loads unchanged, using explicit HOST byte geometry/callback fixtures.12 tests,
447 resource records and6144 gate operations pass three compiler/sanitizer
modes. Official pin17c73e189f5e6a5304cda7ea37f086f9c49b4788, recorded recipe
and upstream licenses/notices remain unchanged. Production is first-party
bounded C17 without Python/Torch; global CUDA/model selection and performance
are not qualified. [Contract/provenance](../docs/CACHE-POLICY.md).

The shared C17 MemoryGate and retired text-slot reset/recycle/rebind are
independent first-party MIT resource ownership implementations. Reference
TensorFold MemoryGate, State.reset and MultiDecoder._shrink execute unchanged
only in explicitly identified HOST metadata/byte-array fixtures; their original
pins/licenses/notices remain preserved. Gate metadata6144 operations and12
reset/shrink controls pass, together with45 focused HOST CTests. No tensor
library or Python model executor is introduced into production. Numerical CUDA
sources and already qualified SDK/model artifacts remain unchanged. New
reusable sources have no fresh GPU/model/performance qualification.
[Scope](../docs/REUSABLE-SLOTS.md), [shared gate](../docs/MEMORY-GATE.md).

The auxiliary-cache correction and generic initialization partitions/per-layer
frontiers are first-party MIT C17 ownership policy. Actual model head presence
selects physically allocated storage even in AR. Original State/KVCache bodies
execute unchanged in explicit HOST byte fixtures; original round/_fill bodies
execute unchanged only to a pre-forward boundary with metadata prompt passes.
No original tensor/GPU/numerical runtime is fabricated or imported for production.
The model/recipe pins, read-only sources/licenses/notices and numerical CUDA
bodies stay unchanged.45 HOST CTests,72 State/KV byte/operation and three round
controls pass;39 auxiliary creation/copy and47 cycle creation faults per mode
retire without leaks. Its fresh source-bound SDK now passes58 ARM64 HOST tests,
recompiles13 first-party MIT C17 units and links the bench. Four archives
change,85 archives and all numerical CUDA members remain identical. The128K
R3 diagnostic matches2102 fields/256 outputs and records13 groups/255 room
checks, reusing unchanged native R2 and rerunning only original. Actual strict
gate125 is preserved for the original warmup's version3 versus native1;
readbacks/waits make timings unusable. Independent full-binary postflight,
whole algorithm and performance qualification remain pending.
[HOST receipt](../docs/benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json).
[Current SDK receipt](../docs/benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-sdk-qualified.json).

The selected dynamic cache/session/admission SDK passes58 ARM64 HOST controls
and compiles13 first-party MIT C17 units with frozen SDK flags. Nine C17
archives change and the new MIT cache-pool archive is added; all numerical
CUDA members and79 whole archives stay SHA-identical. Existing upstream pins,
imports, licenses and notices are retained. New read-only diagnostic observers
check actual cache extents, whole-request/round control and installed original
allocator settings without modifying original arithmetic. Missing trace-header
failure is preserved and corrected by bundling the unchanged diagnostic header.
Fresh128K GPU diagnostics match2090 fields/256 outputs with4436 binary files
independently verified. Actual controller125 preserves13 original/12 native
cache groups and255 original/256 native room checks. Original State allocates
its MTP head cache whenever weights contain that head, even when AR drafting
is off; original round/_fill placement skips the extra native first-decode
check. Original sources/settings remain unchanged. Full allocator/memory-
policy/buffer/bank/transfer/batch/performance acceptance remains open. No production Python/Torch
dependency is added. [Source-bound SDK receipt](../docs/benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json).
[Actual diagnostic and retained failure](../docs/benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json).

The shared C17 whole-request admission capability and dynamic pending-cycle/
session/execution/bench integration are first-party MIT. The new HOST oracle
executes unchanged recipe-patched TensorFold17c73e18 admit/_slot_for/_grow/
_make_room AST method bodies, including their decorators, using metadata-only
slots/state and an always-fitting memory gate. SHA843ef7122094733abbb1c759324e400319cda4dddb6b61ee489630bdb28a4f5b
matches the existing frozen recipe manifest; it is not the pristine upstream
multi.py identity. Imported files, notices and numerical kernels are unchanged.
Three original control comparisons and45 HOST executions pass; no production
Python dependency, full MemoryGate/allocator equivalence or new GPU/performance
qualification follows. [Scope](../docs/CACHE-STORAGE.md#dynamic-session-and-whole-request-admission).

PyTorch native allocator reference is independently fetched at official commit
9186a08b2c12b534aa935ca92e3f94834939c06a, matching the recorded installed Torch
2.13.0a0+9186a08b2c.nv26.07 source identity. Six read-only upstream files and
full LICENSE are retained in `pytorch-9186a08b2c-caching/`, with URLs/byte counts/
SHA256 in source.json. They are not compiled, relabeled or a production Torch
dependency. Independent first-party MIT C17 pool policy follows the default
single-queue request/segment rounding, best-fit/split/coalesce/empty/OOM retry
algorithms. Dynamic CUDA state callbacks and graph selection are also MIT;
attributed numerical kernels and TensorFold frozen files are unchanged.
36 HOST controls qualify byte/metadata/lifetime behavior only; full native
allocator settings/global equivalence and GPU/model/performance remain open.
[Scope](../docs/CACHE-STORAGE.md#dynamic-cuda-state-and-graph-host-checkpoint).

The additive shared C17 ordered cache ownership contract and deferred queue
lifetime fixtures are first-party MIT. Source operation grouping/growth follow
attributed frozen TensorFold17c73e18 State/KVCache. A separate real CUDA byte
diagnostic imports unchanged upstream modules with synthetic attention storage,
logs integer-only lifetimes/native allocator traces and runs no model forward.
Original source remains untouched. Native CUDA model selection and physical
allocator equivalence remain pending. [Exact HOST/original-only CUDA scopes](../docs/CACHE-STORAGE.md#same-queue-retirement-and-original-cuda-storage).

The C17 graph now selects the additive original-profile text prefill entry;
builder/arena/owner changes and fake-runtime controls are first-party MIT.
27 focused HOST executions pass78 selected prefill graph cases and28 failures
per configuration. Existing attributed numerical bodies, frozen imports,
licenses and notices remain intact. New CUDA source now compiles on SM121 and
there is no production Python dependency. A separate fresh C1/128K/KV8 model
comparison passes2090 fields/256 outputs and independently verifies4436 binary
files, source/artifacts and retirement; whole algorithm/performance remains open.
[Receipt](../docs/CACHE-STORAGE.md#original-profile-model-graph-selection).

The C17 actual-cache text prefill block/layer, validation and HOST fixtures are
first-party MIT ownership work. New CUDA scalar-window dispatch reuses the
attributed chunk body and derives a compact/grouped merge from the existing
attributed multi merge. The separate current SDK now compiles16 C17/four
CUDA units with exact original per-target flags and56 source-identical ARM64
HOST controls. R1's incorrect blanket flag guard remains immutable; R2 binds
actual original flags without changing numerical policy. Numerical/model
equivalence now passes in the selected C1/128K/KV8 case. Broader GPU shapes/
faults and whole algorithm/performance remain open.
[SDK receipt](../docs/benchmarks/2026-10-06/read-ahead/qwen-prefill-sdk-qualified.json),
[current model receipt](../docs/benchmarks/2026-10-06/read-ahead/qwen-prefill-model-qualified.json).
Seventeen retained CUDA bodies and five legacy C17 runtimes are unchanged.
The oracle executes frozen original KVCache/State/AttnScratch/qsa_pool/qsa_rows/
attention/attn_block AST bodies unchanged, with shape-only tensors and recorded
QMM/glue/numerical calls. It keeps original 256-row scratch and compares used
prefixes. 33 focused HOST executions and 2,076 original structural comparisons
pass. Existing pins/licenses/notices/imports remain intact; no production
Python dependency or new model/performance claim is introduced.
[Source-bound receipt](../docs/CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

Storage-bound block/deferred-layer descriptors, C17 composition and HOST
fixtures are first-party MIT ownership work, preserving original projection/
attention/gate/deferred HC/MoE order. Eleven attributed CUDA bodies and three
legacy C17 runtime sources remain unchanged.24 focused HOST executions and612
unchanged-original comparisons pass, including90 new enclosing-builder
Step/layer/State/AttnScratch table/views. Existing source pins, imported files,
licenses and notices stay intact; no production Python dependency is introduced.
New CUDA guard/model/prefill and whole performance gates remain open.
[Source-bound receipt](../docs/CACHE-STORAGE.md).

The additive C17 mixed-capacity multi binding, metadata validators and HOST
fixtures are first-party MIT ownership work. New integer CUDA guards dispatch
the existing attributed numerical bodies; eleven retained bodies remain
SHA-identical to6d9544b. Original TensorFold Step/layer/State/AttnScratch AST
bodies execute unchanged with shape-only tensors and recorded DEVICE copies/
calls; unused BF16 scale handles are explicitly normalized to zero.15 focused
HOST executions and522 original comparisons pass. No imported source/license
changes or production Python dependency are introduced. New CUDA guards and
actual model/performance remain unqualified. [Receipt](../docs/CACHE-STORAGE.md).

The QSA actual-storage/fixed-score-stride contract and enqueue wrappers are
first-party MIT ownership work. The existing attributed numerical kernel source
body is SHA-identical to a8fbe3d; frozen TensorFold/MiaAI source and notices are
preserved. The new HOST oracle executes unchanged `KVCache`, `State.__init__`,
`AttnScratch.__init__` and `qsa_rows` AST bodies using shape-only allocation and
explicitly recorded numerical calls.12 focused HOST executions and432 original
shape/launch comparisons pass. No production Python dependency, upstream edit,
CUDA/model selection or numerical/performance acceptance follows.
[Contract and receipt](../docs/CACHE-STORAGE.md).

The generic C17 cache-storage owner and async byte-lifetime fixtures are
independently authored first-party MIT. Ordered cache planes/relocation follow
attributed frozen TensorFold17c73e18 `State.__init__/resize/ensure`, `_rows` and
`KVCache.resized`. The HOST oracle executes those unchanged original AST bodies
against explicit synthetic byte arrays; it does not introduce Torch/NumPy into
production C or change any imported source/license/numerical artifact. Six
focused CTest executions and108 full byte/order/peak comparisons pass. The
CPython3.14 retirement witness is distinct from Python3.12/CUDA allocator
qualification. Real model selection and whole algorithm/performance remain
open. [Provenance and receipt](../docs/CACHE-STORAGE.md).

The fresh mapped-PLE/reserve SDK compiles23 current first-party C17 units,
including the actual bench object. Its68 unchanged archives and retained
numerical members stay SHA-bound; no numerical CUDA unit or upstream source is
changed. The557-file compiled tree includes the frozen original and separately
attributed numerical ports. Build controllers and reserved-capacity observers
are first-party MIT diagnostics. New capture clones preserve every predecessor
assertion and numerical call, changing the physical extent to262151 and adding
source-line/expression diagnostics. A missing private dump-directory failure
is retained separately. CUDA/CUPTI use remains diagnostic-only; no dependency
is installed and no original Python production path is rewritten for the test.
Whole algorithm/memory/batching/performance gates remain separate.
[Source-bound SDK/model integration evidence](../docs/CUDA-QWEN-PATH.md).

The fresh source-bound native/original C1/128K witness now passes2090 complete
fields and numerical launch traces with reserve/score stride matched. Its
entire field/trace manifests remain identical to the preceding qualification.
The original import, allocations, numerical ports and preceding receipts are
preserved; only first-party diagnostics/ownership selection are integrated.
No dependency or upstream numerical source changes in this qualification.
Dynamic cache allocation and full memory/transfer/batch parity remain open.

The shared cache-extent planner and additive reserved state/cycle/graph/
session/execution bindings are independently authored first-party MIT C17.
Their oracle executes unchanged frozen `Geometry.needed`/`Plan.receipt`,
`AttnScratch.__init__` and `State.__init__` bodies with shape-only tensor objects
and explicitly stubbed KV/GDN allocators. Immutable manifests bind all five
consulted upstream files, including original depth constants. No original
production source, numerical archive or Python dependency is changed. The
oracle qualifies physical/index/pool/QSA metadata only; whole allocation,
GPU/model and performance gates remain. [Provenance and receipt](../docs/CACHE-EXTENT.md).

The [shared keyed read-ahead owner](../docs/READ-AHEAD.md), its lifetime tests
and diagnostics are independently authored first-party MIT C17/Python. The
reference diagnostic executes unchanged ReadAhead/_key AST bodies from the
recorded frozen TensorFold17c73e18 plus recipe4c0dea8e source; that attributed
upstream source retains its own licenses/notices. Only synthetic table readers
are substituted. Frozen upstream source, numerical archives and production
dependencies remain unchanged. The new model-wide PLE pipeline, common I/O notice and additive
prompt-window/session/generator binding are independently authored MIT C17.
The forecast diagnostic additionally executes unchanged `multi._read_ahead`
with its external I/O call recorded. Synthetic sparse bytes and fake device
ownership controls qualify HOST behavior only. The new independently authored
MIT C17 shared gather pool follows the original table-level lazy executor
sharing; the original `stage_ple_rows` body also supplies the exact synthetic
pinned-copy oracle. Actual-model GPU/performance, original row grouping/copy
jobs, transfer placement and physical memory remained separate gates at that
checkpoint. The new `src/row_gather.c` byte algorithm and PLE mapped binding
follow frozen attributed `HostTable.gather` per-file ordering, duplicate
preservation and balanced512-derived partitioning, retaining the TensorFold
MIT notice in source and `TensorFold-LICENSE`. Generic FD mapping, checked C17
lifetimes, sized pools and diagnostics are first-party MIT. The new oracle
executes the unchanged original gather AST against explicitly synthetic files,
records its pool submission and compares full bytes and actual C job indices.
No production Python/NumPy dependency is introduced. Upstream files remain
unchanged; whole physical/transfer/batch and actual-model/GPU/performance gates
stay separate. [Qualified scope](../docs/ROW-GATHER.md).

The current-cache model mapping, graph-owned pinned staging/DEVICE table
admission, original-cycle session selection and async lifetime fixtures are
independently authored MIT C17. They reuse the existing attributed generic
row-table packer and multi numerical entries. Frozen upstream source and
qualified numerical artifacts remain unchanged. Stage bindings follow
TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788; no production Python,
copied numerical source or new dependency is introduced. The subsequent
source-bound C1/128K selected-model witness passes2090 complete fields and
observed numerical dispatch. It explicitly reuses native R5 evidence for the
R6 original comparison; broader algorithm/memory/batch/performance gates remain
open. The isolated operator and selected-model receipts retain separate scope.
[Scope and exact candidate receipts](../docs/CUDA-QWEN-MULTI-GRAPH.md).

The source-bound SM121 delta above compiles only C17 composition/ownership
units and leaves all numerical CUDA bodies unchanged. New model observers,
driver-launch trace helper and eager trace controls are independently authored
MIT diagnostics. They use the already installed NVIDIA CUDA/CUPTI SDK in test
binaries only; no SDK source is vendored and no production dependency changes.
Their callbacks record actual thread/stream launches without capture/replay,
stream reassignment or changed numerical calls. Diagnostic times are excluded.
The retained original capture/duplicate-header failures stay unqualified.

The additive multi owner binding, projection/gate composition, deferred HC/MoE
composition and full-layer retained-loan validators/fixtures are independently
authored MIT C17. They call the existing attributed numerical entries without
changing original sources or any qualified numerical archive. Focused HOST
contract/order controls do not extend the preceding source-bound GPU receipt
to the actual model or new whole-layer composition.

The [multi attention candidate](../docs/CUDA-ATTN-MULTI.md) derives table routing
and the four-warp merge mapping from `attn_multi.py`/`attention.py` at
17c73e189f5e6a5304cda7ea37f086f9c49b4788. The affected CUDA files and private
table helper carry `MIT AND Apache-2.0`, retaining the frozen LICENSE/NOTICE
and their preceding MIT numerical ancestry. Checked C17 contracts, composition,
fixtures and tools are independently authored MIT. No original file or
qualified archive is edited. The subsequent same-input GPU qualification links
actual candidate numerical archives into a private C/ctypes facade without
numerical recompilation; Torch/Triton remain diagnostic dependencies. Current
unchanged-original compiler witnesses bind BF16 kWidth2 and KV8 kWidth4 in both
chunk dot operations. The multi arithmetic order is restored accordingly,
retaining the preceding single entry separately. All13 whole-field/replay and
mixed-stream fault/CUDA-tool controls pass; selected-model integration and
whole-path/performance qualification remain open.

The [shared C17 row/cache tables](../docs/ROW-TABLES.md) translate the HOST
table order of `attn_multi.Step` at17c73e189f5e6a5304cda7ea37f086f9c49b4788.
`src/row_tables.c` carries `MIT AND Apache-2.0` and references the unchanged
upstream LICENSE/NOTICE. The generic opaque loan/extent contract, public API,
fixtures and tools are independently authored MIT. The comparator checks the
source pin/hash against the original import manifest and executes the unchanged
class AST, substituting only its upload boundary with HOST NumPy slicing.
No Torch, Triton, CUDA or model arithmetic runs in these HOST controls;
NumPy/Python remain test dependencies. Metadata equality does not implement
MTP/vision or select the multi attention kernels in the actual model executor.

The C17 cycle's convolution submission integration, device-count planning and
private GPU ABI/comparator/controller are independently specified MIT code.
They reuse the unchanged qualified original numerical helper and its existing
MIT/Apache attribution. The comparator runs unchanged upstream `Scratch`,
`Tables`, `block`, `keep` and shift functions; a transparent back observer copies
Y into a separate witness without changing its numerical call. Torch/Triton
stay test-only. A private CUDA runtime host gate replaces the unsuccessful
timed NotReady observer, retaining every original numerical witness. The gate
and deliberate device status rejection are ownership fixtures, excluded from
performance/hardware-fault claims; no production worker is added.

The [GPU window-commit helper](../docs/CUDA-WINDOW-SHIFT.md) translates the
complete `_shift_windows` operation from TensorFold v0.6.1
`qwen4_exp/cuda/forward.py` at17c73e189f5e6a5304cda7ea37f086f9c49b4788.
Its CUDA numerical body carries `MIT AND Apache-2.0`, retaining the unchanged
upstream LICENSE/NOTICE. Checked C17 contracts, wrappers and fixtures are MIT.
The private comparator executes both unchanged original function ASTs and
decorators with Torch/Triton on GPU; its NumPy/Torch dependencies stay entirely
within test tools. No production Python dependency, upstream edit, qualified
library replacement or selected-model integration follows from this helper.

The [C17 CUDA cycle](../docs/CUDA-GDN-CYCLE.md), its bounded planner, event/loan
ownership, two-phase accepted-prefix core and CPU lifecycle simulator are
independently specified first-party MIT code. They reuse the unchanged original-
attributed numerical front/tree/back and table translation with existing
MIT/Apache notices. Real CUDA SDK linking introduces no production dependency
beyond the already optional CUDA backend. The simulator never performs model
arithmetic; no new numerical source or qualified library is altered. Actual
model/GPU cycle integration remains open.

The [shared pending-row owner](../docs/PENDING-ROWS.md) and stable-ID CUDA
metadata boundary are independently specified first-party C17 MIT code. They
call the existing separately attributed original Tables/keep translation,
whose MIT/Apache notices remain unchanged. Their source-bound comparator
executes unchanged original host ASTs/planner at the existing TensorFold pin,
with NumPy only in the test boundary and no Torch/CUDA/model math. There is no
new production dependency, copied numerical source or changed upstream artifact.
Host metadata qualification does not select the owner in the model executor.

The [original GDN multi preparation](../docs/DGX-GDN-MULTI.md) imports the whole
`qwen4_exp/cuda/gdn_io.cu` numerical namespace and translates `gdn_multi.py`
`Tables`/`keep` at17c73e189f5e6a5304cda7ea37f086f9c49b4788. Its numerical CUDA
body and host packing carry `MIT AND Apache-2.0`, preserving the unchanged
upstream LICENSE/NOTICE; checked C17 contracts, wrappers, orchestration and
fixtures are MIT. The source checker reconstructs every original numerical
byte after guard removal. The comparator runs unchanged pinned original host
ASTs using existing NumPy only at the test boundary, with no Torch/CUDA/model
forward. These do not introduce a Python/NumPy production dependency or select
the preparation in the actual model owner. Private SM121 compilation and
ARM64 host fixtures pass. The private complete-original GPU witness tool calls
unchanged `Scratch`, `Tables`, `block` and front/tree/back functions; its only
transparent back observer copies Y to a private witness, restoring the module
binding afterwards. All34 cases match the native C17-composed round through
guards, graph replay and all host/CUDA sanitizers. Both original extension/flag
hashes and every source/library remain bound. Python/Torch are test dependencies
only for this comparison. Actual model ownership/full-model gates remain open.

The [host tree planner](../docs/DGX-TREE-PLAN.md) translates `_order_slots`,
`schedule` and `plan_host` from the unchanged v0.6.1
`src/tensorfold/cuda/kernels/gdn.py` at
17c73e189f5e6a5304cda7ea37f086f9c49b4788. `src/tree_plan.c` carries
`MIT AND Apache-2.0` and retains upstream LICENSE/NOTICE references. Its checked
C17 loan/API additions, original-host-only comparator and runner are MIT.
No upstream source, numerical kernel or qualified artifact is modified, and
the model does not select this unlinked host-metadata preparation.

The [deferred-flow candidate](../docs/DGX-DEFERRED-FLOW.md) independently
implements stage/buffer ownership from TensorFold v0.6.1
`qwen4_exp/cuda/forward.py` (`_pre_moe`, `layer_forward`, `_writeback`, `finish`)
at17c73e189f5e6a5304cda7ea37f086f9c49b4788. New checked C17 orchestration,
contracts/fixtures and a guarded exact-byte CUDA copy are first-party MIT.
Existing numerical ports/imports, pins, MIT/Apache/BSD licenses and notices
remain unchanged. Seven Debug/seven sanitizer CPU fixtures pass; this source
candidate has no fresh GPU/model/performance qualification yet. Its first-party
GPU qualification drivers and source-bound model/performance observers are now
prepared. All16 .158 CPU fixtures in three variants and early host/NVCC compilation
pass, while the complete CUDA build remains active. The unchanged complete
upstream import is the comparator; preparation does not extend prior proofs.
The new raw-evidence collector, local archive verifier and corruption fixtures
are first-party MIT; their replay reads only preceding qualified GPU witnesses.
No upstream source, numerical port, license, model or qualified artifact changes.

The [final HC readout preparation](../docs/DGX-HEAD-READOUT.md) follows the
`finish(logits=False)` behavior in TensorFold v0.6.1 `qwen4_exp/cuda/forward.py`
at17c73e189f5e6a5304cda7ea37f086f9c49b4788. Its additive C17 orchestration,
descriptor checks and CPU fixtures are first-party MIT. It introduces no
numerical kernel or copied upstream source, and leaves every existing upstream
import, license and notice unchanged. The deferred-flow candidate now wires it;
fresh GPU qualification remains open.

The [HC writeback/normalization candidate](../docs/DGX-HC-WRITE-NORM.md)
translates `qwen4_exp/cuda/hc_fused.py` and the private seed1927/modes0..4
check in `hc_check.py`, from TensorFold v0.6.1 at
17c73e189f5e6a5304cda7ea37f086f9c49b4788. Its CUDA operator and C17 private
check carry `MIT AND Apache-2.0` and preserve upstream LICENSE/NOTICE references.
New checked contracts, model-owner wiring and CPU fixtures are first-party MIT.
The unchanged first-party CUDA byte comparator is now a shared static target.
No upstream source is edited. Its frozen source now passes original-device
private byte and host/CUDA sanitizer qualification; full128K model activation
matches all548 observed fields/256 full logits/IDs with6144 write/norm enqueues.
Separate AR controls and complete raw collection/postflight also finish, with
all1802 archive members verified locally. Broader numerical/performance
acceptance remains pending. The unchanged
original check and compiler artifacts are preserved. Two additive, unselected
head API source changes are excluded from the frozen qualification.

The [C17 HC prompt integration](../docs/DGX-HC-PROMPT.md) translates
the private seed2639/original rows17/32 self-check from v0.6.1 `hc_check.py` at
17c73e189f5e6a5304cda7ea37f086f9c49b4788. `src/cuda_hc_selfcheck.c` carries
`MIT AND Apache-2.0`; upstream LICENSE/NOTICE and all prior numerical/RNG notices
remain. First-party C17 contracts, model-owner dispatch/cache/resource ownership,
CUDA byte comparator and CPU fixtures are MIT. It adds no Python/PyTorch model
runtime dependency. First-party GPU qualification/activation observers and
archive/audit tools are MIT. Current integration has actual device preparation
and full128K observed-byte qualification; broader execution conversion and
performance acceptance remain open.

The [HC tiled/fragment loader](../docs/DGX-HC-TILED-LOADER.md) translates the
original modern `qmm.py` tiled-word/group-major parameter layout at
17c73e189f5e6a5304cda7ea37f086f9c49b4788. `src/affine4_tiled.c` therefore carries
`MIT AND Apache-2.0`, with original LICENSE/NOTICE references and first-party
checked C17 ownership attribution. Loader integration/contracts, fixtures and
qualification/collection/audit tools are MIT. All upstream imports/notices stay
unchanged; actual model-layout bytes stay private in local/remote evidence.

The independent [HC prefill upmix candidate](../docs/DGX-PREFILL-UPMIX.md)
translates modern v0.6.1 `hc_upmix.py` at17c73e189f5e6a5304cda7ea37f086f9c49b4788
under its Apache-2.0 license, with numerical staging/MMA helpers from the earlier
MIT import at191188075bca56a7c71074a79375eb4c1cb22e1c. Its CUDA source therefore
uses `MIT AND Apache-2.0` and retains both provenance/notice references. The
checked C17 ABI/contract, first-party fixtures/controllers/collector and archive
verifier are MIT. Complete original source imports, manifests and their own
licenses remain unchanged. The standalone qualification does not activate
the candidate in the model or establish complete conversion/performance.

The [RMS FMA correction](../docs/DGX-HC-NORM.md) likewise preserves the audited
historical MIT engine's final compiler instruction, with existing contributor
notices in native HC files. Modern cubin inspection is corroboration of
observable numerical semantics; its Apache source is not copied or relabelled.
New read-only observers/control/report tools are first-party MIT. Complete
upstream numerical imports remain unchanged and keep all original notices.

The [native HC branch correction](../docs/DGX-HC-BLEND.md) translates the
audited historical MIT engine's actual single BF16 FMA instruction, retaining
its existing contributor notice in `kernels/cuda/hc.cu`. Original v0.6.1
compiler inspection corroborates that contract; no modern Apache source is
copied or relabelled. The independent FP64/BF16 GPU oracle, capture observers
and control tools are first-party MIT. Full source imports remain unchanged;
private raw activations/packed model bytes are not committed artifacts.

The complete v0.6.1 reference in `tensorfold-v061-path/` imports all814 official
files at `17c73e189f5e6a5304cda7ea37f086f9c49b4788`, then applies the sole default
official recipe patch, yielding815 engine files. `tensorfold-v061-recipe/`
contains all 27 recipe files at `4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`.
Manifests preserve original blobs, hashes, patch bytes and application identity.
The engine's Apache-2.0 LICENSE/NOTICE/LICENSES/THIRD_PARTY_NOTICES and prior MIT
notices remain. The recipe keeps its MIT license; its historical statement about
the engine's MIT license does not override v0.6.1's own notices. No first-party
numerical rewrite occurs. [Source and baseline scope](../docs/TENSORFOLD-V061.md).

First-party runtime, tools, tests, ABI and adapter are MIT (`../LICENSE`), with
derived components identified below and their notices preserved. No sibling DS4/CachyOS project sources, recipes,
configs or binaries were imported. Read-only inventory/qualification observations are
historical evidence, not a copied backend. Model files remain external/read-only
under their publisher's terms. A C API wrapper does not relicense its dependencies.

## Actual external dependencies

The shared completed-packet choose_rows consumer additionally preserves
NumPy v2.4.3's I64/F32 stable indirect numeric sorts in C17. Untouched official
source, comparison/descriptor dispatch and BSD-3-Clause license files are
retained in numpy-v243-sampling with URL/bytes/SHA records. The mechanical
generator preserves original run/insertion/gallop/powersort/merge decisions;
preadmitted caller scratch replaces allocator ownership. Generated private
sort/reduction headers retain BSD markers; first-party storage/control is MIT.
No NumPy/Python/C++ production runtime is linked. Local NumPy2.5.3 original
HOST references do not qualify the installed GPU reference provider or libm.
[Contract and source-bound evidence](../docs/CHOOSE-ROWS.md).

The shared C17 sampler derives the keyed uniform/Gumbel, top-k/top-p and prompt
seed rule from TensorFold `engine/exact_sampling.py` at the pin below. Its MIT
notice and original hash are retained in `TensorFold-LICENSE` and
`tensorfold-audit.json`. The separately marked `src/sampling_sum.h` adapts NumPy
v2.4.3's binary64 pairwise reduction and retains its **BSD-3-Clause** notice in
`NumPy-LICENSE`; `numpy-sampling-audit.json` records official source/license
hashes. These selected derivations introduce no NumPy, Python or TensorFold
runtime linkage. The reference-vector generator uses an existing local NumPy
only as an offline fixture tool. First-party C17 ownership/heap/validation and
streaming seed hashing remain MIT. See [sampling](../docs/SAMPLING.md).

The DGX Spark fork separately audits official TensorFold v0.3.6.3
(`191188075bca56a7c71074a79375eb4c1cb22e1c`) and MiaAI-Lab's recipe
(`c506d4c1498a32be7f8f9bd5555a2105caea9c10`) at the owner's explicit request.
These are ignored `.deps/` research checkouts fetched directly from their
official GitHub repositories, not runtime dependencies or code taken from DS4.
[`tensorfold-audit.json`](tensorfold-audit.json) records relevant source hashes,
MIT license identities and the reference's eight-patch digest. The affine32
fragment transformation in `src/affine4.c` is now a selected C17 derivation of
`src/tensorfold/cuda/kernels/qmm.py` at that pin; the original SHA-256 is
`d4ce2f2ae6ed9b9e247a1edfc5dfbada77617c60aa02977d60b47317c0191810`.
[`TensorFold-LICENSE`](TensorFold-LICENSE) preserves its full MIT notice and
copyright. The opt-in `kernels/cuda/qmm_{decode,prefill}.cu` and `qmm_frag.cuh`
now retain selected numerical kernels from that same pin behind first-party C
launchers, with original hashes/notices in the audit. These run in the separate
native GB10 operator qualification; no TensorFold serving, PyTorch or Triton
runtime is linked into LIE. The C Safetensors/index readers, bounded JSON helper,
typed configuration validation and ownership APIs are first-party.
The config field meanings/default seed are informed by the audited `Config.read`;
`tests/fixtures/qwen-mlx-config.json` contains reserialized factual metadata from
the existing read-only snapshot, whose identity is in [the config contract](../docs/QWEN-MLX-CONFIG.md).
Future numerical ports must retain applicable ancestry notices too.
The native token lookup in `kernels/cuda/embedding.cu` follows the affine4
embedding semantics in the pinned family `glue.py`; its contributor MIT notice
is retained. The 128-thread tiling, immutable upstream guard and numeric/ID
failure contract are LIE-owned. `qwen_io_weights.c` uses tensor naming/shape
facts from the same `weights.py`; final C17 HC/head composition follows the
ordering in `forward.py`, reusing already attributed numerical components.
All three original hashes were verified against `tensorfold-audit.json`.
The independent GPU byte/nibble lookup and FP64 test oracle are first-party.
The grouped-expert port additionally derives `src/expert4.c` byte packing from
the pinned `experts.py`, and retains numerical helpers/decode/prefill kernels
from `experts.cuh`, `experts.cu` and `experts_prefill.cu`. The C ABI replaces
ATen launchers and adds bounds and an asynchronous invalid-expert fault guard.
Every original source hash and retained notice is recorded in the audit.
The independent scalar CUDA oracle is first-party test code, not a CPU model
executor or an imported upstream reference implementation.
`kernels/cuda/moe.cu` translates the pinned `cuda/moe.py` BF16 router, stable
top-k and ordered combination to native CUDA. Its original source SHA-256 is
`104d013d9efe2a425e028a48ca212980dfecffda8359fee4640f45b22721c9b0`.
This is numerical derivation, with the MIT notice retained; it does not import
Triton or Python orchestration. `src/cuda_moe*.c` composition/contracts and the
independent GPU scalar checks are first-party C17/CUDA code.
The selected DeltaNet decode/replay, front/back and prefill recurrence kernels
retain the pinned family `gdn.cu`, `gdn_io.cu` and shared `gdn_prefill.cu` ancestry.
The C17 orchestration/validation, direct single-chain window binding and candidate
convolution-tail management are LIE-owned. Numerical kernels keep explicit
rounding order and the upstream no-FMA-contraction setting. See the
[DeltaNet contract and qualification](../docs/CUDA-GDN.md).
The C Qwen DeltaNet weight binding follows tensor naming/order and shape facts
from the audited family `weights.py` and `forward.py`; it uses first-party
bounded stack reads and exact parameter-bit expansion. The C17 projected block
and independent FP64 projection oracle are first-party. Numerical qmm/GDN
kernels keep their previously recorded ancestry.
The native HC arithmetic translates family `glue.py`, with the explicit 32-slice
down policy from family `qmm.py`. Both source hashes are checked against the same
pin. C17 span contracts/composition and scalar GPU test oracles are first-party;
the upstream MIT contributors' notice covers the numerical derivation. See
[HC ownership and qualification](../docs/CUDA-HC.md). The small-row fused readout
remains separate work; this port does not import the TensorFold serving runtime.
The [HC arithmetic-order correction](../docs/DGX-HC-ORDER.md) retains this MIT
source ancestry. It follows the audited original adjacent-four reductions and
floating-point instruction contract; read-only historical/v0.6.1 compiled
artifact identities and source pins are recorded with the qualification.
The new C17 capture client/controller and CUDA reduction helper retain their
first-party MIT markers. No v0.6.1 Apache source is copied or relabelled.
The C HC loader uses tensor naming/shape facts from pinned family `weights.py`
and scale/delta thresholds derived from `reader.py`. Both hashes were verified.
Bounded calibration, conservative reduction-interval ambiguity checks, view
ownership and scale staging are LIE-owned. The exact selected derivation and
retained MIT notice are recorded in `tensorfold-audit.json`.
The C MoE weight binding and linear-layer composition use the same pinned
`weights.py`/`forward.py` tensor and ordering facts. View ownership, cross-stage
span validation, deferred combination, candidate status and fault guards are
first-party. The affine4 loading expansion and its scalar GPU test are also
first-party; experts retain their packed quantized representation. Existing
HC/GDN/MoE numerical kernels retain their recorded TensorFold ancestry.
The native QSA selector derives ordered keys/cut/IDs from the pinned
`attention.py` and the launch threshold/tiled radix path from recipe patch 0004
at `c506d4c1498a32be7f8f9bd5555a2105caea9c10`. Both source hashes are verified in
the audit. [`MiaAI-TensorFold-LICENSE`](MiaAI-TensorFold-LICENSE) preserves the
recipe's complete MIT notices. C17 span ownership, CUDA native reductions/scans,
fault guards and the independent scalar GPU heap oracle are first-party.
The external Vontra model remains under its own Qwen Community License terms;
container/NVIDIA dependencies retain their terms. See
[the extraction audit](../docs/TENSORFOLD-EXTRACTION.md).

| Component | Observed version/pin | License / use |
|---|---|---|
| libuv | 1.52.1 | MIT and component notices; event loop/network lifecycle |
| llhttp | 9.3.1 | MIT; HTTP/1 parser |
| json-c | 0.19 | MIT; JSON serialization/parsing |
| libcurl | 8.21.0 | curl license; monitor and optional upstream image-helper link dependency (images not exposed) |
| Gufo | f783fedb9bea2ec7de941f6da4e02f4a4596b29e | MIT + upstream component notices; opt-in HIP-linked transitional Model/Session adapter; bounded original-weight smoke passed, numerical qualification open |
| ROCm / HIP | 7.2.53211 compiler/runtime observed locally | AMD/upstream component licenses; hipBLAS, hipBLASLt, rocBLAS, hipCUB/rocPRIM; already installed |
| ICU / OpenSSL / PNG / JPEG | selected installed development libraries, CMake/ELF receipts authoritative | their respective upstream licenses; tokenizer/crypto and coupled upstream helpers |

Libraries are already installed system dependencies, not vendored/repackaged.
Build receipts record compiler/pkg-config versions. A distributable package will
need its normal dependency-license audit; this increment installs/publishes none.
Python is a development/test helper, not an inference dependency.

## Gufo source acquisition

Official repository: https://github.com/gufo-org/gufo

`tools/fetch-gufo.py` explicitly fetches only the pinned GitHub API tarball,
verifies SHA256, checks member paths/types and creates a new `.deps` directory.
`gufo-source.json` records the archive and every extracted regular-file hash
(1019 files). Only the two editor symlinks `.claude/skills` and `CLAUDE.md` are
omitted; numerical/build source files are unmodified. No moving `main`, source
from the other agent's checkout, model download or binary redistribution.

Keep `gufo-LICENSE`, `gufo-NOTICE`, `gufo-THIRD_PARTY_NOTICES.md` and, when actually
redistributing Gufo components, their full upstream `licenses/` notices. Those
notices cover the llama.cpp/ggml, DS4, AMD, Qwen template and other ancestry;
Gufo's MIT license does not replace third-party terms. This repository's own
adapter currently uses upstream headers/API; it does not copy/rewrite kernels.
The [backend evolution contract](../docs/BACKEND.md) now permits an explicit
embedded adapter for bootstrap, then requirement-driven refactoring toward an
owned backend. Numerical ports need per-component provenance, retained notices
and tests; none is implemented yet. Keep the pristine reference separate from
instrumented/forked experiments and ports. First-party ownership of orchestration
does not relicense numerical code or make embedded Model/Session a reimplementation.

## Native server tools

`src/chat_tools.c` and `src/tools.c` are first-party C17 protocol code, not copied
from DS4 or Gufo's serving frontend. `adapters/gufo_chat.hpp` translates LIE data
into the existing independently fetched Qwen template API at `f783fedb`; no new
ChatML/tool prompt or numerical implementation is substituted. Upstream template
provenance/notices remain applicable. Pi is an optional external client, using its
standard OpenAI provider and normal JSON configuration; no extension or Pi source
is bundled/modified. Tool-frame tests and CPU/Pi fixtures are not model qualification.

## Archived private Q2 experiment

The owner withdrew this experiment. Active overlays/tools are removed; the
following provenance applies to preserved historical evidence and build artifacts,
not to current source or runtime support. See [the new plan](../docs/REPLAN.md).

`adapters/gufo-q2/host-edits.json` contains first-party, exact hash-guarded edits
against six existing Gufo files, materialized only in a fresh private build source
tree. The source copier retains all upstream files/licenses/notices. This modifies
storage/configuration/binding and adds an explicit device-upload refusal; it does
not import or reimplement the GPU kernels/model forward. Pristine `.deps` and the
original archives stay unchanged. The variant is not accepted by the production
link checker; [Q2 host scope](../docs/Q2-COMPATIBILITY.md) is not GPU support.

Official `Qwen/Qwen3.8-Flash-Next` configuration at
`de4b8e4d43b917e7706784d8bb445c9af86a3540` and its **Qwen Community License 1.0**
were independently fetched into ignored evidence to resolve missing mRoPE section
metadata. Only architectural parameter facts are used, not model-forward code.
The assets retain their separate license (including commercial-service conditions);
MIT runtime code does not relicense model/configuration assets or authorize release.
No model values were fetched, converted or redistributed.

The subsequent [Q2 HIP candidate](../docs/Q2-HIP.md) adds a separately hashed
eight-file overlay and three first-party boundary files. It instantiates the
licensed Gufo/llama.cpp MMQ IQ2/Q2 helpers, with scoped IQ2 fractional-eighth and
Q2 MMA FP32-product corrections documented in [extended evidence](../docs/Q2-EXTENDED.md).
The test codebook generator retains the pinned MMQ table's MIT attribution.
Other first-party work
covers routing, reserved workspace, source geometry and zero-safe quantization
specializations. No sibling code/artifact or independent antirez numeric code
was imported. The helpers and their notices retain upstream provenance. This is
not a standalone C17 model engine. The corrected candidate passes 24 extended
and 64 original operator controls, with the reported manifest metadata erratum;
these do not establish full-format or model qualification.

## Private Qwen-only build scope

`cmake/gufo-runtime` is a LIE-owned build recipe over the unchanged upstream
source, using the original `qwen38_flash_next` target and its numerical compile
flags/dialects/wave-size settings. Selected core/tokenizer/template/sampling and
coupled HIP/vision helper units complete its link closure. CPU model-forward
reference targets are not built or linked. No source/kernel is patched or copied.

This is not the complete upstream release build: that configure failed on a
missing rocWMMA dependency (`gufo-host-r1`). The selected Qwen units do not use
rocWMMA, so the subset requires their actual dependencies, not a fabricated
include path. The first subset link exposed missing upstream argmax/sample and
curl dependencies (`t0-linked-r1`); these were added properly in a new build.
Historical archives/receipts remain intact. No package/dependency was installed.

`tools/build-gufo.py` uses private HOME/cache/temp, serial local compilation and
source verification before/after. `tools/check-gufo-build.py` verifies source,
archive identities, cache and subset recipe before explicit linking. Link/smoke
receipts record ELF dependencies; these are not numerical or target-runtime
qualification. A distributable package still needs its complete license/DSO audit.

The first attempted codeload URL did not match the recorded GitHub API tarball
hash and was rejected without extraction. The exact API URL then matched the
expected archive. That refusal was not worked around by relaxing the hash.

## Research only — no code imports or assumed compatible checkpoints

- DS4: inherited stable reference `c05cd8e2bd35047196d95709f89d0ea2aff96df2`;
  modified port numerical baseline `982bffea86fd5568759a420c4808c5b2123161c8`.
  Cache/session/conversation lessons; the DS4 agent owns integration there.
  For the [antirez model format gate](../docs/ANTIREZ-BENCHMARKS.md), LICENSE,
  `ds4.c` and `ds4.h` at c05cd8e2 were independently retrieved from official
  `raw.githubusercontent.com/antirez/ds4/` into ignored local evidence, with URL,
  HTTP status and SHA256 receipts. Only storage facts (MXFP4 id 39, 32 elements /
  17 bytes) were used in the inspector; no numerical code/decoder or build recipe
  is imported into LIE. Upstream MIT authors/notices remain with the sources.
- vLLM README inspected at `72e7874fa669617fd20c716e08cb486032f542c1`:
  continuous batching/chunked prefill/prefix cache are design references. Paged
  attention alone is not a serialization solution for recurrent Qwen state.
- llama.cpp server docs at `8df332de1b7d036952631ef9d0a25d8aa60aeea3`:
  GGUF/API/slot save-restore and batch-dependent numerical caveats. No generic
  model-format support is claimed by LIE yet.
- TensorFold README at `9cd52ab4daba68ddd09be89be8f23ad43175e821`:
  Flash Next has model/backend-specific MLX/CUDA paths and constraints. Shared
  CUDA rounds are explicitly enabled for selected families/rank counts; MLX
  spill/checkpoint flags are not implemented on CUDA. MLX affine/NVFP4/EXL3
  checkpoints in that table are NOT the local GGUF and will not be substituted.
  No TensorFold backend was built, imported or benchmarked here.

Documentation-level inspection is not a verified capability or speed result.
Revisit the actual model/backend code before integrating any technique, and
measure combined behavior rather than adding published gains.

Actuator v3 JSON is checked against the official Spring REST documentation.
Micrometer timer semantics were checked against source documentation at
`e5969e02c215be6b3b92887e38e5faee5d007964`. Live URLs and fetch hashes are in the
local evidence manifest. Prometheus web docs returned 403 and an initial source
path returned 404; the official format was then retrieved/read from
`prometheus/docs` at `d55526977b8a6355482c14db9474e43083275cf0`, path
`docs/instrumenting/exposition_formats.md`. Those failed fetches remain recorded.
The implemented export subset has independent CPU parser checks. promtool was
absent: its official validation remains an explicit additional gate, not PASS.

The reactive-inference candidate adds a first-party C17 readiness/credit
dispatcher and a small C++ binding to the pinned public `Session::DecodeBatch`.
No upstream numerical source/archive or model was modified or imported from
DS4. Native batch execution and its internal recovery remain delegated to
Gufo at the recorded pin; this is not an owned numerical reimplementation.


The shared `lie_core` extraction, bounded normalized-input copier, token witnesses
and direct core benchmark are first-party C17 under MIT. UTF-8 code is moved from
LIE's existing parser; no external implementation is imported. The provider ABI,
Gufo adapter, numerical source pin and model files are unchanged. json-c/OpenSSL
remain benchmark/protocol dependencies, not dependencies of the headless core.


## Explicit component-state access variant

`adapters/gufo-state/access-edits.json` records three exact friend declarations in
two official `f783fedb` headers. `tools/gufo_state_source.py` validates the pristine
1019-file inventory, materializes a separate copy and derives the variant hashes.
`build-gufo.py LABEL --qwen-only --state-access` rebuilds all selected archives;
`check-gufo-build.py ... --state-access` checks the edit/source/archive/recipe
identities. Pristine builds reject variant receipts without the explicit option.
No Q2 patch, sibling project source, numerical edit or opaque snapshot serializer
is imported. Original Gufo files retain their upstream licenses/notices.

`src/state.c`, `src/prefix_cache.c`, `src/models/qwen_flash_state.c` and the narrow
`adapters/gufo-state/access.hpp` binding are first-party MIT. The state component
coverage and geometry were audited against the pinned Qwen engine/executor fields
and snapshot implementation; the representation and cache policy are C17-owned.
HIP field transfers remain platform-specific and active forward execution remains
delegated. This variant is not the pristine upstream source/build. The RAM default
requires an explicitly state-capable composition; pristine baselines use RAM off.

The fixed C17 I/O pool (`src/io.c`, `include/lie/io_batch.h`) and optional affine
sparse-gather dispatch implement LIE-owned lifetimes and bounds. Their read
parallelism policy is informed by MiaAI recipe patch 0003 at
`c506d4c1498a32be7f8f9bd5555a2105caea9c10` (native SSD reader with a persistent
pool); `MiaAI-TensorFold-LICENSE` retains the MIT notices. LIE does not import
PyTorch extensions, a process-lifetime pool singleton or upstream thread handles.

The complete v0.6.1 reactive adapter (`lie_tensorfold_reactive.py`) is first-party
MIT and wraps the unchanged pinned upstream scheduler/numerical methods. It
uses the MIT C17 `src/flow.c` and `src/round.c` through a shared-library bridge;
public C contracts contain no upstream/Python types. Original numerical source
files, the Apache2 engine notices and official MIT recipe patch remain unchanged.
This is numerical delegation with C-owned demand/output, not an autonomous
C17 forward or an upstream source relicensing.

## Installed PyTorch private HC generator translation

`src/cuda_hc_check_rng_contract.c` and `kernels/cuda/hc_check_rng.cu` preserve
the installed PyTorch CUDA Philox launch/counter mapping and normal/integer
transforms used by the original HC private self-check. This is selected source
translation with first-party checked C17 contracts, not a PyTorch runtime
dependency or model-forward delegation. CUDA SDK curand remains an external
header dependency; its source is not redistributed here.

The installed package is2.13.0a0+9186a08b2c.nv26.7.59513937 and reports no git
commit. `DistributionTemplates.h` SHA-256 is
d554022b6e8b61880ca02c7b572d86ef266a649ca044c661384b89bc59bc9c78;
`TransformationHelper.h` SHA-256 is
8eff8a994ada7b28c0f0ed8c6564d232160de78b211ba49e49145bc586259260.
The actual installed BSD3 copyrights/conditions are retained verbatim in
`PyTorch-HC-RNG-LICENSE` (SHA-256
bd018feef8825e88181c84eb7e3aa4eafb8f08a20d9fd6ef948569610c4a3e43).
Original GPU tiled/fragment packing derives from the complete Apache2 engine's
qwen4_exp/cuda/qmm.py and cuda/kernels/qmm.py at17c73e189f5e6a5304cda7ea37f086f9c49b4788;
its LICENSE/NOTICE remain intact. New C ABI and fixtures are MIT; translated
files retain the applicable combined SPDX markers. See the
[header/byte provenance and qualification](../docs/DGX-HC-CHECK-RNG.md).


## Official PyTorch candidate/reduction source reference

`pytorch-9186a08b2c-candidates/` contains untouched official upstream files
independently fetched from `pytorch/pytorch` at
`9186a08b2c12b534aa935ca92e3f94834939c06a`, the recorded original runtime's
base commit. `source.json` records each raw URL, byte count and SHA-256. The
verbatim BSD3 `LICENSE` matches the retained installed HC RNG package notice.
These are source references, not a bundled PyTorch runtime or proof that the
NVIDIA vendor's installed kernels have identical source/binary behavior.

`src/cuda_row_reduce_contract.c` and `kernels/cuda/row_reduce.cu/.cuh` translate
selected original float32 geometry/reductions under combined MIT/BSD3 markers.
The public ABI, C17 dispatcher and fixtures are first-party MIT. The HOST checker
extracts unchanged original `ReduceConfig`, selector and TensorIterator
coalescing methods into an attributed inert fixture; no CPU model forward occurs.
No ATen runtime, opaque tensor state or project source from another workspace is
imported. GPU compilation/math and original top-k/packet integration remain
separate gates; [scope and qualification](../docs/CUDA-ROW-REDUCE.md).


`cuda_topk.h` and its C17 dispatcher expose an independent checked top-k
component. `src/cuda_topk_contract.c` translates original NVIDIA shape/resource
selectors; `kernels/cuda/topk.cu` binds only raw spans and SDK/CUB primitives.
`topk_pinned.cuh/.json` are reproducibly extracted from 27 original definitions
by `extract-pytorch-topk.py`, preserving numerical bodies and adding uniform
U32 kernel guards. These translated/extracted files retain combined MIT/BSD3
markers and the referenced original notice. The generated private tensor-layout
facade imports no runtime tensor/model ownership; production does not link ATen.
Official CUB wrapper, ceil/collapse helpers and assertion headers are additional
untouched source references at the same pin, with recorded hashes. CUB remains
an external SDK dependency; its code is not redistributed. HOST source/geometry
checks do not qualify CUDA compilation, NVIDIA-vendor equivalence, GPU selection
or performance. [Top-k scope and receipt](../docs/CUDA-TOPK.md).
