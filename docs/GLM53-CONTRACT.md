<!-- SPDX-License-Identifier: MIT -->
# GLM5.3 C17 model admission and state contract

`LIE_GLM53_Q2_HALF_OUTPUT` is a default-OFF sparse PREFILL representation
variant. The original inverse-scaled Q2 down result is rounded to F16 in
the existing `GB_EXPERT` allocation; the immediate combiner widens it
before the original ordered eight-slot F32 sum and shared contribution.
The option changes only this producer/consumer pair, keeps the full buffer
extent validation and does not change the 44-buffer plan, persistent state,
public ABI, metrics, decode, cancellation or completion rules. Original
weights and IQ2 expert arithmetic are untouched. The new F16 boundary
requires original-model numerical and quality qualification for a release
default. The explicit Kyojin performance composition selects it after a
+1.291% matched 16K prefill screen, while the generic default stays OFF.
[Source and measured scope](GLM53-Q2-HALF-OUTPUT.md).

`LIE_GLM53_PV_PACKED_PROBS` is a default-OFF sparse PREFILL numerical
variant. It changes only paired F16 probability stores in the existing PV
kernel; score rows, maximum/denominator, selected IDs, WMMA order, F32
output and C17 phase/fault publication stay the same. It is exclusive with
the PV-denominator experiment. No allocation, 44-buffer plan, persistent
state, ABI, metric or decode change is introduced. GPU numerical and model
qualification are deferred to the final grouped gate.
[Source and static limits](GLM53-PV-PACKED-PROBS.md).

`LIE_GLM53_ROUTER_MATRIX` is a separate default-OFF PREFILL>=32 candidate
requiring explicit batch prefill. C17 admits only original F32
FFN_GATE_INP/K4096/M288, while smaller PREFILL tails and DECODE retain the
existing direct route. The private wrapper checks complete extents, owners,
16-byte F32 weight/input alignment, writable output and all output/input/
active-route-map aliases before launch. The HIP kernel uses transient
block-local three-term BF16 decomposition and compensated F32 partials;
original weights are immutable. There is no new persistent buffer, 44-buffer
plan change, model/state format, public ABI, metric or publication rule.
Existing FIFO completion and drain/poison semantics apply. Component
thresholds pass, but first original-model output difference at token22 and
the BF16 residual range keep model quality and full-F32 equivalence open.
[Implementation, matched model result and evidence](GLM53-ROUTER-MATRIX.md).

`LIE_GLM53_BF16_MATRIX` is a separate default-OFF PREFILL32..2048 candidate.
C17 binds original BF16 rank2 roles; the owned GPU wrapper checks complete
extents, ownership, input16/output4-byte alignment and writable output.
Output must not overlap either input; all three exclude the active route
map before launching. Transient
three-term activation decomposition and compensated128-column WMMA partials
use block-local storage only. No public ABI, metrics, persistent state,
44-buffer plan, allocation or snapshot contract changes. DECODE and small
PREFILL tails keep their previous dispatch, including one-token PREFILL.
Existing FIFO completion, cancellation and drain/poison rules apply. GPU
operator tolerances pass for the recorded cases; full-model output differs
and entire-F32-domain or quality equivalence is not claimed.
[Implementation and exact evidence](GLM53-BF16-MATRIX.md).

`LIE_GLM53_KYOJIN_KDA` is a separate default-OFF arithmetic experiment. C17
selects chunk64 KDA only for PREFILL512..2048 and validates the bounded plan
against retired GB_EXPERT. At2048 it reuses239,337,472 bytes without a new
buffer, hidden allocation, persistent format, public ABI or metric field.
The wrapper validates all15 views and workspace/active-map non-overlap before
mutation. Original projections are immutable; convolution history and original
F32 [head,value,key] state are published in FIFO order. DECODE and short tails
keep their entries. Failure drains and poisons before any partial public
frontier/output is exposed. Release/native sanitizers cover dispatch, workspace
and cancellation; GPU aligned continuations are byte-exact to the candidate.
BF16 recurrence diverges from original F32 and independent FP64 tolerance;
the original model diverges after12 output IDs. No quality acceptance follows.
[Full contract, measured scope and failure evidence](GLM53-KDA-CHUNK.md).

The opt-in graph selects the private mHC vector specialization only for
explicit DECODE and HC_ATTN_FN/HC_FFN_FN roles, rank2/BF16/16384x24/bank0.
One-token PREFILL stays on the batch route. Original F32 activations and
lane FMA/reduction order are preserved; no scratch, buffer slot, persistent
state, public ABI or metric field changes. Complete ownership/range/alias
checks precede launch. Both mHC failure branches drain and poison without
publishing partial output or frontier. Focused Release/native sanitizer
tests pass; the original16K model sequence preserves all128 parent IDs.
[Qualification scope and measurement](GLM53-HC-DECODE.md).

The opt-in PREFILL graph now separately selects latent WMMA when tokens are
17..2048 and the complete visible prefix exceeds2048. C17 bounds the64-query
F16 query/score/statistics slice to38,830,080 bytes in retired GB_EXPERT. Existing44-buffer
extents cover it; persistent state, public ABI and metrics remain unchanged.
The compound16-view validation precedes every state write; the direct five-view
entry validates ownership/extents/alignment/aliases/map overlap. Both consume
original causal2051-slot IDs and token-major F16 latent512, preserving original
pool/tail state. Short PREFILL and single-token DECODE retain their entries.
Four focused native/sanitizer tests and four new GPU cases pass, including
split output, coupled state/selection and injected sparse-chunk failure.
Changed half-query/probability arithmetic remains subject to original-model
quality and cross-phase acceptance. Query packing preserves the same half
rounding as the earlier in-QK conversion; its two original16K runs keep all128
parent greedy IDs, without qualifying full logits/state.
[Exact contract and scope](GLM53-LATENT-QUERY-PACK.md).

The original-model16K diagnostic verifies eight complete2048 prefill calls,
with dense attention on the first and sparse WMMA on the seven later calls.
No sparse-prefill or dense-MHA kernel appears in DECODE. This establishes
actual phase dispatch for that sequence, not quality or performance neutrality:
the output first changes at index19 and observed decode time increases.
Public ABI, state format and metric semantics remain unchanged.

The opt-in PREFILL graph now dispatches dense MHA only for 17..2048 tokens
whose complete visible prefix is at most 2048. C17 validates original Q8
K_B/V_B ranks and dimensions. The private wrapper validates all 20 buffers
before latent/pool/tail mutation, including full extents, ownership, alignment,
aliases, mutable roles and active expert-map overlap. Temporary F16 K/V views
reuse GB_Q_LOW/GB_ATTENDED; transient weights and projection output reuse
GB_EXPERT. The 44-buffer count and canonical chunk2048 extents stay unchanged;
smaller chunks can require larger existing buffers to cover a saved prefix.
No persistent cache, hidden allocation, public ABI or metric field is added.
FIFO completion, failure drain/poison and public publication remain intact.
Short/sparse/decode entries retain their previous behavior. Four focused host
and sanitizer tests and four actual GPU operator cases pass; reassociated
MLA/F16 arithmetic and token105 model drift leave quality acceptance open.
[Exact resource policy, precision and evidence](GLM53-DENSE-MHA.md).

The opt-in PREFILL graph now dispatches rank-two Q8 through a bounded C17
dense plan: M >= 2048 and K <= 2560 select F16 WMMA; other admitted shapes
select tiled I8 WMMA. This includes K128 and one-token prefill tails. Matching
pairs share prepared input within the existing FIFO scope. Private wrappers
validate complete groups, owners, extents, alignment, aliases and active-map
overlap before mutation. The 44-buffer session structure, persistent state,
publication contract, public ABI and runtime metrics are unchanged; scratch
accounting includes both formats and 16-token I8 padding. Original Q8 weights
stay fixed, but activation arithmetic changes. Five native/sanitizer checks
and eight new GPU cases pass; full-model quality remains open after token18
output divergence. [Exact implementation and evidence](GLM53-DENSE-Q8.md).

The opt-in optimized DECODE phase now composes the original score kernel with
the existing one-query parallel selection plan. It validates all five buffer
owners/extents/alignments and output aliases before mutation, keeps FIFO scope
draining and public failure semantics, and adds no allocation, persistent
layout, public ABI or metric field. Original scalar controls and PREFILL remain.
New GPU full-byte/guard/refusal comparisons pass14 cases; focused native
graph/lifetime and sanitizer2/2 cover phase dispatch and admitted-selector
failure. A complete2048→128 model run has identical IDs to the retained
optimized control. Earlier independent quality/state/long-context gates remain.
[Decode selection contract and measured scope](GLM53-DECODE-INDEX.md).

The native projection fixture additionally resolves each view's absolute offset
against the captured catalog, independently of the production binder. All810
projection roles and phase-specific private entries are checked, with causal
indexer activation only beyond2048 and a final-token-only vocabulary head.
Six equal-shape role/layer swaps exercise atomic draining/poison/public-output
refusal. Candidate/default and native sanitizer2/2 pass. This changes only mocks;
public ABI/state/metrics, production numerical graph and resources are unchanged.
[Projection invocation coverage and remaining GPU gates](GLM53-PROJECTION-COVERAGE.md).

The private vector group now refuses any input/scratch/output/weight range
overlapping a live expert map before mutation, including late descriptors.
Disjoint/adjacent FIFO work is allowed, and retirement permits later reuse.
The exact host wrapper's old regression fails; focused native sanitizer320
checks pass after correction. C17/public state/resources/metrics and numerical
equations are unchanged. This proves host range validation, not HIP retirement.
[Expert-map lifetime validation](GLM53-VECTOR-MAP-LIFETIME.md).

The opt-in batch composition now also owns device-routed decode slot scheduling.
Its original Qwen IQ2/Q2 vector bodies and Q8_1 encoding remain selected;
gate/up share one packed input, down uses eight distinct inputs, and the original
clamp/ordered epilogues remain. C17 requires actual rank3/type/shape bindings.
Fifteen private GPU buffers are validated before mutation; a sanitized device
ID copy protects bank reads while a sticky fault spans the token.
The existing44-buffer layout and public ABI are unchanged. No route D2H occurs
inside the candidate decode graph; one fault read follows completed scope drain.
Owned staging, finite logits, payload identity and cancellation guard public
output/frontier. Failure drains and poisons without caller-output mutation.
Candidate/default and native sanitizer2/2 pass; these host controls establish
no actual GPU outputs, state, quality or performance.
Whole-suffix prefill now also performs its final acquire cancellation check
after finite logits and payload identity validation, immediately before public
logits/frontier publication. A cancellation observed there drains/poisons and
retains all caller bytes and public position. This is the final observation
point; completion may win over a cancellation arriving after that check.
Four native final-boundary cases cover concurrent cancellation and identity
failure in decode and2048/2048/3 prefill. The old prefill case fails before the
fix; focused candidate/default and native sanitizers2/2 pass after it.
[Exact regression and publication evidence](../config/glm53-publication-qualification.json).
The same graph fixture now preserves state references between whole public
calls. Its mixed prefill/decode sequence checks all34 KDA recurrent/convolution
and11 DSA latent/pool/tail handles, including one-token prefill across2048 and
pool4 continuity. All101 mock handles are distinct and remain unchanged;
committed/visible positions and context-full refusals are verified.
Focused candidate/default and native sanitizer1/1 pass. These host invocations
prove no numerical state bytes, GPU address disjointness or model quality.
[Shared-frontier host coverage](../config/glm53-phase-state-qualification.json).
The existing numerical fixture now prepares seven dedicated decode comparisons:
full original vector intermediates/packing/ordered outputs, invalid IDs and
sticky faults, and refusal before mutable writes. The active-map test requires
the MMQ candidate build. All cases are compiled and unrun; older host/native
results are hash-verified and reused without replay.
[Decode contract and unqualified component gate](GLM53-DECODE-EXPERTS.md).

The new default-OFF layer-wise prefill composition is described in
[GLM53-BATCH-PREFILL](GLM53-BATCH-PREFILL.md). It owns43 bounded reusable device
buffers at its initial7f733d47 checkpoint and publishes position/logits only
after the whole suffix completes. Prepared-map reuse now separates maps from
packed activations in44 buffers, with scoped owner/epoch tickets. End/replacement/
scope completion invalidates tickets; CPU guards are host-qualified, actual
GPU retirement remains unqualified. The planned total bytes are unchanged.
Q8_0 DSA head projections now use checked C17 plans and selected Qwen MMQ
channel strides directly over [token,64,K/M], without transposition or another
allocation. The K256 quantizer input pads to512 to respect the original
channel grid spacing; padding activations are zero and the original quantizer
writes their packed fields. Code bytes for zero-maximum inputs are not assumed
portable; the prepared comparison checks scale0 and all logical input blocks.
Scalar control projections remain separate. Candidate DECODE now instead uses
the already-selected Qwen one-row Q8 vector at exact256/512 and512/256/64-head
bindings. Its original vector Q8_1 packer needs no MMQ K-padding. Existing
scratch holds64 packed rows and64 identity IDs; complete scope/owner/extent/
alignment/alias checks precede writes, with no live prepared-map ticket allowed.
The44-buffer/resource plan and public ABI are unchanged. This extends activation
packing into the candidate head decode and requires independent quality.
Host/native phase and admitted-head-failure controls pass; eight actual-shape
GPU comparisons are prepared/compiled and unrun.
[Decode head contract and remaining gates](GLM53-DECODE-HEADS.md).
Host layout/lifetime checks pass;
actual GPU head arithmetic and quality remain unqualified.
All private MMQ outputs require natural F32 alignment before launch, including
every descriptor of a group. Dense/group/head comparisons are prepared in the
existing numerical GPU fixture; maps have independent CPU enumeration, while
sampled FP64 matrix dots explicitly condition on actual packed activation bytes.
They qualify no independent quantizer, whole-model state or quality by agreement.
The BF16 batch projection covers original mHC and DSA indexer matrices with
F32 activations and four-token weight reuse; per-lane FMA/reduction order
remains the original. Fused mHC pre publishes24 coefficients and collapsed
rows from a shared20-pass split body; RMS remains separate. Expansion uses
aligned float4 loads/stores with ordered original component sums. Six-buffer
extent/owner/alignment/alias validation precedes fused output mutation.
No resource/state bytes change. Source/control and host checks are recorded;
the prepared original-body GPU comparison and full quality remain unqualified.
The private prefill selector now has a C17 causal extent/strategy plan through
1048576 context capacity and2048 suffix tokens, without extra global scratch.
It adapts Gufo signed score/index keys and bounded partial radix top512; output
remains score-descending, expanded in pool4 order with the original tail.
Scores are still marked -Inf for selected finite pools. Non-finite query rows
retain the original strict-comparison scalar behavior, including repeated IDs.
The original scalar decode/scoring/attention source is unchanged.
The index selector now resolves its launch strategy in the C17 plan before
the HIP launcher reads it. The plan records F32 score input, I32 selected-ID
output, requested override, selected variant, launch width and selection
reason. A radix override cannot cover fewer pools than the causal frontier.
Preview rejects the destructive scalar path above 2048 visible tokens; the
short scalar identity branch remains valid. The tiled WMMA scorer may retain
the full-batch radix strategy across its smaller tiles. This is one operator's
dispatch contract, not a GGUF tensor-type binder or a GPU launch witness.
The admitted catalog already validates each GLM weight role's exact GGUF type
and dimensions. At session open, the C17 matrix planner now resolves the
ordinary projection route for each present matrix role and for both phases.
It records actual GGUF storage type, dimensions, selected Qwen or generic
variant and the fallback reason. Expert bank is supplied at launch; it is not
baked into the cached template. Paired projections combine those plans only
when both types are supported and their input widths match. The grouped KDA
Q/K/V decode plan uses the original Q4_K/Q4_K/Q8_0 types and exact 4096x8192
shapes. The same planner now selects existing mHC and KDA low-rank decode
projections when their exact admitted types and shapes match; expert bank
validation remains at launch. Other numerical routes still need this resolver
boundary. Host fixtures do not qualify model output or speed.
The matrix catalog builder consumes admitted role tensors and a compiled
profile once, then returns separate immutable prefill/decode plans. The session
uses that catalog; a future provider/core snapshot can call the same builder
without copying its applicability rules. This does not itself publish a plan
identity to clients or prove an actual GPU launch.
All15 batched DSA buffers now require natural F16/BF16/F32/int32 alignment
before any latent/pool/tail mutation. Completed pool groups consume the original
prefix tail before its final publication; row3 remains untouched. Each query
uses only its own position+token+1 frontier. CPU address/state-assignment checks
pass; the existing GPU fixture's full whole/split/original cache/tail/output
comparisons and future-row perturbations are compiled and unrun. No state
layout/resource bytes or numerical kernel body changes in this slice.
[Exact source and host-only scope](../config/glm53-dsa-state-qualification.json).
The later paired-head prefill attention reuses each F16 latent load over two
independent F32 query heads. Their original dot,256-lane maximum/denominator
trees and selected-slot output association stay explicit. Only prefill launch
geometry changes64 CTAs→32 paired CTAs; decode/control is unchanged.
No persistent/allocation/ABI bytes change. Per-CTA LDS9232→18464 and registers
15→17 VGPR/36→52 SGPR are isolated offline compiler observations, with zero
private bytes; they prove no GPU occupancy, fit or speedup. Mixed non-finite
head pairs extend the compiled, unrun full-state fixture to14 cases.
[Paired source and acceptance boundary](../config/glm53-attention-pairs-qualification.json).
The later prefill score candidate uses eight waves to share one original F16
pooled key. Each head preserves the128-term descending sum tree through a
32-lane mapping, with contraction disabled only where LDS previously rounded
products. Ascending32-head weighted accumulation retains contraction.
Each query still observes position+token+1; dense/future score cells are untouched.
Original scalar/decode scoring, selection, pool/tail, C17 graph/state/ABI and
global workspace are unchanged. Compiler LDS512→640, VGPR9→18, SGPR22→52,
private0/wave32 and source barriers288→2 qualify no GPU parity or speed.
The full-state fixture prepares15 unrun cases, including non-finite index data.
[Exact scope and retained controls](../config/glm53-index-scores-qualification.json).
Host geometry/bounds8/8 and native sanitizers pass; original-body GPU selection,
arithmetic/state/quality and performance are still unqualified.
The remaining Q8_0 KDA F_B/G_B128→8192 and F32 router4096→288 now use
four-token weight reuse in PREFILL with the original F32 lane+32 FMA and descending
warp reduction. C17 validates exact role/type/rank/shape before this dispatch;
all other unknown direct roles are refused, without a scalar matrix fallback.
The private numerical wrapper checks type/geometry/extent/owner/alignment/
aliases and map lifetimes before launch. No weight/activation conversion or
new allocation is introduced. Two host graph failure injections establish
drain/poison/no-publication control only. Original-body GPU arrays remain
unrun; no new performance or no-degradation claim follows.
Candidate DECODE now separately binds original F_B/G_B rank2 Q8[128,8192] to
the selected one-row Qwen vector. Original quantization handles four32-value
blocks without padding; only Q8 gets the exact K128 host-width exception.
Scratch/output natural4-byte alignment and late descriptor format checks
precede mutation. Existing scratch needs148 bytes; no state/resource/public ABI
change. PREFILL and older controls keep their paths. Independent activation/
state/model quality and complete-graph performance remain unqualified; four
actual-shape operator cases compile and remain unrun under the owner hold.
[Low-rank decode contract and evidence](GLM53-DECODE-LOWRANK.md).
session_bytes retains its persistent-state estimate; deferred_workspace_bytes
reports the batch workspace reserved at sequence creation. Host staging,
registration and HIP overhead remain separate. Planning/host gates establish
neither actual memory fit nor numerical/state correctness or performance.
With the default-OFF `LIE_GLM53_INDEX_SCORE_TILE512` experiment, the C17
workspace planner reserves at most 512 capacity-stride score rows for sparse
chunks above 512 queries when capacity is at least 128K. The C17 tile plan
retains the original full-chunk selector policy and selected-ID extent; HIP
reuses the score allocation in stream order. No public ABI, persistent state,
metric definition or numerical device body changes. GPU equality, lifetime
and long-context fit are still qualification gates.
The same default-OFF tiling can now use the existing F32 scalar index scorer
without WMMA. It rebases the original query and head-weight views, uses the
unchanged capacity stride and whole-chunk selector strategy, then writes each
tile's selected IDs into its full-chunk slot. WMMA tiling still requires the
bounded refinement option. No public ABI or metric definition changes;
scalar tiled output equality and long-context rate remain GPU gates.

This is the first implemented integration slice, qualified on .157 on2026-10-07.
It provides a reusable C17 static library and an inspection executable. There is
no forward in this catalog-only library. The separate opt-in C17 session now
executes the full GLM GPU graph and generates a correct first response on .155.
HTTP provider and prefix transfer remain open; see [first-generation integration](GLM53-FIRST-GENERATION.md).

## Build and qualification

```sh
cmake -S cmake/glm53 -B .deps/glm53-build -DCMAKE_BUILD_TYPE=Debug
cmake --build .deps/glm53-build -j2
```

On the coordinated .157 CPU window, run focused CTest on this build and another
configured with `-DLIE_SANITIZERS=ON`. Actual results: Debug2/2 and sanitized2/2
pass, with leak detection enabled, halt-on-error and no suppressions. The native
original-GGUF command also exits0:

```sh
synapse-lie-glm53-inspect /home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf --context 131072
```

The runner uses only the original CPU lease, without recreating it, and no GPU
admission. All29 evidence files were collected and SHA-256 verified locally
at17:44:22.185305UTC; the supervisor completed with exit0 and released the CPU
lease at17:44:23.203374UTC. The model's device/inode/size/mtime/ctime/atime remain
unchanged. Raw command exits, input hashes, sanitizer logs and source archive
are retained in `evidence/glm53-cpu-r1` (about216KiB). Source/build remain under
the persistent `.157/run/glm53-cpu-r1` directory; no existing remote data was removed.
[Tracked qualification receipt](../config/glm53-loader-state-qualification.json).

Tests use synthetic tokenizer strings and the independently captured tensor
catalog. They exercise admission and state geometry; they cannot infer or
establish tokenizer equivalence. The separate original-GGUF command uses the
actual metadata and catalog, reading exactly9515198 bytes and zero tensor bytes.

## Catalog ownership and bounds

[`lie/gguf.h`](../include/lie/gguf.h) exposes an opaque immutable catalog. File
open uses `O_RDONLY|O_NOFOLLOW|O_NOATIME`; inability to preserve atime is an error.
Only regular files are admitted, with an owned descriptor retained until close.
Identity is checked after parsing and can be checked again before later use.
This is mutation detection, not a payload checksum or cryptographic identity.
No pointer to an upstream model, GPU object or backend session crosses this ABI.

The reader consumes exact fields without read-ahead into weights. Limits:
32MiB catalog,16384 tensors,8192 metadata entries,255-byte names and2M array
elements. GGUFv3 little-endian only; nested arrays and unknown metadata kinds
are refused. Overflow, block alignment, zero dimensions, duplicate names,
overlapping tensor extents and extents outside the file are checked. Supported
catalog types are F32/F16/BF16/Q8_0/Q2_K/Q4_K/IQ2_XXS; the GLM binder imposes
the stricter original-model role/type contract.

Metadata and tensor views are borrowed from their catalog. The memory-input
entry point copies its consumed input and validates *logical* extents; it cannot
prove that weight bytes exist. The file entry point verifies actual file size.
Closing is idempotent and releases the descriptor and all owned memory.

## Model admission and execution boundary

[`lie/glm53.h`](../include/lie/glm53.h) uses existing `lie_status`/`lie_error`
types. `lie_glm53_model_admit` atomically transfers catalog ownership on success.
On failure it returns an explicit diagnostic, leaves the catalog with its
caller and publishes no partial model. Execution remains `LIE_UNSUPPORTED`;
`ar_ready`, `mtp_ready` and `vision_ready` remain false.

The binder validates every required architecture value, layer ordering,
tokenizer metadata shape, original tensor rank/dimensions/type and complete
tensor coverage.56 role definitions bind1412 tensors:45 trunk layers (34KDA,
11DSA), a separate MTP layer45 and global embeddings/head. MTP weights are
recognized but excluded from the text trunk byte count. Unknown variants are
refused before allocation or dispatch, without fallback to Qwen.

Weights retain the original IQ2_XXS gate/up experts, Q2_K down experts, Q4_K
dense KDA Q/K, Q8_0 shared/dense projections, BF16 and F32 tensors. Binding
does not decompress them or introduce another quantization. Original payload
bytes total96496299384; the text-only subset totals94219485432. Neither number
is measured GPU residency or peak process memory.

The model retains BOS154822, padding154821 and all three stop IDs:
154820/154827/154829. Padding is not silently changed to the official config's
154820. This catalog validates metadata only. The separately owned glm4
byte-BPE tokenizer now passes 96 original-vocabulary serial-reference and
roundtrip cases, and the single-user Low renderer matches the original template.
Multi-message/tool templates remain unsupported by the initial provider.

## State geometry and frontier

The existing state ABI2 layout builder/validator is reused unchanged. GLM uses
representation`0x474c5301`, a live model/configuration domain and separate
latent/pool/tail component roles. `state_accept` recreates the expected layout
and checks every field before any future transfer. It refuses foreign domains,
Qwen layouts, altered precision, MTP state, missing sections and inconsistent
frontiers. State capture, restore and rollback remain unimplemented. The
separate GPU session/provider supports cancellation and suppresses late results;
it does not turn a mutated cancelled session into a reusable saved checkpoint.

Persistent trunk state follows the pinned antirez GPU graph's precision:

| Component | Per-layer row-major shape | Precision |
|---|---|---|
| KDA convolution history (34 layers) |3 projections ×3 history ×64 heads ×128 channels|F32|
| KDA recurrence (34 layers) |64 ×128 ×128|F32|
| DSA latent cache (11 layers) |valid tokens ×512|F16|
| DSA pooled index keys (11 layers) |floor(valid tokens/4) ×128|F16|
| DSA pool tails (11 layers) |2 key/gate arrays ×4 slots ×128|F32|

Capacity reserves ceil(context/4) pooled rows. A snapshot includes only completed
pooled rows, omits the empty pooled section before token4, and preserves all tail
slots plus the `tokens%4` frontier. KDA state remains fixed; token IDs and current
logits are included. These are completed AR frontiers: an executor must finish
or roll back state mutation before publishing one.

| Context capacity | Planned persistent state bytes | GiB |
|---|---:|---:|
|2048|177816576|0.166|
|131072|1722491904|1.604|
|262144|3291685888|3.066|
|1048576|12706849792|11.834|

These are arithmetic plans, not memory-fit tests. They exclude weights,
activations, numerical scratch, allocator/driver overhead, model temporaries,
rollback copies and MTP/vision. No1M serving claim follows from this table.
The fixed KDA state is152633344 bytes (145.5625MiB).

## Observability and remaining work

The inspector emits deterministic locale-neutral JSON schema
`synapse-lie.glm53-admission.v1`: catalog and payload byte counts, layer counts,
stop/padding IDs and persistent-state categories. It explicitly reports
`tensor_payload_read:false`, `gpu_access:false`, `ar_ready:false` and
`memory_fit_verified:false`. It publishes no token-rate or inference metric.
The catalog slice does not change HTTP. The separate owned provider now runs
the existing benchmark through the shared reactive C core; this connection
alone does not establish an inference speedup or GLM HTTP qualification.

The owned C17 graph now connects original-format projections, mHC, MoE/shared
FFN, KDA and latent MLA/DSA through all45 trunk layers; the first original-weight
answer and stop pass on .155. The single-user Low renderer is checked against
the original template. The [common executor provider](GLM53-LIE-BENCH.md) now
links to the existing benchmark, admitting C1 with explicit unsupported
capabilities. Every new GPU component or model run requires fresh coordinated
admission. The first .157 native common-core sample now passes: exact2048
prefill/128 output, native process0 and verified closure. It is a sequential
baseline; broader quality and long-context curves still require qualification.
State transfers/rollback, MTP and vision require their own later qualification.

The selected Qwen IQ2_XXS/Q2_K/Q8_0 projection port now has a private numerical
launch ABI, with LIE-owned stream, disjoint bounded scratch and completed calls.
The original Qwen activation quantizer and vector/four-row kernels remain exact
selected source bodies. They are an explicit candidate outside default session
dispatch; their Q8_1 activation conversion is not the scalar F32 baseline.
Host compilation/fixtures are recorded separately from new GPU/operator/model
quality and performance qualification. Model/state ownership is unchanged.
See the [reuse/source map](GLM53-Q2-REUSE.md).

## C17 known-token prefill boundary

The new matrix numerical contract is separate from this public session API.
qwen_mmq_internal.h declares a C17 workspace plan and a private launch-only ABI.
Dense activation/output layouts are [tokens,K]/[tokens,M]. Routed IDs are
[tokens,slots], output[tokens,slots,M]; gate/up shares [tokens,K], while down
consumes [tokens,slots,K]. The planner bounds2048 tokens,288 banks/top8, physical
weight blocks and signed kernel indices; refusal preserves the output plan.
Every map/packed region belongs to caller-owned scratch and survives completion.
No new weight encoding, upstream allocator or CPU model forward is introduced.
The tiled activation layout has per-format D4/DS4/D2S6 scales/sums and is not
the vector Q8_1 layout. Only original types8/10/12/16 are instantiated.

The explicit Flash KDA prefill operator consumes one causal suffix. Output,
Q/K/V/gate and output-gate have[tokens,heads,128], beta[tokens,heads]. Conv
and recurrent buffers hold one shared F32 frontier, not one state per token.
Preparation mutates Q/K/V/gate scratch, then recurrence walks the whole suffix,
then output normalization runs per token/head. Owners/extents/readonly/aliases
are checked before launch; completion follows the existing scope contract.
Three Flash-only numerical kernels are selected after the preceding
LIE/Qwen/Gufo KDA gap. At the initial006fb3b8 checkpoint neither numerical
port is yet wired into session prefill; the subsequent7f733d47 layer-wise
candidate now connects both, with the remaining gates described above.
The query normalization now groups inverse norm and the fixed dimension scale
before multiplying the query, matching the original decode association.
The other selected prefill equations and original decode source are unchanged.
Whole/split suffix numerical/state checks are prepared in the existing KDA
GPU fixture and remain unrun; this source correction proves no GPU byte parity.
GPU arithmetic/state/model/quality/performance gates remain open.
[Matrix source receipt](../config/glm53-qwen-mmq-port.json),
[KDA source receipt](../config/glm53-kda-prefill-port.json).

`lie_glm53_session_prefill` accepts a nonempty known causal token suffix and
publishes final logits only after all tokens complete. It validates ownership,
output capacity, complete context extent and every token ID before any device
mutation. All45 trunk/state updates run at every token; final output collapse,
normalization, vocabulary projection and download run only at the final token.
Single-step APIs keep their previous completed-logits contract. Explicit phase
stays PREFILL even for a one-token suffix; decode grouping is never inferred
from suffix length. The provider updates its saved prefix/frontier only after
the completed call and suppresses cancellation results. Partial native failures
poison the session; this API introduces no state transfer, rollback or matrix
batch. Focused host lifetime/ABI and native ASan/UBSan/LSan pass2/2; the
original .155 short response/stop also matches the retained control.
Full logit/state parity, broad quality and .157 performance acceptance remain
separate. [Original-model receipt](../config/glm53-prefill-head-answer-qualification.json).

## Optional ordered GPU submission

The optional `LIE_GLM53_GPU_SCOPES` build preserves completed public session
outcomes while allowing private ordered kernel admission inside an explicit
scope. C17 always drains before advancing position, including errors and
cancellation. Host reads/writes remain completed; close waits before releasing
any buffer/mapped weight. The default is OFF and device faults/model quality/
speed are not qualified by the passing host lifetime/sanitizer fixtures.
See the [candidate and acceptance scope](GLM53-QWEN-PROJECTIONS.md).

The GLM batched prefill graph currently owns a mandatory submission scope.
Decode has a separate scope selector. The opt-in `LIE_GLM53_FUSED_DECODE`
selector now controls the original-Q8 fused head and expert routes while
keeping Qwen decode projections and the decode scope enabled. When fusion is
OFF, those roles take the existing generic fallback. This changes neither
the public session ABI nor publication/close ordering; it permits a matched
phase-local rate comparison. No device or original-model performance claim
follows from the host fixture alone.

## Provenance

The four unchanged first-party core files and their hashes are in
[`glm53-materialized-core.json`](../config/glm53-materialized-core.json), from
the verified retained LIE capsule at15c60821. No parent source was modified.
The new parser/binder and tests are first-party MIT. Tensor geometry comes from
the independently saved original GGUF catalog; metadata is cross-checked with
the official model revision84c6a6aa. State geometry and precision were checked
against independently downloaded public antirez/ds4 revisionb1b4ea03,
`ds4.c` (`glm_graph_compact_cache_elem_bytes`, graph allocation and snapshot
frontier helpers) and `rocm/ds4_rocm_glm.cuh` (KDA state indexing).
The original catalog/state slice copies no numerical implementation. The later
selected KDA kernel port has its own [MIT provenance](../THIRD_PARTY_GLM.md).
No upstream model executor or sibling DS4 source/build/artifact is imported. Reference hashes and license
receipt remain in the preceding [compatibility audit](GLM53-FLASH-INTEGRATION.md).
