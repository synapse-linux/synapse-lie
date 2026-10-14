<!-- SPDX-License-Identifier: MIT -->
# Owned layer-wise GLM5.3-Flash prefill candidate

The default-OFF LIE_GLM53_BATCH_PREFILL composition connects selected Qwen
matrix kernels to the full C17 Flash layer graph. No GPU, original-weight
numerical, quality or performance trial has run for this composition. The owner
holds further GLM GPU trials while implementation alignment continues.

## Graph and state

The entire suffix is validated before upload. Blocks up to2048 tokens execute
all45 layers in layer order; longer suffixes preserve the same per-layer
states across blocks. A one-token final block remains prefill.

Compatible dense Q8_0/Q4_K and routed IQ2_XXS/Q2_K projections use Qwen
WMMA/MMQ. Gate/up consume device expert IDs; down consumes distinct
[token,slot,2048] activations. An ordered eight-slot sum adds the shared expert
last. Flash clamp10, sigmoid/bias/tie routing, floor2^-14 and scale2.5 remain.
Original BF16 mHC and DSA indexer projections now group four F32 token rows
per weight read, preserving each lane's original FMA and reduction order.
The F32 router and K128 Q8 low-rank projections reuse weights across four
tokens with the original FMA/reduction body; their remaining costs are explicit.
The Q8_0 per-head K_B/V_B DSA projections now use the selected Qwen dense
MMQ arithmetic with explicit channel strides; see the host-only slice below.
The same opt-in composition now selects original Qwen Q8 vectors for those
head roles only in DECODE, with existing scratch and exact C17 shape checks.
PREFILL, including its one-token tail, retains MMQ. The new activation packing
requires independent quality; prepared GPU comparisons remain unrun.
[Decode head contract and limits](GLM53-DECODE-HEADS.md).
Actual K128 low-rank roles also select existing Qwen Q8 vectors in DECODE.
PREFILL retains original F32 four-token grouping. Typed width/alignment guards,
native phase/failure controls and four compiled/unrun operator cases are recorded;
independent model quality and speed remain open.
[Low-rank decode contract](GLM53-DECODE-LOWRANK.md).

KDA uses the three selected Flash prefill kernels with one shared F32
convolution/recurrent frontier per layer. DSA preserves F16 latent/pool
precision. Every query sees only position+token_index+1, including selection
after all suffix rows have been stored. Completed pool groups read the old
prefix tail before an ordered kernel updates its rows0..2. Inactive tail bytes
also retain their last token-wise assignment; row3 remains untouched.

Submission scopes drain on success, errors and cancellation. Each completed
block reads one fault word; expert IDs/weights stay on device. Only the last
token evaluates the vocabulary head. Logits download to owned staging.
Public position and caller logits are published only after the whole suffix
completes with valid fault/logits/payload identity and a final acquire cancellation
check after those validations. Cancellation observed at that point suppresses
publication; completion can win if cancellation arrives afterward. Partial failure poisons state
and publishes no partial result. Decode retains the selected vector arithmetic
and now uses the device-routed slot composition described below.

The prior prefill ordering missed cancellation inside the final identity check.
The existing C17 graph fixture reproduces that failure with a joined second
thread, retaining the real identity validation through a test-only link wrapper.
Four cases exercise final cancellation/identity failure in decode and a4099-token
three-block prefill. Full154880 output sentinels, position, scope retirement,
handle count and poison/reuse refusals pass after correction. Focused candidate/
default CTest2/2 and native ASan/UBSan/LSan2/2 pass with leak detection and no
suppressions. This adds no numerical code, device dispatch or workspace.
[Local regression and precise host-only evidence](../config/glm53-publication-qualification.json).
The subsequent host graph review also retains all persistent state references
across public invocations, including prefill→decode→one-token prefill across2048,
pool4 carry and context-full refusal. Decode KDA/latent/pool/index/attention
mocks verify the same34/11 layer bindings and committed/visible positions.
All101 mock handles are distinct and fixed; caller outputs, allocation count
and scope completion pass in focused candidate/default and native sanitizer1/1.
No production source changes. These are handle/invocation checks, not actual
GPU state values or device memory disjointness.
[Current shared-frontier host evidence](../config/glm53-phase-state-qualification.json).

The private vector entry now also checks all projection views against a live
expert map before packing. This prevents accidental scratch/output overwrite
while keeping disjoint FIFO work valid. The exact host-wrapper regression
reproduces the old omission and passes320 checks with native sanitizers after
correction. Numerical bodies/phase/resources are unchanged; the prepared GPU
guard case remains unrun. [Map lifetime validation](GLM53-VECTOR-MAP-LIFETIME.md).

Exact tensor identity and phase dispatch are now checked for the complete
projection inventory in the same fixture. Captured offsets distinguish
equal-shaped roles/layers; six deliberate swaps reject and drain atomically.
The causal dense/indexed boundary executes788/810 projection bindings including
the head. The4099-token sequence checks2406 invocations, with one final head.
Host/native sanitizer2/2 pass; numerical/production/workspace sources are
unchanged. [Projection coverage and precise limits](GLM53-PROJECTION-COVERAGE.md).

## Resources and host qualification

C17 now plans44 reusable device buffers at session open; layer execution creates
no views, handles or device allocations. The batch-only plan is reported in
lie_model_info.deferred_workspace_bytes. session_bytes retains the persistent
state estimate. Host staging, original scalar buffers and registration/HIP
overhead remain separate. Block2048/context131072 plans **3018642180 bytes**.
Scores are [token,context/4] F32; the context1M plan is larger. Planning
does not establish actual memory fit or successful context1M inference.

Offline local Release builds the CLI and existing synapse-lie-bench with
explicit gfx1151 architecture and no GPU query/run. Candidate/default-OFF
focused CTest6/6 and native ASan/UBSan/LSan6/6 pass, leak detection enabled,
no suppressions. Resource2136 and invocation38036 checks cover blocks
2048/2048/3, later suffix7, whole-input rejection, persistent state reuse,
zero descriptor growth, fault/NaN/cancel/second-chunk failure and every new
device allocation refusal. Mocks evaluate no numerical model or original
weights. Prepared layout/ticket guard adds220 checks. Failures inside routed
gate/up and unique down also force scope retirement of the active maps.
[Prepared-input commands and limits](../config/glm53-prepared-mmq-qualification.json).
The initial graph qualification remains
[separate](../config/glm53-batch-prefill-qualification.json).

## Explicit prepared-input and map lifetime

Matching Q/K, dense/shared gate/up and routed IQ2 gate/up now prepare one input
per compatible encoding family. D4 serves Q8_0/IQ2_XXS, DS4 serves Q4_K and
D2S6 serves Q2_K; the formats are not mixed. Groups contain up to16 independent
outputs and validate all extents, cross-projection aliases and active maps
before packing. First-seen family order remains stable.

Each of the42 MoE layers prepares the original three-pass maps once, in a
separate owned buffer. Shared source rows select token; destination rows select
token*8+slot and also select unique down inputs. This is the same mapping as
the original two scatter geometries. Packed scratch can be reused while the
immutable maps persist until the last down consumer is submitted. Scoped owner/
epoch tickets prevent reuse after end/replacement/scope completion or on another
context. Failed/cancelled scopes drain and retire the ticket before close.

The C17 dispatch therefore removes121 duplicate packs and84 three-pass map
preparations per completed block relative to7f733d47. These are source/mock
operation counts, not measured GPU launch/time savings. The mapped arithmetic
and tiled kernels remain the exact selected numerical bodies. All new GPU
output/map/state/quality gates remain open; the owner hold is unchanged.

## Q8 head-channel reuse, host-only

All11 DSA layers bind actual original rank3 Q8_0 tensors: K_B has [256,512,64]
and V_B [512,256,64]. Inputs and outputs stay [token,head,K/M]. The selected
quantizer already supports strided float4 input, and MMQ supports channel/
column destination strides; neither transposition nor64 host dispatches is
needed. Heads are channels, never expert IDs or top64 assignments. The same
Q8_0 MMQ specializations and original weight/scale arithmetic are used.

C17 plans bounded strides with explicit units and validates stored type, rank,
shape and available scratch before submission. The GPU wrapper validates owner,
extents, alignments, aliases and active maps before any packing. The quantizer
computes channel spacing from its512-value grid: K256 therefore pads to512,
with padding activations read as zero by the unchanged numerical kernel. Packed
channels use [head,Kp/128,token] blocks and one upstream final-tile guard.
At64 heads/2048 tokens the packed extent is75508992 bytes; the existing
routed gate/up maximum already covers it. The44-buffer total stays
3018642180 bytes at2048/131072. No allocation or descriptor growth is added.

Offline candidate/default CLI linkage and candidate existing benchmark linkage
pass. Focused host7/7 and native ASan/UBSan/LSan7/7 pass, leak detection
enabled with no suppressions. Head layout174739 address/bounds checks include
K256 padding, channel disjointness, bijective [token,head,M] write addresses,
ragged tokens/rows, byte limits and atomic plan refusals. Resource2364 and
graph39325 mocked checks verify22 head projections per full block, scalar
fallbacks restricted to actual BF16/F32/K128 roles, unchanged allocation/state
handles and retirement/poisoning after either head projection fails.
[Commands, source/evidence hashes and limits](../config/glm53-heads-mmq-qualification.json).

These checks evaluate no quantization, model arithmetic or original weights.
The numerical templates remain exact selected bytes, but changing head
activations from F32 projection to tiled Q8 encoding still requires actual
GPU output and model quality checks. Decode retains its existing per-head
F32 projection. No GPU run, host reservation or measured performance follows.

## BF16 and mHC source alignment, host-only

All actual BF16 roles are retained: mHC [K16384,M24], indexer key/pool gate
[4096,128], query [1536,4096] and head-weight projection [4096,32].
The indexer's stored BF16 format was missing from the earlier fallback prose,
although its existing original-format scalar projection handled it. The first
narrow mHC-only dispatch caused an actual layer3 host graph failure; that
failure and its command exit8 are preserved. C17 now dispatches every bound
BF16 matrix through the checked grouped original-format body.

Qwen SmallGemm's grouping is useful; its lane*4/four-product reduction differs
from this graph. The new grouping therefore retains the owned lane+32 FMA
sequence and descending wave sum, reusing each BF16 weight across four tokens.
Tail groups mask input reads and output writes. No F16/BF16 activation narrowing
or weight conversion is introduced, and decode dispatch is unchanged.

Gufo DeepSeek's mHC scheduling informs two source changes. One token CTA
computes the exact existing20-pass split in shared storage, publishes all24
coefficients, then collapses in ascending stream order with a zero initial sum.
The split body is factored into a shared include; expanding it reproduces the
entire saved16c06912 numerical-control source byte-for-byte. RMS stays separate
with its original reduction tree. This removes90 separate split/collapse
dispatches per full block at source level. Expansion loads four adjacent
dimensions and reuses all four residual streams across four destinations;
each component retains the original initial block product and ordered sums.
No buffer, allocation, descriptor or persistent-state format changes.

Offline existing benchmark/CLI, candidate/default numerical-fixture linkage and
focused host7/7 pass. Native ASan/UBSan/LSan7/7 passes with leak detection and
no suppressions. Resource2364 and graph54157 mocked checks cover actual BF16
indexer geometry,90 mHC mix/pre/expand calls per block, and failures in grouped
BF16, fused pre and expansion, with completed retirement/poisoning.
The existing GPU numerical fixture has a prepared --hc-batch-only mode:
original-vs-candidate full arrays/red zones, tokens1/3/4/5/7/8/9/17,
all three indexer shapes plus a ragged row shape, invalid geometry/alias/
alignment refusals. It is compiled, **not run** and is not a new benchmark.
[Commands, retained failures and limits](../config/glm53-hc-batch-qualification.json).

Weight/read and launch reductions are source observations, not measured GPU
traffic, bit parity, register behavior or PP/TG gains. All real numerical,
state, quality and performance gates remain open; the owner GPU hold persists.

## Bounded ordered prefill selection

The scalar score computation is unchanged. After checking LIE/Qwen's
non-negative mask selector, the candidate adapts Gufo/DeepSeek's signed IEEE
score/index keys, prefix-compressed MSD radix selection, warp32 ballot
histograms and bounded1024-key final sort. Original F32 scores are never
rounded or approximated. Equal finite scores, including +0/-0, select the
lower pool ID first; the output remains score-descending rather than sorted
by token ID, preserving the attention sum's required order by design.

The C17 plan checks context1..1048576, suffix1..2048 and the entire causal
frontier before dispatch. Each query uses floor((position+t+1)/4) completed
pools with the existing fixed context score stride. Selected pools expand to
four original token IDs and up to three tail IDs. Dense queries through2048
remain the original path. Finite selected score entries are marked -Inf after
selection. A non-finite row invokes the original strict-comparison loop rather
than imposing a different NaN/Inf/repeated-ID policy.

Gufo's register input cache covers up to32768 pools. Beyond that, keys stream
through the same boundary mechanism without additional global scratch or a
register array sized to the full1M context. Candidate gathering/sorting stays
bounded to1024 keys. Resident loops use masked padded iterations in place of
early exits, so convergent ballots have a constant unroll count; streaming
loops retain bounded runtime iteration. This is an explicit source adaptation,
not a byte-exact copy of the complete upstream kernel or a proven speedup.
No upstream context, allocator, executor, FP4/Hadamard encoding or model state
is imported. The existing44-buffer/3018642180-byte2048/131072 plan is unchanged.

The owned original score/scalar selection/attention source and Qwen MMQ
wrapper/grid are byte-identical to3cfa6a1e. The conservative routed grid stays
in place after inspecting the selected kernel's grid-stride mechanism:
the capped alternative previously established no Q2 gain; no GLM gain follows.

Focused candidate/default host8/8 and native ASan/UBSan/LSan8/8 pass, with
112893 causal geometry/address checks and no GPU or model forward. Release
linkage includes the existing benchmark and existing DSA fixture. Its new
`--selector-only` mode prepares original GPU-body byte comparisons of all
outputs/scores/red zones, independent finite-score ordering, causal/ragged
queries, thresholds through128K and planned1M, ties, signed zero, adjacent
floats, non-finite rows and refusal without mutation. It is compiled, not run,
and is deliberately not registered with CTest. Compilation failures caused
by unrolling dynamic/convergent loops and pragma spelling remain recorded;
no numerical rejection is inferred from them.
[Pinned source/adaptations](../config/glm53-index-selector-port.json),
[host-only qualification and commands](../config/glm53-index-selector-qualification.json).
Actual selector arithmetic, persistent state, quality, memory fit and
performance remain unqualified. The owner GPU hold is unchanged.

## Remaining direct projection coverage

The only remaining scalar batched matrix roles were Q8_0 KDA F_B/G_B with
K128/M8192 (68 projections per full block) and the F32 router K4096/M288
(42 projections). They now reuse each original decoded weight over four
tokens with the already-owned BF16 grouping's exact F32 lane+32 FMA and
descending warp reduction body, substituting only stored type and row stride.
C17 validates these exact roles and rejects any unexpected direct role.
The candidate graph has no generic scalar matrix fallback.

This follows the available LIE/Qwen grouping mechanism without silently
substituting different arithmetic. Qwen SmallGemm groups dot4 partials and
has a different tree; UnquantizedF16Gemm requires F16 weights/inputs. The
selected original Q8 MMQ tile reads eight blocks/K256, while a stored K128
row contains four; admitting K128 directly would exceed the weight-row bound.
No weight padding/repacking, activation narrowing, stored format, additional
scratch or persistent state is added. Scalar decode and all original matrix,
HC, selection and attention numerical bodies are unchanged.

The private wrapper validates bounded types/K/M/T, complete extents, buffer
owners, alignment, output aliases and active map aliases before launching.
The host graph records68/42 calls per block, including2048/2048/3 and later7
suffixes, and forbids any scalar matrix call. Both new direct failure paths
drain and poison without partial public logits/frontier publication.
These are source/control checks, not GPU timings or measured weight traffic.

Candidate/default focused host8/8 and native ASan/UBSan/LSan8/8 pass with
leak detection and no suppressions; the updated graph has56688 mocked checks.
Existing CLI/benchmark/DSA/numerical linkage compiles offline. The existing
numerical fixture's --direct-batch-only mode prepares full original-body
output/red-zone comparisons for actual Q8 K128 and F32 router shapes,
ragged output13 and token counts1/3/4/5/7/8/9/17/2048, additional sampled
independent FP64 dots and geometry/alias/extent/alignment refusal. It is
compiled, unrun, and not registered in CTest. Actual GPU numerical, full
state, quality and performance gates remain open; every host stays OWN NONE.
[Reference/source association and host commands](../config/glm53-direct-batch-qualification.json).

## Matrix comparisons prepared in the existing numerical fixture

The --mmq-only mode of test_glm53_numeric_gpu prepares full original separate
MMQ vs grouped outputs for Q8_0/IQ2_XXS/Q4_K/Q2_K, stable maps with negative/
out-of-range/inactive IDs, repeated IDs and shared/unique input rows.
Same-epoch reuse crosses actual IQ2 gate/up K4096→Q2 down K2048 with288
banks/top8. Groups reuse maps, then end/replacement/completed scopes invalidate
their tickets. Late invalid descriptors, cross-output/weight aliases, short
scratch and unaligned output views refuse before packing or output mutation.
Every private matrix output now checks its natural F32 alignment.

Actual Q8 shared2048, Q4 KDA8192, routed IQ2 gate/up2048 and Q2 down4096
output dimensions are included. Ragged generic rows and all four tile widths
cover tokens1/3/7/17/33/257/2048. DSA K_B/V_B comparisons cover both actual
64-head shapes and tokens1/3/7/17/33/2048, plus a ragged row tail. Per-head
byte-gathered dense controls use the same original numerical kernel; production
keeps direct channel strides with no host loop or transpose. Logical packed
blocks compare byte-for-byte. Padded zero-input blocks check scale0, without
assuming portable NaN-to-int8 code bytes for the zero-maximum case.

Sampled FP64 dots decode actual packed activation bytes and original weight
blocks. Affine Q2/Q4 references preserve original sum fields and rounded half
weight products; Q2's last32 values per128 use quantized integer sums.
This reference is conditional on supplied packing: it neither independently
qualifies the quantizer nor proves model quality. Hand-derived CPU cases give
608 and704 where a naive dequantized-weight/quantized-input dot predicts512.
Stable map enumeration is independent of GPU rank/warp/scatter helpers.

The host reference/lifetime fixture has238 checks. Candidate/default CTest1/1
and native ASan/UBSan/LSan1/1 pass, leak detection/no suppressions. Offline
candidate/default linkage of the existing numerical fixture/CLI and candidate
benchmark passes. No numerical GPU fixture runs, no new benchmark or CTest GPU
entry is added and no canonical model workload is changed. Full GPU arithmetic,
state, quantizer quality, memory fit and performance remain unqualified.
[Commands and source/fixture limits](../config/glm53-mmq-numeric-qualification.json).

## DSA causal state review and prepared comparisons

The following records the b3e90790 slice; the later paired attention is separate
below. Historical receipts remain unchanged.

Completed pool groups number floor((position+tokens)/4)-floor(position/4).
Only the first incomplete group reads prefix rows from the original tail;
all other group rows come from the suffix. A separate ordered kernel publishes
the final tail after pooling consumes its old values. Rows0..2 retain their
last assignment even when inactive, and row3 is never written. Each query
restricts completed pools and latent lookup to position+token+1 despite the
whole suffix having been stored first.

Independent CPU address/assignment simulation checks these formulas over
all32 small frontiers, all four residual positions and planned capacities
through1M with suffixes1/3/7/17/2048. It performs no numerical attention/model
forward and proves no GPU memory fit. The sole production change validates
natural F16/BF16/F32/int32 alignment of all15 buffers before any state mutation.
Batched pool/tail and launch bodies, scalar scoring/selection/attention,
C17 graph/state/resource layout and original quantization are unchanged.

The existing test_glm53_dsa_gpu --batch-state-only mode prepares13 synthetic
whole/split/original-token-wise GPU comparisons of every latent/pool/tail,
score, selected-ID and attended-output byte. It includes nonempty prefix
states, all pooling residuals, dense→pooled queries,128K frontiers, one
2048-token suffix,64-byte guards and near-zero F16 storage. Changing only
future input rows must leave the first query's output/IDs/scores identical.
Late invalid typed views and aliases/frontiers must refuse before mutation.
These controls share original numerical bodies; they are not an independent
attention oracle or full-model quality acceptance.

The synthetic binary16 helper previously dropped F32 values just above half
the smallest F16 subnormal and decoded Inf/NaN as finite values. The corrected
helper roundtrips all65536 F16 words/classifications and checks adjacent finite
midpoints/neighboring F32 values with ties-to-even, signs and overflow. A local
old/new expression probe confirms0x1.8p-25 previously encoded0 and now encodes1.
This repairs fixture references only; GPU conversions and model precision do
not change. Existing GPU operator functions remain byte-identical.

Focused candidate/default CTest1/1 and native ASan/UBSan/LSan1/1 pass, leak
detection/no suppressions. Existing CLI/DSA and candidate benchmark compile
offline for explicit gfx1151. The new GPU mode is compiled, unrun and absent
from CTest; no model/remote/GPU access or new benchmark occurs. Frozen333
benchmark files and selected15+6 Qwen files verify unchanged. Actual GPU
state/arithmetic, quality, fit and rates remain unqualified under the owner hold.
[Source audit, actual commands and limits](../config/glm53-dsa-state-qualification.json).

## Paired prefill attention load reuse

The original Flash attention launched64 independent head CTAs per query.
Every head consumes the same selected latent rows. Prefill now launches32
CTAs, each evaluating two independent heads while loading/converting each
selected F16 key/value once. Each head retains its512 ascending F32 dot,
scale0.0625,256-lane descending maximum/denominator trees, original exp and
denominator floor, and ascending selected-slot output sum. Both denominators
remain independent. A non-finite maximum zeros only that head; both-invalid
pairs exit uniformly after the completed maximum barrier.

Owned Qwen attention already pairs query heads; its full WMMA kernel expects
D256/24 query heads/two KV heads, half query/probabilities and another reduction
tree. Gufo DeepSeek shares mixed KV across head groups, but its sinks, mixed
raw/compressed rows and online/reduced accumulation do not match Flash.
The numerical subset therefore adapts that load-reuse mechanism over LIE's
original Flash expressions. It introduces no query/probability narrowing,
online softmax, sink, RoPE, persistent cache conversion or upstream executor.
The original scalar attention remains byte-identical for decode/control.

This changes only the private prefill attention launch and its numerical body.
C17 graph/state/ABI,44 allocated workspace buffers, all projection ports,
pooling/selection and canonical benchmark remain unchanged. LLVM output reuses
converted keys across both F32 chains without float→half narrowing opcodes.
Isolated offline release compilation reports LDS9232→18464 bytes,
VGPR15→17, SGPR36→52 and zero private bytes, wave32. These are compiler facts;
larger LDS/register demand can offset load reuse. No occupancy, traffic, memory
fit, speedup, model quality or exact GPU output claim follows.

The existing --batch-state-only GPU comparison adds one mixed non-finite
query-head case, covering invalid/finite, finite/invalid and both-invalid pairs.
All14 cases still compare whole/split candidates to original token-wise GPU
outputs/full state and are compiled, unrun. Candidate/default existing DSA/CLI
and candidate existing benchmark link offline. Eight native host executables
verify hash-identical to their applicable saved sanitizer receipts and are
not rerun. An initial Python runner parsing exit1 is retained; it occurred
before configure/build and is not a numerical rejection. GPU hold and OWN NONE
on all hosts remain unchanged.
[Source, compiler resources and prepared acceptance](../config/glm53-attention-pairs-qualification.json).

## Prefill index score key reuse, source-only

The prefill score launch now uses256 threads/eight waves. One CTA converts the
original pooled F16 key once into128 shared F32 values; each wave scores four
of Flash's32 heads. The first original reduction levels are
(p[l]+p[l+64])+(p[l+32]+p[l+96]), followed by shuffle offsets16,8,4,2,1.
Contraction is disabled only for those separately rounded products/first sums.
Raw head dots are stored; thread0 retains the original ascending32-head
weighted accumulator and its FMA contraction. No stored weighted intermediate,
query narrowing, WMMA, cache repacking or global workspace is added.

Qwen's cached-key F32 selector is examined first but has four heads and four
ordered FMAs per lane. Gufo DeepSeek's wave-per-head/key-sharing scheduling is
then adapted; its64 heads, float4 partials and grouped weighted sum differ.
Their complete numerical bodies cannot preserve the actual Flash tree.
Original scalar/decode scoring, pool/tail, selector, paired attention,
C17 graph/state/ABI and all projections remain unchanged.

Source CTA barriers change288→2. Isolated offline compiler output retains four
non-contracting product instructions and five shuffle reductions, without
float→half narrowing. LDS512→640, VGPR9→18, SGPR22→52, private0/wave32 are
compiler facts only; register demand and wider blocks may offset the reuse.
No actual traffic, occupancy, parity, fit, speed or quality is established.

The existing --batch-state-only fixture adds a non-finite index-query/weight
case at the sparse boundary. All15 whole/split/original state/output cases
are compiled, unrun. Candidate/default CLI and existing DSA fixture, and the
candidate existing benchmark, link offline. Eight unchanged native host
executables are hash-verified against saved sanitizer receipts without rerun.
No new build tree, benchmark, GPU CTest entry, remote access or lease is created.
[Exact commands, source/compiler evidence and open acceptance](../config/glm53-index-scores-qualification.json).

## Remaining work before GPU trials

The same opt-in composition now uses original Qwen vectors for device-selected
decode experts. Shared IQ2 gate/up packing, distinct Q2 down inputs and original
ordered epilogues reuse existing buffers. No route arrays are downloaded inside
the candidate token graph. A sticky fault is checked after drain; finite owned
staging, identity and cancellation precede public output/frontier.
Candidate/default and native sanitizer2/2 pass; the nine numerical compiler
bodies/resources match their original controls after verified type/ID naming.
The existing numerical fixture now prepares seven coupled comparisons through
--decode-experts-only. They are compiled and unrun; actual outputs, retirement,
state, quality and performance qualification remain open.
[Complete decode scope and limits](GLM53-DECODE-EXPERTS.md).

- The current acceptance audit maps the Flash graph to its requirements and
  retained equations; the native projection inventory checks all810 weighted
  roles and phase dispatch. KDA factor association and DSA causal/pooling
  addresses are source/host evidence, not actual GPU acceptance.
- Qualify actual matrix/ragged outputs, full KDA/DSA states and continuation
  quality using the prepared existing fixtures. Tiled activation packing differs
  from F32. The corrected KDA query
  expression still needs actual GPU/state comparisons. Earlier vector checks
  qualify neither tiled arithmetic nor the layer-wise recurrent execution.

## KDA query association, source correction only

The initial exact prefill extraction computed (query*inverse_norm)*dimension_scale.
The retained decode computes query*(inverse_norm*dimension_scale). These F32
expressions round different intermediates. Prefill now retains the decode's
association; no new precision, weight, persistent-state format or buffer is added.
The rest of all three prefill numerical bodies and the original decode remain
byte-identical to the prior source after this one statement is accounted for.

The existing test_glm53_kda_gpu --prefill-only mode prepares every output and
convolution/recurrent state byte against original token-wise GPU execution,
including warm state and a resumed suffix. An independent double recurrence
retains its original3e-5+3e-5*abs(expected) tolerance. Whole/split suffixes,
guards, unchanged inputs and refusal-before-mutation are included.
Actual64-head cases cover1/3/7/17/33 tokens; a one-head case covers2048 tokens.
These are synthetic operator checks, not a complete2048-token64-head model
qualification. The fixture is compiled, unrun, and not registered in CTest.
[Source audit and offline compilation](../config/glm53-kda-align-qualification.json).

No GPU admission follows from completing a source slice. Any later routed-grid
change needs Flash-specific component/profile evidence after the owner hold
is lifted; the prior Q2 no-gain result remains retained.

Reference order remains LIE/Qwen, Gufo DeepSeek, then the recorded Flash gap.
Gufo HC sourceSHA b527bf3c25c27d489ba15940b018f79954b0f3e93632a700c5a7d2036dd191b3
informs token-major fusion/vector scheduling. Its fused RMS tree and
initial-product collapse differ and are not substituted.
New pooling uses the already-owned original Flash arithmetic. No upstream
executor, allocator or model state is imported.

Source-only build after preparing the recorded subsets:

~~~sh
cmake -S cmake/glm53 -B .deps/glm53-mmq-candidate \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DLIE_GLM53_HIP=ON \
  -DLIE_GLM53_QWEN_PROJECTIONS=ON -DLIE_GLM53_QWEN_MMQ=ON \
  -DLIE_GLM53_GPU_SCOPES=ON -DLIE_GLM53_BATCH_PREFILL=ON \
  -DLIE_GLM53_BENCH=ON
cmake --build .deps/glm53-mmq-candidate --parallel 2 --target synapse-lie-bench
~~~

Functional .155 and unchanged benchmark .157 gates require fresh coordination
after implementation alignment. These checks create no GPU window/reservation.
