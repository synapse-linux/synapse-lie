<!-- SPDX-License-Identifier: MIT -->

The GLM paired-IQ2 wave pipeline is a first-party adaptation of the scheduling
design in Kyojin's native `exl3_moe_prefill.cu` at
`9b43d671640f227277dad68002679f9857aba336`: wave-private weights,
double-buffered activations and one block barrier per reduction stage.
The independently fetched native file and caller are Git-blob/SHA256
verified. No EXL3 dequantizer or upstream numerical body is copied; the
existing attributed LIE/Qwen original-format reader, WMMA products and
copyright notices remain. [Implementation and source receipt](docs/GLM53-IQ2-WAVE-PIPELINE.md).

The opt-in `IQ2_ACT_FRAGMENT_PIPELINE` extends that first-party adaptation
using the one-fragment lookahead and scheduling-barrier ideas in the same
pinned file's `mpw2x` OPT16/128 paths. It retains the original IQ2 decoder,
per-accumulator low/high K order and partial-tile bounds. No EXL3 unpacker,
upstream numerical body, new format or dependency is copied. The first
original-model 16K screen regressed prefill by 1.033%, so the option stays
OFF while its scheduling adaptation is revised. A second locally compiled
variant uses one guarded fragment chain and retains the saved OFF GPU code;
its original-model timing is pending. Source and timing are in the
[convergence roadmap](docs/GLM53-KYOJIN-CONVERGENCE-ROADMAP.md).

The opt-in Q2 down packed pipeline extends that first-party scheduling
adaptation to the existing original Q2_K reader. It keeps raw two-bit planes
in LDS, reuses global scales and double-buffers activations; it copies no
EXL3 decoding code or upstream numerical body. The pinned native-MoE source
and all existing LIE/Qwen notices remain the provenance boundary.
[Source and measured limits](docs/GLM53-Q2-PACKED-PIPELINE.md).

The default-OFF GLM Q2 F16-output port adapts a retained first-party
LIE/Qwen producer/consumer experiment to the existing attributed Q2_K
expert body. It copies no Kyojin, sibling DS4, model or new upstream code.
The original notices and weight reader stay in place.
[Import boundary and limits](docs/GLM53-Q2-HALF-OUTPUT.md).

The default-OFF GLM sparse-PV paired-probability variant is first-party HIP
over the existing attributed Qwen WMMA fragment. The pinned Kyojin two-pass
PV layout informs the source review; no Kyojin code, runtime or EXL3 tensor
is copied. [Import boundary and static evidence](docs/GLM53-PV-PACKED-PROBS.md).

The default-OFF GLM IQ2 compact-prefetch import adapts the retained LIE/Qwen
half-byte and raw-prefetch transformations to the original antirez GGUF
decoder. Its derived table is generated from the existing attributed IQ2 grid;
the original table and copyright notices remain. No Kyojin or sibling DS4
code, external model artifact, runtime or new dependency is imported.
[Source contract and static evidence](docs/GLM53-IQ2-COMPACT-PREFETCH.md).

The default-OFF DSA WMMA scorer follows the matrix-tile design of pinned
Kyojin `dsa_triton.py`, with first-party HIP arithmetic for original antirez
F32 queries and weights. No Kyojin numerical source is copied.
[Port, measurements and limits](docs/GLM53-INDEX-WMMA.md).

The Kyojin DSA indexer was reviewed at the recorded source pin. LIE's
first-party four-query adaptation copied no upstream code and was rejected
after a slower exact-score .155 component result.
[Trial and provenance](docs/GLM53-INDEX-QUERY4.md).

The DSA score grouping patches are first-party HIP experiments based on the
query/key tiling concept in pinned Kyojin `dsa_triton.py`. They preserve the
original antirez F32 score path and are not active after the incomplete
original-model trial. No Kyojin kernel, EXL3 tensor or runtime is imported.
[Trial and source patches](docs/GLM53-INDEX-SCORE-GROUP4.md).

The sparse query-packing change is first-party C17/HIP and retains original
GGUF tensors. Kyojin's pinned two-pass F16-query design motivates staging
`q/16` once per slice; no Kyojin code, EXL3 format, runtime or allocator is
imported. The existing selected Qwen WMMA fragments/load helpers and MIT
notice remain hash-verified. [Measured scope](docs/GLM53-LATENT-QUERY-PACK.md).

The routed-down tile64 experiment tests Kyojin's shape-specific wide-matrix
policy on the existing original-format owned Qwen IQ2_XXS/Q2_K numerical
body. No Kyojin numerical code, EXL3 weights/runtime or new dependency is
imported. The first-party C17/HIP patch is retained only as an experiment;
the active 48-tile source is restored after the slower complete-model runs.
[Exact source patch and comparison](docs/GLM53-ROUTED-DOWN64.md).

The router matrix experiment is first-party HIP code. Kyojin's `hgemm.cu` at
`9b43d671640f227277dad68002679f9857aba336` motivates wide-matrix
dispatch; its F16/EXL3 numerical body, tuning/runtime and model code are not
copied. Owned Qwen LDS/WMMA scheduling experience informs the implementation.
Original F32 weights/activations, transient three-term BF16 decomposition,
compensated partials, phase policy and numerical limits are documented in
[the router report](docs/GLM53-ROUTER-MATRIX.md). No new dependency or weight
conversion is introduced; existing selected-source licenses remain in force.

The BF16 matrix experiment is first-party HIP code using the owned Qwen
LDS/WMMA scheduling experience. Kyojin `hgemm.cu` at9b43d671640f motivates
the wide-matrix policy; its F16-only library call/tuning/runtime is not copied.
Original BF16 weights, triple transient activation decomposition and
compensated128-column partials are documented in
[the implementation report](docs/GLM53-BF16-MATRIX.md). The existing Gufo/Qwen
selected-source notices below continue to apply. No new dependency is added.

The KDA chunk component selects Kyojin's native `kda_fused_h.hip` at
`9b43d671640f227277dad68002679f9857aba336`, with the upstream MIT notices
of Turboderp and Flash Linear Attention. Namespace linkage and removal of
`restrict` on the single in-place transient state are the only body edits.
Its BF16/F32 arithmetic and optional scheduling variant require numerical
qualification against the original antirez recurrence. New LIE HIP preparation
and transpose code, a C17 bounded workspace planner and the owned GPU wrapper
adapt it to the original projections and F32 persistent state. No Kyojin
executor, Python/Torch dependency, model conversion or allocator is imported.
The second selected body, `kda_inter_off_kernel`, is unchanged numerical code
from Kyojin's `kda_inter.cu`; Torch includes and bindings are excluded.
Model dispatch is opt-in through `LIE_GLM53_KYOJIN_KDA`, default OFF, for
prefill suffixes of at least512 tokens only. Hashes and reproducible
selection are in [the manifest](config/glm53-kda-chunk-port.json) and
[the offline preparation tool](tools/prepare-glm53-kyojin-kda.py).

For the integrated October 14 build, the Kyojin files above were prepared
from an independent shallow fetch of that exact commit. The original
LIE/Qwen `kernels.hip.cpp` (SHA256
`c814538cb15699f3c0ace8d4abc4773efc6d9bbf78c0e2a663fc4554f0d0b331`),
`q2_scaled_input.inc` and MIT license were recovered by a read-only transfer
from a retained first-party LIE source archive on `.157`, then hash-checked
locally. The routed, dense and MHA selection recipes use that owned snapshot;
the Qwen quant recipe uses independently fetched Gufo plus two hash-bound
first-party Q2 patches. The build does not depend on the archive or on a
sibling project's source tree.

The sparse Flash PREFILL path adds a first-party HIP composition around the
already-selected Qwen WMMA fragment and load helpers. Its QK/statistics and
separate PV structure follows the owner-requested Kyojin two-pass review, with
LIE token-major latent512, original causal selection and F32 output. It does
not claim that an unchanged Qwen attention body implements this geometry.
No Kyojin runtime, allocator or model code is imported. Original selected
helpers/licenses stay exact; the new source manifest records the algorithm
reference, precision changes, dimensions and C17 scratch ownership.
[Manifest](config/glm53-latent-prefill-port.json),
[operator qualification and limits](docs/GLM53-SPARSE-PREFILL.md).

The Flash dense MHA port selects Qwen's original causal attention, half-weight
GEMM, fragment/load/Q8 helpers and MIT license from the same owned LIE-Q2
snapshot c814538c, based on independent Gufo f783fedb. The selected attention
body changes only name and head/tile geometry; the half-weight specialization
removes inactive epilogues while retaining numerical accumulation. First-party
GPU code transiently decodes/transposes original Q8 K/V, and C17 owns all
binding, extent, phase and resource decisions. Kyojin motivates Flash dispatch;
its Python/Triton/HIP bodies are not compiled into this slice. Original stored
weights stay fixed but MLA reassociation/F16 rounding changes. Per-file hashes,
reproducible selection, actual operator evidence and model drift are recorded.
[Selected source](config/glm53-qwen-mha-port.json),
[implementation and qualification](docs/GLM53-DENSE-MHA.md).

The owner-requested Kyojin source review pins upstream
`9b43d671640f227277dad68002679f9857aba336`. Selected source files and both
MIT licenses are retained in a small review archive with per-file Git-blob
and SHA256 verification. No Kyojin source is compiled into LIE by this audit;
no upstream runtime or dependency is installed. A later numerical port must
record its selected bodies and retain applicable copyright notices.
[Review, transfer limits and manifest](docs/GLM53-KYOJIN-AUDIT.md).

The dense Q8 prefill port selects the original `DenseF16GEMMKernel`, tiled
`W8A8BlockedWmmaGEMMKernel`, both Q8 activation quantizers, F16 helpers and MIT
license from owned LIE/Qwen source SHA c814538c, based on Gufo f783fedb.
`config/glm53-qwen-dense-port.json` pins every selected file;
`tools/prepare-glm53-qwen-dense.py --verify` reproduces the tracked all-false
Q8 specialization, removing inactive attention/SSM/mHC branches and arguments.
Its Q8 loader, F16 accumulation and stores remain verbatim. C17 owns shape
policy, resources and graph dispatch; private HIP launch/validation imports no
upstream executor or model state. Original weight bytes remain unchanged,
while activation arithmetic changes. Operator passes and model output drift
are reported separately. [Source, evidence and limits](docs/GLM53-DENSE-Q8.md).

The opt-in chunk-KDA F16 Q/K/V experiment retains the original Q4_K Q/K
weights and Q8_0 V weights. `tools/prepare-glm53-q4k-kda-half.py` checks the
recorded Gufo MMQ source hash and generates a build-local overlay with an
F16 write-back specialization for dense Q4_K Q/K; the ordinary F32 MMQ
specializations retain their bodies. `src/models/glm53/w8a8_port.hip.inc`
retains a first-party copy of the pinned Q8 numerical body and adds a distinct
F16 output epilogue for V; the mHC epilogue is not reused. Kyojin's pinned
`gated_delta_net.py` motivates the producer/consumer boundary, but no Kyojin
EXL3 kernel or stored weight format is imported. Q8_1 packed activations and
F32 recurrent history remain owned and unchanged. F16 narrowing may alter
outputs. The original-model 16K comparison found no demonstrated throughput
gain and divergent output IDs; the latter remains a separate diagnostic.
The generic build default and explicit selected profile remain OFF.

The compact expert prefill port selects four small files from the retained
owned LIE-Q2 snapshot based on independently pinned Gufo f783fedb: the original
`RoutedF16GEMMKernel` body, its F16 helpers, the power-of-two row packer and MIT
license. Full source/extract hashes are in `config/glm53-qwen-routed-port.json`;
`tools/prepare-glm53-qwen-routed.py` reproduces/verifies those selected bytes.
The snapshot includes LIE numerical changes and is not described as pristine
upstream. No foreign DS4 source, upstream executor, model state or allocator
is imported. The initial selected body added a negative-tile sentinel guard, original
GLM clamp/SwiGLU expression and an unused-constexpr annotation. First-party C17
plans and private HIP composition admit FF2048 and build bounded maps without
a host count transfer. Only IQ2_XXS and Q2_K specializations are instantiated.
Original model weights stay unchanged; F16/scaled activations change arithmetic.
GPU fusion comparisons pass while independent synthetic threshold failures and
original-model output divergence remain preserved. No no-degradation claim.
[Actual source integration, results and limits](docs/GLM53-ROUTED-PREFILL.md).

The decode selection correction reuses the existing partial radix selector
derived from independently pinned Gufo f783fedb, already attributed in
`index_select_batch.hip.inc`. Its numerical body and the original score body
remain byte-identical. Only the first-party C17 dispatch and checked private
composition are added; no new upstream file, format or dependency is imported.
Fourteen new GPU comparisons and one complete-model continuation pass the
specified byte/ID checks. [Exact scope](docs/GLM53-DECODE-INDEX.md).

The vector/map lifetime correction adds first-party host overlap validation and
an exact-wrapper C++17 launch-spy fixture. Existing first-party byte-range
helpers move verbatim into a shared private include; no upstream numerical
code or dependency is imported. Selected15 vector/6 matrix files, stored formats,
C17 model graph and numerical equations remain unchanged. Native validation
does not qualify GPU retirement, model quality or speed.
[Host-only correction and evidence](config/glm53-vector-map-qualification.json).
# GLM numerical ports

K128 decode also uses the already-selected original Qwen Q8 vector and Q8_1
quantizer. First-party guards admit the actual Q8 K128 exception to K256-only
constraints; C17 binds original F_B/G_B roles in DECODE. No upstream subset,
stored format, numerical body or executor is imported. Native phase/failure
controls pass; four operator cases compile and remain unrun. New low-rank
activation/model quality remains unqualified.
[Provenance and host-only scope](config/glm53-decode-lowrank-qualification.json).

The decode head composition reuses the same selected original Q8 vector and
Q8_1 quantizer already compiled in LIE's Qwen projection module. First-party
C17 exact phase/shape binding and private HIP launch/identity-ID guards map
64 distinct Flash head rows to their stored Q8 weight channels. No additional
upstream source, quantization format or numerical body is imported. Original
F32 head activations now use existing Q8_1 arithmetic only in the opt-in decode
candidate; independent model quality remains open. The existing fixture adds
eight prepared actual-shape cases, compiled and unrun under the GPU hold.
[Provenance and host-only scope](config/glm53-decode-heads-qualification.json).

The decode expert composition directly instantiates the same selected original
MMVQ IQ2_XXS/Q2_K vector bodies and Q8_1 quantizer. No additional upstream source
or numerical transformation is imported. First-party C17 shape/phase/publication
policy and private HIP launch/guard policy bind eight device-selected slots,
shared gate/up input and distinct down columns. Original uncapped Qwen gated
epilogues are not instantiated; Flash retains its original clamp and ordered sum.
The15 vector/6 matrix files, prefill graph and stored formats remain unchanged.
Source and compiler controls record nine numerical bodies/resources with
equivalent metadata/type names; actual coupled GPU/model quality remains open.
[Provenance, source and host-only receipt](config/glm53-device-decode-qualification.json).
The first-party existing numerical fixture prepares seven synthetic coupled
decode cases against those original vector launches, with independently decoded
FP64 sampled dots conditional on actual packed activation bytes. No new
upstream source, benchmark tool or model format is imported. The fixture
compiles but remains unrun; it establishes no GPU/model numerical acceptance.
[Fixture source and compile-only scope](config/glm53-decode-fixture-qualification.json).
The subsequent prefill publication correction is first-party C17 cancellation
policy and a native test-only identity link wrapper. It imports no numerical
source and changes no stored format, selected kernel or GPU dispatch.
[Native regression and correction](config/glm53-publication-qualification.json).
The later mixed-phase coverage changes first-party native mocks only; it imports
no numerical code and changes no production C17/HIP/ABI. Persistent mock handle/
frontier checks do not qualify actual device state or model arithmetic.
[Shared-frontier host scope](config/glm53-phase-state-qualification.json).

The BF16/mHC batch slice reviews Qwen SmallGemm token grouping in the owned
pinned Gufo kernels.hip.cpp and Gufo DeepSeek's HC scheduling at f783fedb.
It adapts grouping/fusion/vector access while retaining LIE's original BF16/F32
FMA sequence, zero-initialized collapse,20-pass split and separate RMS.
No new upstream code subset, allocator/model executor or weights are imported.
The shared split include expands to the saved original control source exactly.
The receipt records exact source/extract hashes and excludes the differing
Qwen lane*4 dot, Gufo fused RMS and initial-product collapse.
[BF16/mHC source association](config/glm53-hc-batch-qualification.json).

The Flash per-head Q8_0 batch projections use the same selected Qwen MMQ
and D4 activation-quantizer numerical bodies described below. No additional
upstream source is imported. LIE-owned C17 plans and private launch policy
bind head-channel and token strides, K512 grid padding and buffer lifetime;
they do not import an upstream graph, allocator or global cache.
The exact selected15 vector and6 matrix files remain hash-verified.
[Host-only head projection qualification](config/glm53-heads-mmq-qualification.json).

The added --mmq-only mode uses the existing first-party numerical fixture.
Its CPU stable-map enumeration and packed-input format references are independent
test code; no additional upstream implementation is imported. Full grouped/
head outputs compare to separate launches of the same selected original kernels.
Sampled FP64 dots preserve Q2/Q4 rounded half products and original sum/minimum
fields, conditional on supplied activation packing. They are not an independent
quantizer or full-model oracle. All15 vector and6 matrix files remain unchanged.
The only new production behavior refuses unaligned F32 output views before
packing; model graph, resources and numerical template bodies remain unchanged.
[Host reference and compiled, unrun GPU comparisons](config/glm53-mmq-numeric-qualification.json).

The DSA full-state comparison and corrected binary16 helper are first-party
synthetic test code. No additional upstream implementation is imported.
Existing scalar scoring/pooling/attention, batched pool/tail numerical bodies
and selected Qwen sources remain exact; only the private DSA typed-buffer
alignment validation changes. CPU address checks are separate from compiled,
unrun original-GPU control comparisons and actual model quality.
[Source association and host-only evidence](config/glm53-dsa-state-qualification.json).

The paired Flash attention body is a first-party adaptation of the already-owned
original Flash arithmetic. Owned Qwen head-pair scheduling and independently
pinned Gufo DeepSeek shared-KV head groups are reviewed mechanisms; their full
WMMA/online/sink/mixed-cache equations are not copied into Flash. No additional
upstream subset is imported. Selected Qwen source and scalar Flash control
remain byte-identical; the receipt records reviewed reference hashes and the
new prefill-only source/launch. Actual numerical/state/quality and performance
are unqualified. [Exact provenance and limits](config/glm53-attention-pairs-qualification.json).

The prefill index score body is a first-party adaptation of the already-owned
Flash128-lane F32 reduction. Qwen's cached-key/F32-ranking mechanism is reviewed
first, then pinned Gufo DeepSeek's per-wave head scheduling. Their differing
four-head FMA,64-head float4/weighted reduction and narrowing WMMA equations
are not substituted. No new upstream subset is imported. The receipt records
reference/source hashes, preserved scalar controls, rounded-product compiler
checks and the compiled, unrun non-finite/full-state fixture.
[Score source association and limits](config/glm53-index-scores-qualification.json).

New reference selection follows LIE/Qwen → Gufo (including the DeepSeek antirez
port) → kyuz0/ds4 `main-gfx1151`, exclusively for GLM5.3-Flash. The records below
preserve actual historical code origins; they do not redefine that priority.
The initial kyuz0 revision4738e702 audit remains read-only evidence. Three
Flash-specific KDA prefill numerical kernels are now separately selected below.
See `config/glm53-reference-policy.json` for pinned hashes and
Flash variant/call-site checks. Ordinary/full GLM is outside the target scope.

The explicit, not-yet-qualified Qwen projection candidate selects quantizer and
MMVQ bodies from the independently fetched Gufo revision
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. Two scoped LIE-Q2 changes
are replayed as hash-bound patches: fractional IQ2 vector arithmetic in
`vecdotq.hpp`, and IQ2/Q2 vector dispatch in `mmvq.hip.cpp`. Their exact output
hashes match the retained `q2-curve-source.json` receipt and the first-party
October 9 integration evidence. The other selected bytes remain upstream or
first-party as declared in the manifest. Gufo's vendored numerical tier derives
from llama.cpp `5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a` (MIT). The generic
four-row body is the retained first-party LIE Q2 implementation; its fixed Qwen
dimension launcher is not copied. Exact source/extraction hashes, line ranges
and upstream notices are retained in `config/glm53-qwen-quant-port.json` and the
selected source directory. `tools/prepare-glm53-qwen-kernels.py` materializes or
verifies that bounded 204637-byte numerical subset. No upstream executor, loader,
context implementation, scratch pool, model type or graph scheduler is linked.
LIE owns buffers, stream, completion and the private C launch boundary.

The default-OFF layer-wise Flash graph now consumes the selected matrix and
KDA prefill numerical ports. Its new C17 planner/session policy and multi-token
launch wrappers are first-party extensions of the already-owned graph; new
pool grouping retains that graph's original Flash arithmetic. Gufo DeepSeek HC
source b527bf3c25c27d489ba15940b018f79954b0f3e93632a700c5a7d2036dd191b3
is a reviewed scheduling reference; its changed fused normalization is not
copied. Existing numerical notices and original upstream receipts remain.
Source/host scope is recorded in
[batch qualification](config/glm53-batch-prefill-qualification.json).

Prepared matrix groups and scoped maps extend first-party C17 planning and
launch bookkeeping. The selected Qwen quantization, MMQ and three-pass map
kernel bodies remain unchanged; no new upstream executor or numerical code
is imported. Qwen's retained prepared-input and compact-route launch sites
inform the reuse policy, while Flash retains its own epilogues and state.
Group/map layout, guard and offline host scope are recorded in
[prepared qualification](config/glm53-prepared-mmq-qualification.json).

The separate matrix subset now preserves the same qualified Qwen tier's WMMA/
MMQ device templates, tiled activation quantizer and stable three-pass routed
map kernels. Exact extracts/dependencies, six selected files/224749 bytes,
MIT notices and hashes are in config/glm53-qwen-mmq-port.json; materialize or
verify them with tools/prepare-glm53-qwen-mmq.py. The vector dependency closure
is reused without changes. Global scratch growth, upstream host launch policy,
context/pool and executor are excluded. qwen_mmq_layout.c owns the bounded
workspace in C17; qwen_mmq.hip.cpp owns only the private numerical launch.
Compilation and host layout tests are not GPU/quality/performance acceptance.
The existing GLM session has not yet switched to this tiled prefill path.

These original IQ2_XXS/Q2_K/Q8_0 kernels retain their Q8_1 activation preparation;
unchanged weight bytes do not imply identical arithmetic to GLM's scalar F32
baseline. The default session does not dispatch this candidate. Original-model
quality and matched performance qualification remain required. Selected Gufo
code is additionally covered by `Copyright (c) 2026 gufo contributors` and the
same MIT permission/disclaimer below; upstream `LICENSE` and `VENDOR.md` remain
unchanged in the materialized subset.

`src/models/glm53/kda_kernel.hip.inc` retains the KDA decode kernel from
[antirez/ds4](https://github.com/antirez/ds4/blob/b1b4ea03645434423e5cb4f39818fdc075e49825/rocm/ds4_rocm_glm.cuh),
commit `b1b4ea03645434423e5cb4f39818fdc075e49825`. The extraction receipt
is `config/glm53-kda-port.json`. The new C boundary and GPU resource wrapper
are LIE-owned; no upstream model executor, CPU forward, loader or service is imported.

kda_prefill_kernel.hip.inc adapts three numerical kernels from
[kyuz0/ds4 main-gfx1151](https://github.com/kyuz0/ds4/blob/4738e702dbb1eeba2a3296b9bbd153e586a76f70/ds4_rocm_glm.cuh),
pin4738e702, lines802–963. config/glm53-kda-prefill-port.json records exact
source/extraction hashes and the Flash graph's call site. LIE/Qwen's GDN does
not implement KDA, and the retained Gufo source has no KDA; this is the recorded
third-level Flash gap. Only preparation, causal recurrence and output kernels
are copied, using the existing helper definitions and caller-owned F32 buffers.
No ds4 tensor, mapping/allocator wrapper, host launcher or model graph is copied.
The initial006fb3b8 extraction retained all arithmetic. The subsequent
source correction groups the query's inverse norm and fixed128-head-dimension
scale before multiplying the query, matching the retained original decode
expression. This one F32 association change is recorded separately; all other
prefill numerical source and the existing decode kernel are unchanged.
The existing KDA GPU fixture prepares whole/split suffix output and persistent
state comparisons against token-wise decode; it is compiled, not run.
Prefill/decode full-state parity and
original-model qualification remain unproven; arithmetic from a different
execution form is not automatically byte-identical. The MIT notice below applies.

The original-format GPU projections and DSA/mHC equations follow this same
pinned upstream. `iq2_grid.inc` is the selected256-entry IQ2_XXS codebook from
`ds4.c`; `config/glm53-projection-port.json` records its exact source/hash.
`numeric.hip.inc` and `dsa.hip.inc` are private numerical implementations; the
C17 layer/session graph is LIE-owned. No complete upstream executor is imported.
All selected constants/ports remain covered by the notices below.

Upstream license:

```text
MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
