# DGX Spark engine port

The original-GGUF client now carries explicit PREFILL/DECODE mode from its
C17 runtime through48 layers, PLE, dense/expert dispatch and final head.
Q8 prefill uses an unsplit K chain at any row count; decode retains split-K
and eligible clusters. A final one-token prefill chunk remains prefill and
bypasses decode capture. Numerical GPU checks and an original-model2048+1/TG4
functional run pass; original-reference quality and phase-specific performance
remain separate gates. A confirmed gain in either phase selects only that
phase's optimized path, keeping the other qualified baseline. See the current
[implementation and qualification record](PROGRESS.md#dgx-spark-antirez-qwen38-path--october-12-2026).
Decode now also retains F32 routed/shared down outputs through the ordered
eleven-slot HC sum, rounds the branch once and applies one BF16 residual FMA.
Its16 independent source-CUDA comparisons pass within42 HC GPU cases, as does
the2048+1/TG4 functional model transition. Prefill retains the preceding BF16
down storage. The subsequent HC ABI3 correction adopts the source eleven-slot
combination and BF16 residual FMA for prefill too. All42 plain/fused cases now
compare against the generic Spark CUDA kernel; changed prefill rounding changes
the functional checkpoint IDs. Neither component correctness nor the functional pass
qualifies a PP/TG gain or original-reference model quality.
The next expert-decode increment adapts source N32 warp units, two register
stages and direct paired epilogues to original IQ2/Q2 blocks. It removes the
padded activation/raw-block/output shared staging while preserving all four
prefill numerical bodies. Phase-specific GPU oracles, odd/two-byte alignments,
a65535-row grid-stride/invalid-ID fixture and the2048+1/TG4 checkpoint pass.
PTX confirms no shared staging instructions or local spills; compiled static
shared allocation remains1024 bytes per new entry. The subsequent optional
grouped16 decode adapts source route-item/quad mapping and exact-kernel
occupancy capacities, prepared once by the C runtime before capture. It is
selected with `--expert-decode grouped`; direct decode remains the default.
All23 grouped/direct comparisons are bitwise equal and the2048+1/TG4 checkpoint
preserves all four preceding IDs. Prefill's four bodies remain byte-identical.
Grouped kernel resources are128/142/179 registers for IQ2/Q2/fused gate/up,
with8/0/0 stack bytes, zero local bytes and1024 static shared bytes. No shared
staging or local-memory instructions appear in the collected PTX.
This is numerical/functional qualification, without a decode-speed claim.

Eligible dense Q8 decode now adapts four K32 asynchronous stages and direct
register/ordered-cluster epilogues. Each original34-byte group has an aligned
32-byte asynchronous bulk copy and one bounded F16 header/tail read through
transient shared padding; resident weights are unchanged. The21 new-path and
24 retained-local-fallback comparisons are bitwise exact, as are cluster/
buffered cases including graph replay. Prefill retains its previous path.
At that checkpoint source16/32/64 row and split policy remained open. BM16 reports zero
stack; BM128 reports8/16 stack bytes, with zero reported LOCAL bytes. This
increment qualifies functionality, without a phase-specific speed claim.
The subsequent Q8 ABI6 adaptation closes runtime row/split policy: a caller
workspace selects source BM16/32/64, target160 column CTAs/minimum eight K32
groups per slice and N2560/K6144 split8. All three row tiles support clusters
and ordered buffered fallback. Runtime unsplit Q8 shapes borrow a four-byte
marker to select source policy; the no-loan API retains its local compatibility
path. All648 original-planner comparisons,61 independent decode checks and
104 cluster/buffered cases pass. Prefill is unchanged. The model transition
passes with a changed final ID after split-order adaptation. Original-reference
quality and phase-specific speed acceptance remain separate gates.
The shared Q8 expert now optionally joins the IQ2 gate/up/SwiGLU and Q2 down
route launches. `--shared-experts separate|prefill|decode|both` selects each
phase independently; default separate retains the preceding shared dispatch.
All24 heterogeneous phase oracles and routed bitwise comparisons pass, as
does the original-model2048+1/TG4 case with both phases selected. Prefill uses
swizzled register MMA and two encoded K64 stages; decode uses N32 warp units,
two register stages and native-scale K32 dot/FMA. It removes five separate
shared calls when active, without repacking the resident Q8 weights. New
decode resource costs and deliberately changed shared accumulation order are
recorded in PROGRESS; numerical success alone does not select a phase for speed.

The reference branch `feature/dgx-spark` starts from `develop` and incorporates
qualified checkpoint `07427b1`. Its owned C17/CUDA text engine executes all 48
original layers through the shared session/generation/physical-token benchmark
path. The
[latest complete-model comparison](DGX-HC-FUSION.md) qualifies small-row HC
fusion but establishes no throughput gain. GPU sampling, graph replay, native
batching and tokenizer/production HTTP binding remain; HTTP still uses the
transitional Gufo provider. This engine is the implementation reference for the
Qwen3.8 Spark path. This branch now has a bounded read-only C17 GGUF header and
tensor reader plus a Q2 profile catalogue for the 48 autoregressive layers.
The catalogue checks the Antirez Q2 metadata, layer schedule, hyper-connection
inject tensors, routed IQ2_XXS/Q2_K geometries, QSA/GDN roles and PLE descriptor
while leaving payloads encoded and the 102 GB BF16 PLE table file-backed. It
also validates the 256K context, RMS epsilon and RoPE base. It exposes typed
device views carrying each tensor's GGUF format and dimensions through LIE's
shared pinned source/direct-reader path. The CUDA weight owner plans and uploads
selected AR tensors in their original encodings through the existing two-slot
O_DIRECT/fallback flow. Dense Q8_0 matrices remain Q8_0; F32/F16/BF16 auxiliary
tensors and HC injection remain in their source formats. Q2 applies only to the
routed IQ2_XXS/Q2_K experts, and the binder rejects those expert formats on
dense operands. A transactional binder maps resident views into all 48
preallocated HC/GDN/QSA/MoE descriptors and PLE Q8_0 key/value projections plus
its BF16 convolution weight only after the whole schedule and encoding map
validates. GDN convolution/norm are bound as BF16 and recurrent vectors as
F32, matching the existing GDN validator. HC mixer formats remain
model-declared exceptions; all five active QSA projections require Q8_0.
The weight owner now classifies TensorFold cscale from all 48 attention HC
norms and uploads the resulting F32 gamma values in a separately budgeted arena.
The binder supplies derived HC/head/QSA/PLE gamma views while retaining original
encoded weights. Workspaces remain caller setup. A direct Q8_0 CUDA
matmul and a typed Q8_0/BF16 projection bridge now consume the resident bytes
without affine4/Q2 repacking. The Q8_0 kernel now retains its four-row small-M
path and selects a sixteen-row tile for M>=16 to reuse decoded weights across
larger prefill batches. Its CUDA parity test passed on `.158` for M=1/4/15/16/17/33,
odd output width, and both F32/BF16 results against an integer oracle. This is
synthetic operator correctness only. Full-model Q2 forwards now run on Spark at
2K/32, 8K/32 and 64K/1 (including a 64K prompt with 256K cache capacity), but
one sample per configuration does not qualify numerical parity or stable
comparative PP/TG performance.
Small-row HC decode now has its own Qwen path: it fuses norm/down and up/mix
while reading dense Q8_0 weights in place and retaining optional F16 injection.
Other valid HC formats and larger row windows keep the separate operators. Its
isolated CUDA test now builds and passes on Spark (NVCC 13.0.88, SM 12.1), with
exact synthetic output parity for injected and no-injection cases. This does
not qualify full-model numerics or performance.
The shared
state/cache implementation now accepts the validated 48-layer schedule and
256K context through model-specific planning and create calls, including
dynamic attention-cache growth. A direct Q2 expert projection primitive now
reads original IQ2_XXS/Q2_K block bytes through a typed tensor view; its C17
contract checks extents, spans, and aliasing, and its CUDA path flags invalid
expert IDs before results can be published. The IQ2 codebook is from the
hash-verified upstream GGML file recorded in `third_party/gufo-source.json`.
The dense bridge also dispatches F16/F32 auxiliaries directly in their source
formats and accepts rank-one vectors such as the separate shared router. The
router path projects the 512 routed logits and separate shared logit, packs
them in model order, and invokes LIE's deterministic top-10 plus shared-sigmoid
selector through a dedicated CUDA target. The Qwen4Exp FFN subgraph now
composes typed HC norm/down/inject/up/mix readout, Q8_0 routing and shared
projections, fused routed IQ2_XXS gate/up plus BF16 SwiGLU, per-route Q2_K down,
shared-slot packing and grouped HC write-back. Routed gate/up and down now
compute four output rows per CTA while reusing the input activation; this
reduces launch-grid rows fourfold without repacking the original expert bytes.
For multi-row prefill, a grouped route map is now shared by the IQ2_XXS gate/up
and Q2_K down kernels; each CTA reuses a decoded weight across four routes and
restores their original route positions. Single-row decode keeps the direct
path. Host contracts cover route-map scratch and launch geometry. The CUDA
candidate is included in the successfully compiled Spark runtime closure. Its
dedicated grouped-versus-direct GPU test now passes on `.158` (1/1), with
bit-identical synthetic IQ2_XXS gate/up and Q2_K down outputs. This checks
isolated operators, not a full model forward, and claims no speedup. The readout
consumes original
source encodings. Prefill retains all11 BF16 down outputs and the preceding
Metal-derived rounding boundaries for routed sum, shared sigmoid/product,
branch, injection product and residual add before producing ordered PSS groups.
Explicit decode instead retains F32 routed/shared down outputs, combines all11
route weights with ordered F32 FMAs, rounds once and uses the source CUDA BF16
residual FMA. This phase-specific path is selected through HC grouped ABI2.
The C17 enqueue path uses caller-owned workspaces with checked cross-stage
aliases on one stream. A recurrent GDN
subgraph now binds the four separate dense projections, packs their BF16 rows into the
TensorFold GDN input layout, runs the existing CUDA GDN chain, and applies the
source-typed output projection. The dense Q8_0 weights remain encoded Q8_0;
the subgraph accepts only the BF16 convolution/norm and F32 recurrent vectors
consumed by the existing GDN kernels. A state-window binder now attaches the
active shared-state ticket's recurrent/conv ping-pong banks, sparse KV/index
cache planes and PLE tail banks to the 48-layer descriptors, and sets context,
row count and GDN decode/prefill mode for that window. The binding is staged
and commits only after the ticket, state geometry and every cache extent pass.
A single-branch HC write-back now applies the same
BF16 injection/residual boundaries and ordered PSS sums to recurrent or
attention outputs. A C17 recurrent-layer entry point now composes attention HC
readout, GDN, single-branch write-back and the complete FFN subgraph for the
36-layer recurrent schedule. A QSA attention branch now projects the five
separate Q8_0 matrices, packs their BF16 rows into TensorFold's 13,952-column
layout, and composes preparation, block pooling/scoring, selection, attention,
gate and the Q8_0 output projection. Long prompts use the retained 256-row QSA
windows and compact attention partials from the Spark path. A C17 layer wrapper
now composes HC readout -> QSA attention -> guarded single-branch HC write-back
-> the full FFN/MoE subgraph, carrying the attention gate fault as sticky status
through both HC write-backs. A C17 decoder scheduler now validates and enqueues
the 36 recurrent and 12 QSA layer compositions in metadata order on one stream,
inserting the PLE subgraph before its metadata-declared layer. It enforces one
shared mutable H/PSS pair across all layers. The host contract fixture checks
layer order, PLE position and rejection of schedule, stream or PSS mismatches;
the original-weight binding fixture verifies all 48 recurrent/QSA mappings,
the Q8/Q2 split, exact GDN/PLE source formats and transactional refusal. These fixtures do
not run model math. A direct token lookup now reads Q8_0, F16, BF16 or
F32 rows in place and emits the BF16 four-stream activation without repacking
the table. The final HC readout reuses the same kernels with injection disabled,
then projects through the typed vocabulary matrix. A C17 forward composer binds
embedding and head weights from the loaded owner and submits embedding -> 48
layers/PLE -> finish; prefill may select the final row explicitly. A new C17
static graph initializer constructs the validated 36 recurrent + 12 QSA
per-layer descriptors and sizes persistent per-window storage. The device owner
still supplies launch geometry and binds weights, active state and transient
scratch through their existing owners.
The graph-storage owner now allocates the persistent device spans from one
shared CUDA arena, provides pinned host rows for the SSD PLE gather, and loads
the 32 RoPE frequencies using the original F64 power then F32 conversion.
Caller-owned pinned host buffers remain required for the PLE stage. The device
WORDS plane comes from the workspace arena with a lifetime spanning upload to
the scheduled PLE layer.
The state-bound helper plans physical IDs and submits the bounded SSD gather,
then binds a successful result to the forward descriptor only when its state
generation and row geometry match. The forward now queues
an OR of embedding, PLE, per-layer recurrent GDN, all MoE statuses and the
separate QSA gate statuses into one completion word for state sealing (98
sources for this profile). QSA gate status stays separate because the later
MoE kernel resets its own sticky word. Within each MoE, routed Q2 down now
accumulates faults into the gate/up sticky word instead of clearing it. The
state-bound submit binds/enqueues
and seals that result, or seals failed bind/enqueue attempts as cancelled work.
Its nonblocking poll discards failed windows and drives accepted state/cache
commit through completion. A C17 runtime owner now ties together dynamic state,
the graph-storage and workspace owners, asynchronous PLE gather, complete
forward and state commit. It exposes committed final logits or performs the
original BF16 GPU argmax and reads back only the winning index. It retries only
when the bounded PLE queue reports explicit backpressure and preserves SSD
callback errors. The recurrent GDN wrapper now ORs nonfinite
candidate recurrent state, convolution state, and the final output row into a
sticky word; the full-forward composer resets each recurrent status in stream
order before any model work. Host contracts cover reset ordering, workspace
growth, and queue backpressure. On 2026-10-11 the Spark runtime target and its
complete CUDA dependency closure compiled successfully; this is compile
evidence only. The isolated physical-token `synapse-lie-bench
--backend antirez-q2` executable now builds on Spark and its CLI help passes;
the Q2 checkpoint now passes the client's header-only profile gate at 256K.
The HC norm binder accepts TensorFold's flat `[hidden*streams]` source vector
as well as the equivalent grouped shape. A `--plan-only` mode emits the
validated memory plan and exits before reading weight payloads. The benchmark
now admits device plus host bytes against one combined budget when CUDA reports
an integrated device, keeps the two limits independent on discrete GPUs, and
passes only the remaining device headroom to the runtime workspace owner, so
scratch growth cannot reuse bytes already admitted for weights, state and host
staging on the shared pool. Resolved observed memory defaults are now carried
into runtime creation as well as planning, avoiding a zero-budget startup refusal
when the user omits explicit caps. The Spark plan-only runner returned exit 0,
but an SSH timeout during artifact collection leaves its
numeric JSON pending. No weights were loaded. On 2026-10-11 the first
exclusive-model performance trial attempted 2K physical prefill and 32 output
tokens at context 4096. Its memory plan passed, but resident weight startup
exited 3 because a borrowed, length-delimited GGUF tensor name reached a
NUL-terminated lookup. The lookup now recognizes its own catalogue pointer, and
a focused CTest passes locally in normal and ASan/UBSan builds; Spark rebuild and
the repeated model run remain pending. The supervisor retired the process group
and released its lease. Postflight was 39 C, 0% GPU utilization, no compute
clients, fans at step 0/12. No trial record or valid PP/TG result was produced.
See the [attempt receipt](../evidence/qwen38-antirez-dgxspark/qwen38-model-perf-smoke-20261011-r1/summary.txt).

Follow-up full-forward diagnostics: after fixing the router span, the r3
forward exposed a grouped-HC binding issue; commit `ce09bf05` fixes the 513-logit
workspace and readout aliases. r4 stopped before remote execution because SSH
timed out. r5 then built and passed the 2K prompt / 32-token context-4096 plan,
but exited 3 at QSA attention validation with `Invalid attention span`; no
inference trial or performance data was emitted. The model file's stat stayed
unchanged, owned processes were retired, and postflight observed 49.3 C and
fan step 3/12. The span validator now reports the failing field and byte
geometry. The exact r5 archive and command ledger are retained in
`evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r5/`. Full
forward and PP/TG results remain pending.

The r6 log identifies the cause: the tiled attention buffer covered 256 rows
(3 MiB), but the post-attention gate requires all 2048 rows (24 MiB). The
workspace now allocates that shared output slot using the full gate-input
extent; each attention tile writes into its own window. The focused decoder
workspace test passes in Debug and ASan/UBSan. r6 itself predates this fix and
is retained as a diagnostic failure, not a performance measurement. A new
full-forward smoke is still required before measuring PP/TG.

r7 confirms the full-row output fix passes validation and exposes the next
descriptor gap: tiled QSA score, selection and attention positions still
pointed at the static state cursor rather than tile control. The workspace
binder now retargets those per-tile stage positions while keeping preparation
and whole-cache pooling on the true state cursor. Debug and ASan/UBSan
workspace-binding tests pass; r7 stopped before inference output, so this is
not a performance result. The next full-forward smoke determines whether the
QSA branch now composes through the gate.

That smoke subsequently reached a series of final forward-only contract gaps:
the status combiner's CUDA source limit was 96 although the full graph submits
98 words; the runtime's typed argmax reducer omitted its required completion
guard; and active GDN rows were not copied into the nested GDN core descriptor.
The r18 run fixes the last binding and records a full model trial on `.158`
(2,048-token prefill, context capacity 4,096, 32 output tokens). CUDA build,
the memory plan, inference and result validation all exit 0. The single smoke
reports 59.83 prefill token/s and 10.43 decode token/s; it establishes a working
forward path, not a comparative benchmark or numerical qualification. The
[complete run receipt](../evidence/qwen38-antirez-dgxspark/qwen38-forward-smoke-20261011-r18/summary.txt)
retains raw JSONL and supervisor observations. Longer contexts and reference
comparison remain open. The same validated binary then passed an 8K physical
prefill with 256K cache capacity, 2K chunks and 32 output tokens: 54.73 GB
integrated planned memory, 39.64 GB scratch headroom, 58.49 prefill token/s and
10.60 decode token/s. This is a capacity-plus-8K smoke, not a 256K-long prefill
or a comparative benchmark. See the [r19 receipt](../evidence/qwen38-antirez-dgxspark/qwen38-context-256k-prefill8k-20261011-r19/summary.txt).
The same binary also completed a physical 64K prefill at 256K capacity in
1120.38 s (58.49 token/s), with all 30-second fan/GPU monitoring checks clean;
the synthetic IDs and single cold sample do not establish quality or a stable
performance claim. This exercises 64K actual input rows, not just cache
capacity. The [r20 receipt](../evidence/qwen38-antirez-dgxspark/qwen38-context-256k-prefill64k-20261011-r20/summary.txt)
retains the inputs, raw timings and closure checks.

The PLE-overlap runtime's first full forward stopped before a trial because the
post-workspace state bind had left the vocabulary head borrowing an empty HC
normed span. Rebinding after workspace setup refreshed that alias. Corrected
r3 then completed the matched 2K/32 smoke and a physical 64K prefill at 256K
capacity. The 64K trial took 1060.72 s (61.78 token/s), versus r20's 1120.38 s
(58.49 token/s), an apparent 5.3% latency reduction in these individual runs.
The sample count is one per build, so this is a promising observation, not a
stable or causal performance result; numerical quality is also unqualified.
The [r3 64K receipt](../evidence/qwen38-antirez-dgxspark/ple-prefetch-overlap-model-r1/collected-64k-r1/qwen38-antirez-dgxspark/runs/qwen38-ple-prefetch-overlap-64k-20261011-r1/outcomes.txt)
and raw 2K receipt are retained with the source/build evidence. The unused
faulty r2 build was removed after that run (65,112,121 bytes); r18 and r3 were
retained at that checkpoint. A later disk cleanup removed the r18, r3 and
experimental H2D executables after archiving their results.
See the [cleanup receipt](../evidence/qwen38-antirez-dgxspark/build-cleanup-20261011-r3.log).

The generation loop drives this runtime in source, with input tokenization
external. Greedy sampling
no longer copies vocabulary logits to the host; decode includes the GPU reduction
and synchronization needed to fetch one token ID. HTTP integration is also
incomplete. The grouped prefill operators have synthetic GPU numerical parity,
but full-model numerical validation and repeated model-scale throughput
measurement remain open. The separate HC-fusion test remains operator-only;
the r18 and corrected r3 receipts confirm end-to-end trials but not stable comparative
PP/TG behavior. CPU
contract tests
cover the scheduler, embedding formats, no-injection HC readout, head binding,
forward submission order and four-row Q2 launch geometry; they establish no
CUDA numerical parity. The PLE
table remains
file-backed, and its CUDA subgraph accepts gathered BF16 table rows, applies the
original Q8_0 key/value projections, PLE gate and dilated convolution, then
writes a separate candidate tail. A C17 active-window stage now derives
physical PLE row IDs from state history and submits one bounded asynchronous SSD
gather. The runtime queues embedding and layers before the metadata PLE layer
while that SSD read is in flight. Gathered rows are uploaded on the compute
stream before PLE and the remaining layers; pinned gather rows stay borrowed
until transfer completion. A separate-stream H2D experiment measured 1059.977 s
versus 1060.723 s on the same-stream r3 path (0.07% lower latency); one cold
sample per build showed no measurable additional gain, so that experimental
stream was removed. The useful prefix-compute/SSD-gather overlap remains.
Multi-window PLE slots remain open, and PLE tail publication follows accepted
state commit.
The separate MTP predictor is excluded. The metadata layout follows the
[GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md),
the tensor names follow the [official Qwen4Exp mapping](https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/tensor_mapping.py),
and block sizes follow [ggml's definitions](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h).
MTP/vision belong to another fork. Source, builds and evidence remain in
persistent linked worktree and isolated remote capsules.

The [DS4 GPU interface](https://github.com/antirez/ds4/blob/main/ds4_gpu.h)
is a read-only architecture reference: its C ABI uses opaque device tensors and
file-range descriptors, keeping activations, KV state and scratch under GPU
ownership across inference commands. LIE follows that boundary with C17-owned
contracts and lifecycle plus CUDA-compiled numerical operators; no DS4 runtime
code is imported. DS4's [Qwen3.8 notes](https://github.com/antirez/ds4/blob/main/docs/QWEN38_FLASH_NEXT.md)
also describe the Q2 resident-weight and SSD-backed n-gram split that this
profile needs to preserve. Its [Qwen GGUF conversion recipe](https://github.com/antirez/ds4/blob/main/gguf-tools/README.md#qwen38-flash-next)
keeps ordinary dense projections at Q8_0 by default, exposes explicit HC and
indexer types, and selects Q2 only for routed experts. This Spark Q2 execution
path requires the Q8_0 indexer variant supported by that recipe.

The [TensorFold extraction](TENSORFOLD-EXTRACTION.md), [C17 shard/affine4 loading](WEIGHTS.md)
and [numerical qualification](CUDA-QMM.md) document earlier stages. The platform
preparation records below describe those stages; they are separate from current
complete-model generation evidence, general quality and performance acceptance.

## Platform facts and consequences

NVIDIA lists GB10 with a 20-core Arm CPU, 128 GB unified LPDDR5x and 273 GB/s
memory bandwidth. GB10's compute capability is 12.1. Sources:
[hardware guide](https://docs.nvidia.com/dgx/dgx-spark/hardware.html),
[compute capability](https://developer.nvidia.com/cuda/gpus).

The NVIDIA build guide uses CUDA architecture `121-real` and recommends CUDA
13.0 or newer for the described cross-build route. Those are future numerical
provider settings, not switches that turn the current HIP provider into CUDA.
Source: [NVIDIA build guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/compilation.html).

Shared physical memory is one budget: model buffers, active state, RAM prefix
checkpoints, I/O staging, driver workspaces and the OS compete for it. Do not add
host and device free memory as two independent pools. NVIDIA also warns that
`cudaMemGetInfo` does not account for all reclaimable memory. Admission must
retain both observations and explicit accounting rather than treating either
number as a memory-fit guarantee. Source:
[UMA guidance](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/optimization.html).

Unified system memory does not make every CUDA allocation coherently CPU/NIC
accessible. NVIDIA documents that the relevant GPUDirect RDMA paths are not
supported on Spark and requires capability checks. Keep completed host staging
for SSD checkpoints; do not assume GPUDirect Storage, RDMA or SSD-backed active
KV from the presence of ConnectX-7. Source:
[CUDA porting notes](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html).

ARM's weaker memory ordering makes synchronization part of qualification. The
current core uses pthread mutexes and C atomics; an x86 pass does not establish
ARM race freedom. Do not introduce volatile-based synchronization or extra
threads as a portability fix. Source:
[memory ordering](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/memorder.html).

## Existing build boundary

The headless C17 core already avoids protocol and GPU libraries. The opt-in
Gufo provider uses HIP device copies/quiescence, ROCm BLAS and a Qwen recipe
fixed to `gfx1151`. The original pinned Gufo top-level build requires Linux
x86-64; its model target uses wave64, AMD builtins and inline ISA. A metadata
audit verified all 1019 original files against LIE's existing upstream manifest,
without modifying them. This is source provenance, not an ARM or GPU test.

`cmake/LiePlatform.cmake` now provides:

- Default `portable`: preserves the ordinary C core/protocol composition.
- Explicit `dgx-spark`: requires Linux AArch64, little-endian, LP64 and a compiler
  that actually defines the target macros. A processor label alone is refused.
- Explicit rejection of the pinned HIP provider/header check for the Spark
  profile; runtime builds also reject non-x86 Linux targets before dependencies.

There is no fake CUDA provider, no CPU model fallback and no unused public
platform ABI. The profile name is a target check, not proof that the host is GB10.
HTTP/bench behavior, engine scheduling, executor/state layouts and metrics are
unchanged by this build preparation.

## Prepared builds and checks

Presets configure Debug, GPU provider off, and at most two build jobs. Use
`host-core` / `host-core-asan` for editing-host fixtures. The ARM presets are
`dgx-spark-core`, `dgx-spark-core-asan` and `dgx-spark-protocol`; they use Unix
Makefiles so they do not depend on Ninja, absent from `.158`'s observed PATH.
They do not install dependencies or configure CUDA.

On an admitted ARM host with its existing compiler/dependencies:

```sh
cmake --preset dgx-spark-core
cmake --build --preset dgx-spark-core
ctest --preset dgx-spark-core
```

The protocol preset additionally requires the existing libuv/json-c/llhttp/curl
and crypto development packages. Native headless core checks now pass on `.158`,
including ASan/UBSan; the protocol preset has not been exercised there.
For the model-specific CUDA checks without configuring unrelated OpenSSL-backed
tests, set `BUILD_TESTING=OFF` and `LIE_QWEN4EXP_GPU_TESTS=ON`, then build
`synapse-lie-bench`, `test-qwen4exp-q8-dense` and
`test-qwen4exp-q2-grouped` and run their registered GPU CTests. These qualify
synthetic operators only. `make spark` configures and compiles the native CUDA
Qwen engine for SM 12.1 using the existing CUDA 13 compiler, with at most two
build jobs. It builds the headless physical-token client and does not execute a
model or build the HTTP server. The `dgx-spark-cuda` preset selects the same
engine profile. Ordinary CTest never launches GPU operators.

`tests/test_platform_config.py` checks wrong platform/provider combinations and
rejects a toolchain that merely labels the x86 compiler as ARM. It retains actual
configure exits, including expected nonzero refusals. The metadata inspector has
synthetic malformed/duplicate JSON, file/shape bounds, overlap, index membership
and Hugging Face symlink tests. No tensor payload is a fixture.

All local build/test commands in this fork use a thermal supervisor: at most
`-j2`, refusal/owned-child stop at 85 C or a lower sensor limit, no power/fan/clock
changes. A local pass is not ARM64, CUDA or model evidence. The verification
receipt is recorded in [PROGRESS.md](PROGRESS.md).

## Shared contracts for the SSD/core thread

Do not transfer the live-process RAM state domain to disk as stable identity.
Stable identity must include model/checkpoint representation, KV dtype and
packing, numerical provider/build and context/rotary profile. The CUDA affine32
and rotated-int8 KV paths are distinct from the current HIP GGUF/F16 layout.
Portable descriptors do not imply cross-provider payload compatibility.

Keep generic I/O/resource accounting in C17 and model row-ID/layout logic in a
model module. Prefix persistence writes complete immutable state; PLE SSD
access reads sparse immutable weight rows. Both may use a future shared bounded
I/O service, with different namespaces, identities and cancellation lifetimes.
GPU copies belong to the sole device owner, HTTP only translates requests/events,
and direct benchmark/chat/eval must consume the same core.

## Hardware coordination

On 2026-10-02 the operator explicitly dedicated `.158` to this worktree only.
This assignment supersedes the earlier pending ownership handover: main/Q2
thread acknowledgement is not a prerequisite for this fork's target work.
The existing `.157` leases remain host-specific and are not used on `.158`.

Fresh host/process/GPU/memory observations and a host-local nonblocking lease
still precede GPU execution, heavy I/O or remote GPU builds, preventing this
fork's own jobs from overlapping. Keep read-only model input and isolated,
persistent LIE source/build/cache/evidence roots. The existing TensorFold service
on port 8000 is the reference; preserve its configuration, local recipe edits
and writable cache. Dedicated hardware does not make its active workload a clean
performance baseline for a simultaneous LIE run, or authorize foreign process
termination, installation, tuning or deployment. Record coexistence or an
explicit reference lifecycle before attributing any performance result.

The inter-thread connector in this session currently fails at its saved local
endpoint; that communication fault is independent of `.158` ownership and does
not block offline development or properly admitted target work. Shared-core API
integration still needs compatible contracts and isolated changes.

The same-format index/shard reader, typed Qwen configuration, affine32 host
staging/packing and dense/grouped-expert CUDA primitives are implemented. The
native metadata probe accepts all 3747 tensors in the real 22-shard snapshot;
MoE gate/up/down also pass selected original-weight operator tests; the
[C17 composition](CUDA-MOE.md) now verifies the complete first-layer MoE branch
with the original router and all 513 expert entries. The
[DeltaNet state/operator port](CUDA-GDN.md) also passes native synthetic
continuation, accepted-prefix reconstruction and memory/race checks through a
C17 asynchronous composition. Its [original-weight branch](CUDA-GDN-BLOCK.md)
now includes both projections and model-specific loading with native numerical,
chunk/graph and memory/race checks. The [HC primitives](CUDA-HC.md) add C17-owned
normalization/readout/writeback with native synthetic numerical, chunk/graph and
memory/race checks. Its original HC weight binding and normalization-convention
detector pass native first-layer attention/MLP and final-mixer tests. The complete
graph includes attention/QSA/RoPE, GDN, MoE, HC, PLE and vocabulary head; original
text generation and small-row fusion are qualified separately from performance.
PLE uses a fixed C17 read pool and sessions support int8 KV. The full recipe
target still requires repeated matched long-context/concurrent measurements and
the remaining base-engine fast paths/client integration; MTP/vision remain with
the other fork.

## Original typed concatenated GDN projection

The Q2 runtime adapts the source packed qkv/z/b/a projection to the actual
mixed encoding: Q8 qkv/z and F32 beta/alpha. All four raw tensors share exact
adjacent slices of one45,547,520-byte allocation, loaded directly from file
ranges. Child views retain source encoding and extent. `--gdn-projection`
selects separate, prefill, decode or both, independently of shared-expert
selection. Runtime choices rebind after every graph bootstrap. The mixed path
uses one N16384 Q8 and one N96 native F32 projection plus a two-plane pack,
replacing four projections plus pack. A homogeneous Q8 group uses one N16480
projection directly. Core GDN/state publication, status and output projection
remain unchanged. Existing projected scratch remains; native-pair partials
are budgeted before allocation for both phases. Borrowed uploads and parent
retirement belong to the shared C17 core.

This adapts `src/cuda_qwen_collective_forward.c` at the recorded Spark pin,
using original-format dense operators. It does not establish source collective
controller, multi-sequence/tree GDN or complete parity. Ten focused host
contracts and actual CLI parsing pass normally and with ASan/UBSan. R1 passed
homogeneous Q8 GPU cases but refused actual-model fusion because its all-Q8
assumption was incorrect; that failure is collected and strongly closed.
The corrected mixed path passes all eight GPU shapes and both original-model
functional arms. Separate retains the previous four output IDs, while both
changes them, so functional success does not establish reference quality.
Independent PP/TG and quality acceptance remain open. Collection verifies24
artifact hashes,1,026 source hashes and119 parent link inputs; strong closure
releases the original lease06:11:04.298342 UTC with no future grant. Q8 split choice and native F32 dispatch can change accumulation.
Gains are selected independently per phase.

## Original packed QSA projection

The original collective-forward N13952 projection is adapted to the actual
five Q8 GGUF matrices. One raw parent allocation owns adjacent q/k/v/index-q/
index-k slices; exact original views remain available to the separated path.
`--qsa-projection separate|prefill|decode|both` selects one direct packed
projection independently per phase and from GDN/shared-expert policy.
Bootstrap, state/workspace binding and capture-copy descriptors carry the
selection; joint split scratch is admitted before allocation, and no new
worker, stream, weight conversion or resident copy is introduced. Existing
separate projection scratch remains reserved. Host contracts pass normally
and with ASan/UBSan. This new source path has no GPU qualification yet and
makes no speed or complete-parity claim.

## Q2 adaptation inventory — October 12, 2026

Reference: `feature/dgx-spark@89eb38d9`. This is a current source/binding
inventory, preserving the existing numerical checklist scope and numbering;
it is not a new percentage or a claim of whole-engine algorithmic parity.
The shared reference source is already present. The open work below adapts
its contracts and algorithms to the actual original-GGUF model.

| Already adapted and executed in the Q2 model path | Scope |
| --- | --- |
| Original weights and 48-layer binding | IQ2 gate/up, Q2 down, Q8 dense/shared, F16 HC, F32 auxiliaries, BF16 embedding/SSD PLE; explicit derived auxiliary casts. |
| Dense prefill | Q8/native Tensor Core paths, explicit phase even M1, unsplit Q8 K chain, source wider tiles and shape policy. |
| Dense decode | Original Q8 K32 integer dot/native scale FMA, four register stages, BM16/32/64 shape/split policy. |
| Routed experts | Original IQ2_XXS/Q2_K operands; fused gate/up/SwiGLU, source phase arithmetic, direct and optional grouped decode. |
| Quantized data movement | Direct lane decoding, activation XOR swizzle/ldmatrix, paired stores and bounded original block loads. |
| Prefill tiling | Dense128x128/grouped64x128, register weight reuse, two staging slots and12MiB L2 row bands. |
| Split-K | Ordered buffered reduction and eligible short-row hardware clusters with fallback. |
| Router and route plan | Deterministic top10/shared sigmoid and source route-item/occupancy scheduling. |
| Shared expert fusion | Heterogeneous IQ2/Q2 plus original Q8 shared routes; independent PP/TG selectors. |
| Hyper-connections | cscale, native F16 up/mix, ordered eleven-slot combination, BF16/F32 phase precision, within/inter-layer write/norm fusion. |
| Serial GDN | Existing convolution/recurrent chain and source-typed output; typed joint Q8/F32 input projection is optional per phase. |
| Serial/tiled QSA | RoPE/preparation, KV/index pooling/scoring/selection, attention/gate/output;256-row prefill windows. |
| SSD PLE | Exact physical n-gram IDs, original BF16 rows, bounded persistent read pool, prefix-compute/current-gather overlap, candidate tail. |
| State and cache allocation | Accepted window transaction/history, dynamic reserved KV growth and ordered capture invalidation. |
| Decode capture | Prefix/suffix graph cache keyed by state parity, cache capacity and context bucket. |
| Output head | Final-row vocabulary, GPU greedy argmax and omission of intermediate prefill heads. |
| Reactive owner | Nonblocking bounded PLE admission, I/O observation, GPU completion and accepted-state publication in shared C17. |

QSA joint input is adapted and host-checked, including its runtime selector and
original-weight parent allocation. A separate native multi-request adapter now
binds the five original Q8 projections, full-cohort QSA tables, gate and output
through the Spark AttnStep/multi-storage controller. The Q2 attention layer can
select that adapter as its cohort attention stage while preserving ordered
readout, HC write-back and FFN; a CPU contract verifies routing and decode-only
preflight. The runtime now invokes the cohort QSA, retained GDN cycle, joined
PLE gather, prefix/suffix compute and per-slot State commit adapters. Their
CUDA compilation, original-model execution and independent speed/quality
acceptance remain pending; host composition is not device qualification.

The C17 submit primitive now consumes an already bound decode cohort: one
compute enqueue, a shared GDN cycle seal and one completion seal per active
State. Enqueue/GDN-seal failures abort the cycle and fence all States as
cancelled; partial State-seal failures still attempt the remaining fences.
Its nonblocking poll checks the shared GDN event and every State event, reports
READY only after all retire, and continues draining States after an error. CPU
contracts cover submit and partial/error completion transitions. The runtime
now invokes the submit/poll/accept lifecycle and publishes accepted per-slot
logits. Partial MTP prefix acceptance remains unsupported by this State
lifecycle.

The C17 state binder now also joins active slot token windows and plans their
physical PLE row IDs in slot order with the exact model n-gram hash options.
Both outputs publish transactionally after every slot plans successfully. The
CPU fixture verifies joined token order, each per-slot PLE ID segment and
rollback on an invalid token. A cohort PLE stage submits the joined IDs through
the existing bounded SSD gather and retains State/gather identities and buffer
loans through H2D retirement; its CPU fixture checks the request and queue
backpressure. A result binder verifies the I/O witness, buffer identity and
all State generations before invoking the existing transactional cohort
compute preflight. The runtime now connects the decode path: it admits one
token per selected State, prepares/uploads QSA tables, starts and binds the
shared GDN cycle, uploads joined token IDs and enqueues the pre-PLE prefix
before submitting the joined PLE gather, then specializes the shared workspace
and submits/polls/accepts the collective forward. Successful completion
publishes one vocabulary row per slot in input order. `advance` keeps SSD
admission/I/O and GPU completion nonblocking. Joined
decode now queues embedding and pre-PLE layers before the SSD gather, then
queues the PLE-dependent suffix and seals the existing shared completion
frontier after the read retires. Prefix and gather use distinct pinned joined-ID
staging. This removes the prior host ordering bubble in source; actual device
overlap and its performance effect remain unverified. Per-slot cohort sampling
is now wired to the direct benchmark; production history/penalties/grammar,
CUDA-graph capture and mixed prefill/decode remain open. The C runtime passes
strict syntax checks and focused host contracts; full CUDA compilation,
original-model execution and performance/quality acceptance remain pending.

| Source integration status | Concrete behavior / remaining scope |
| --- | --- |
| [x] Cohort State/GDN admission (host contract) | Stable slot IDs, independent GDN bank parity, pending-row registration and shared cycle begin are implemented and CPU checked; decode runtime now invokes them. GPU acceptance remains pending. |
| [x] Recurrent layer-to-cycle binding | A transactional adapter maps the shared cycle/ticket and each layer's original convolution/A-log/dt-bias/norm weights to all36 recurrent descriptors in model order; decode runtime invokes it. GPU acceptance remains open. |
| [x] Cohort QSA table construction (host contract) | Active State KV loans, positions and capacities produce packed AttnStep host tables and per-layer multi-storage bindings transactionally; decode runtime now uploads them before forward. GPU consumption remains unverified. |
| [x] QSA table-to-layer attachment | A transactional binder checks all12 QSA ordinals, packed table layout and device extents, then attaches `multi_storage` to the matching attention descriptors; decode runtime invokes it. GPU acceptance remains pending. |
| [x] Joined token/PLE planning and gather | Active slot windows join in slot order; exact Antirez PLE IDs are submitted as one bounded SSD gather, with tickets retaining State/gather/buffer identity. |
| [x] Joined result binding and forward preflight | The I/O witness, gathered buffer and State generations are validated before transactional joined-compute binding. |
| [x] Shared forward submit/completion | One forward enqueue seals the shared GDN and every State; nonblocking poll drains every usable completion frontier even when another ticket is stale, and exposes READY only if all members validate and retire. |
| [x] Full-window accept/commit | GDN convolution acceptance and each State commit are sealed/polled together; a stale member does not prevent draining other commits. Partial MTP prefix acceptance is unsupported by this State lifecycle. |
| [x] QSA table upload primitive | The new helper validates exact packed extents, non-overlapping pinned HOST/device loans and queues integer, pointer and capacity H2D copies in order on the shared stream. Its CPU contract checks order, bounds, alias rejection and mid-sequence CUDA failure; after partial submission, the caller must drain before releasing any loan. |
| [x] Transactional QSA cohort preparation primitive | One entry point builds cohort tables, validates/attaches all QSA layer descriptors, and queues H2D before publishing the layout; on failure it restores prior layer pointers. CPU contract injects upload failure. Runtime invocation is connected; real CUDA consumption remains unverified. After partial submission, caller must drain loans and retire/abort the cohort. |
| [x] Runtime QSA preparation and consumption | Multi-slot runtime reserves and retains pinned HOST/device joined IDs, AttnStep arrays, capacities, per-State completion words, joined graph rows and per-slot head rows; decode admission invokes QSA preparation/upload, PLE/ID staging, and the collective submit path. CPU/syntax checked; device consumption remains unverified. |
| [x] MultiDecoder runtime orchestration (decode-only source path) | Runtime joins one decode token per selected slot, uploads IDs, overlaps the pre-PLE CUDA prefix with the SSD gather, then executes the PLE-dependent suffix, polls completion and commits all States; per-slot GDN parity advances only after acceptance. Device overlap remains unverified; mixed prefill/decode and CUDA graph capture remain open. |
| [ ] Transactional publication and client output | Runtime publishes per-slot logits only after cohort acceptance. The direct benchmark client now has a `--sessions` path that prefills independent States and uses collective decode plus slot-matched GPU sampling. Production HTTP/client binding, request history/penalties, mixed prefill/decode and end-to-end transactional error recovery remain open. |
| [x] GDN multi/pending cycle (source adapter; GPU acceptance pending) | Native original Q8/F32 projection binds into the unchanged retained front/tree/back owner, including full-cycle alias preflight, pending rows, accepted-prefix replay and convolution acceptance. Q2 recurrent layers pass their H/PSS, readout/FFN scratch and model weights through that retained-state preflight; the runtime now begins, seals, polls and accepts the joined cycle. Focused host fixtures cover cycle and recurrent-layer dispatch. GPU acceptance remains open. |
| [x] QSA collective decode (source adapter; GPU acceptance pending) | Original five Q8 projections bind to AttnStep/multi tables, independent per-slot positions, cache pointers and capacities instead of serial attention state. The 48-layer decoder checks each table's attention ordinal before enqueue, and the runtime prepares/uploads tables and invokes the collective attention stage. Host composition covers preflight and enqueue failures; GPU acceptance remains open. |
| [x] PLE next-piece futures (source binding; GPU acceptance pending) | Forecast raw active tail before current gather; exact U32-key depth-two cache; independent future/direct lanes and shared SSD gather pool. Four pinned outputs remain loaned through H2D/state completion. Runtime ABI6 and bench bind this path, with explicit off fallback. |
| [ ] Request prefix cache | Longest-match retention/fork/restore of complete recurrent/KV/PLE/history state, tied to Q2 request slots. Dynamic allocation itself is already connected. |
| [x] Request memory policy (C17 binding; collective GPU acceptance pending) | TensorFold admission, wait/termination, cache growth/finish and output-limit policy is restored under `lie_qwen_request_policy`, separate from LIE text-prefix cache policy. Collective sources bind it, and the benchmark client now uses the shared `lie_grammar_constraint_*` API. Host build passes for the collective client compile target; full model build and GPU acceptance remain pending. |
| [x] MultiDecoder GPU cohort sampling source path | Accepted BF16 logits rows are sent to the existing shared GPU sampler with one stream per cohort member, using that physical slot's immutable sampling profile and post-commit absolute position. Results return as slot/token pairs in caller cohort order; successful take consumes the accepted cohort. Strict syntax checked; device sampling and quality remain unverified. |
| [x] Direct benchmark cohort client binding | `synapse-lie-bench --sessions 2..16` duplicates one physical-token prompt into independent States, uses slot-selected next-chunk PLE forecasts during serial prefill, samples each initial row using its selected slot, then uses joined decode and the GPU cohort sampler. JSON reports the sampler profile, aggregate/per-session prompt counts and session-major outputs. Strict GCC/Clang host syntax passes; CUDA build, device execution, memory admission and quality remain unverified. |
| [ ] Complete sampling binding | Serial and cohort paths now use the shared GPU sampler, including temperature/top-k/top-p/min-p and seed with post-commit absolute positions. Request history/penalties and grammar integration with cohort picks still need wiring; XGrammar-enabled and CUDA acceptance remain pending. |

Text/tokenizer/request preparation and the Q2 provider for HTTP/direct client
selection also need integration; these are client/core bindings rather than
additional numerical kernels. MTP and vision remain assigned to the other
fork and are not claimed by this AR working set. Original-reference quality,
long-context and concurrent qualification remain acceptance work after source
binding, not additional source-conversion items.

| Documented unselected/reverted path to review | Current reason and scope |
| --- | --- |
| Dedicated PLE H2D stream | Reverted: prior single64K sample changed1059.977 vs1060.723s (+0.0703%); no established gain. Revisit with true next-piece staging, retaining current same-stream fallback. |
| Shared Q8 fusion in prefill | Implemented/qualified but not preferred: matched8K PP median633.060 vs635.365 (−0.36%). Decode-only candidate remains independently selectable. |
| Native64 SSD read participants | Available, default4: matched8K PP+0.073%/TG−0.988%, overlapping ranges; not established beneficial for that repeated-ID workload. Revisit workloads with more distinct rows. |
| N256 prefill variants | Component-qualified, not selected by default source shape policy. Current model uses dense128x128/grouped64x128. Model-scale phase-specific selection remains unqualified. |

The old scalar Q8 HC fusion and no-loan Q8 split compatibility APIs remain
available for fixtures/compatibility. Runtime uses adapted native F16 upmix and
workspace-selected source Q8 policy; they are superseded paths rather than
missing numerical optimizations. Source kernels with different quantization
must be adapted to actual Q2/Q8/native types; format differences alone are no
performance rejection criterion.

## Original BF16 PLE next-piece controller — October 12, 2026

`qwen4exp_ple_pipeline.c` reuses the shared Spark `read_ahead` and `io_pool`
controllers, adapting only the row key and single BF16 gather plane. It copies
exact physical U32 keys, caches two eligible futures in four physical slots,
keeps evicted reads alive until actual completion, and serializes whole SSD
gathers on the original shared mutex. It borrows the direct dispatch queue,
table and pinned outputs. Owned future dispatch, lazy helpers, scratch, keys,
queue metadata and maximum512KiB worker stacks are admitted before startup.
No extra numerical owner or compute stream is introduced.

Runtime ABI6 supports next-chunk forecasts computed from the active window's
raw newest-first tail, preserving EOS segment resets without publishing state.
Forecast submission precedes current gather; optional pressure skips only the
forecast. Current I/O remains mandatory and nonblocking. A successful result
must match the exact active output extent and retains its exclusive loan through
GPU/state completion. Decode suffix captures include a pinned H2D source: when
read-ahead rotates that pointer, the runtime retires/recaptures the suffix.
Checked close retires unused futures and owned producers before freeing buffers.

Bench defaults `--ple-read-ahead on`; `off` retains the earlier single-gather
path for comparison. `--io-workers N` still bounds participants in each gather;
with read-ahead, maximum total I/O threads is N+1 (future/direct dispatchers
plus N-1 shared helpers), and there remains one numerical submission owner.
Helpers and the future lane live per runtime/trial, never per token. The plan
accounts four scratch/output slots and both dispatch stacks; trial JSON exposes
cache hits, current misses, duplicate forecasts and submitted reads. Waiting
for SSD uses the exposed notification FDs; CUDA forward still uses the existing
nonblocking state poll with a200us client fallback.

Focused real-queue/synthetic-reader and raw-tail/EOS fixtures pass2/2 normally
and with ASan/UBSan. Strict C17 runtime/client syntax passes using declarations
from the retained test CUDA stub. Evidence, including initial construction and
compiler failures with actual exit codes, is preserved under
`evidence/qwen38-antirez-dgxspark/ple-next-piece-local-20261012-r1/`. These checks
are not original-weight GPU execution, speed evidence or whole-engine parity.

## Joined decode cohort lifecycle — October 12, 2026

The host-side path now has explicit helpers for assembling active slot token
windows and Antirez PLE row IDs, staging the joined PLE gather, validating its
result against all State generations, binding a joined compute, submitting one
forward, and polling the shared GDN plus every State completion frontier. It
then supports full-window cohort acceptance and nonblocking polling of the GDN
acceptance frontier and State commits. Partial MTP prefix acceptance is not
supported by the current State lifecycle and is left to the MTP workstream.
Four focused CPU contracts pass normally and under ASan/UBSan with
`detect_leaks=0` (LeakSanitizer cannot run under this environment's ptrace).

This is still a library-level lifecycle, not runtime integration. Runtime must
wire admission through these helpers, upload and consume joined QSA tables,
publish convolution/KV/PLE/history state transactionally, and coordinate
rollback/commit. No native CUDA or original-weight test has been run for this
change, so it establishes host-side contracts only, not GPU correctness or
performance parity.
