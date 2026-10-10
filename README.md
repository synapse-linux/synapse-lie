<!-- SPDX-License-Identifier: MIT -->
# synapse-lie — Local Inference Engine

Current owner sequencing: [finish the patched MLX algorithmic source
conversion](docs/SOURCE-CONVERSION-GATE.md) before any further build, test or
benchmark. The 40/21 source-and-qualification checklist is not a conversion
percentage; earlier results below retain only their recorded scope.
The selected no-MTP HOST PLE prompt-failure recovery is now wired in the
C17 core and both benchmark clients. It is source-only and unbuilt under this
freeze; the complete failure-path and end-to-end import remain open.
The collective also guards reuse of each selected role's pinned staging
buffers with its prior event; callers retry readiness without blocking inside
the core.
Selected AR prompt-only and synthetic warmup read-ahead now start before
that staging wait. Admitted immutable-text mixed rounds stage decode, start
prompt read-ahead, then stage prompt. The remaining prompt-preparation
operation ledger stays open.

The owned C17/CUDA patched MLX text AR path has scoped original-weight
comparisons on dedicated `.158`: identical 2048-token outputs at physical 8K,
64K, 128K and 260095-token prompts against pinned TensorFold v0.6.1. At 128K
native/original prefill is 2138/2312 tokens/s and decode 26.91/30.97; at
260095 it is 1740/2034 and 25.92/29.40. The native runs used mapped RAM PLE
while the original used SSD PLE, so these are cross-storage observations, not
matched performance measurements. Intermediate numerical and repeatable
performance parity remain open. [Long-context receipt](docs/benchmarks/2026-10-09/mlx-current-original-long-464292c4.json),
[8K/64K receipt](docs/benchmarks/2026-10-09/mlx-current-original-group-464292c4.json)
and [remaining gates](docs/ALGORITHM-PARITY.md).

Current source publishes accepted GDN replay prefix/parity after the
ordered commit is queued, retaining its GPU fault result until checked
retirement. A second GDN cycle now owns separate controls, event and table
loans. After queuing the accepted commit, the collective may start the next
round on that second cycle while the first result remains owned; two completion
bridges feed one reactive FD. The active [1:1 roadmap](docs/ALGORITHM-PARITY.md)
records **40 checked, 21 open** source and qualification items, with all open
steps listed at the top. Its last checkbox update was `f9dbaa9b` on
2026-10-10; the later HC packed-FMA trial was rejected. The current
selected inference source builds as native CUDA `synapse-lie-bench` on `.158`,
and five focused HOST ownership tests pass in ordinary and ASan/UBSan builds.
The build receipt alone contains no original-weight, GPU fault or throughput result.
[Current build receipt](benchmarks/2026-10-10/mlx-selected-current-build.json).
A subsequent C1 collective 8K/256 original-weight smoke matches all 256 IDs
against the pinned-original output prefix; the remaining gates stay open.
[Smoke receipt](benchmarks/2026-10-10/mlx-selected-8k256-smoke.json).
The selected HC decode now stages its quantized B operands through shared
memory and `ldmatrix` as in the pinned path. The updated CUDA build and one
8K/256 C1 run pass, with all 256 IDs unchanged. Intermediate numerical,
multi-request and repeatable performance acceptance remain open.
[HC transport receipt](benchmarks/2026-10-10/hc-bshared-source-smoke.json).
Both benchmark clients now use the shared C17 prompt-fill continuation
decision, checked against seven pinned Python `_fill` boundaries. Mixed-request
GPU scheduling and timing are still open. `--stagger-after-first-output`
prepares the same delayed second-request arrival in the native comparison
clients and pinned Python wrapper; it has not yet been run against original
weights.
[Source receipt](benchmarks/2026-10-10/c1-fill-core-source.json).

The newer `f61688ac` build has one SSD-to-SSD 8K/2048-output correctness
comparison: every generated ID matches; native/original prefill is 2346/2068
tokens/s and decode is 27.70/32.75 tokens/s. This single run does not establish
repeatable performance or intermediate numerical equality.
[Matched-storage receipt](docs/benchmarks/2026-10-09/mlx-correctness-f61688ac-r1.json).

The selected attention-preparation source now uses paired SM121 rotary
multiply/FMA and BF16 conversion as in the retained original PTX. QSA pooling
uses the same paired source path, following its original RoPE expression. Both
compile in the `f61688ac` CUDA benchmark build, but still need generated-code
and numerical qualification; the historical rates above do not measure this
source. [Build receipt](docs/benchmarks/2026-10-09/mlx-source-build-f61688ac-r1.json).

The CUDA build now includes `synapse-lie-bench --backend modelopt --model DIR
--tokens FILE`: a physical-token, text-only, TP1, greedy serial client of the
shared C17 ModelOpt runtime. It reports planned context/memory and each
trial's prefill, decode and generated tokens as JSONL. `--context` admits a
requested window up to the checkpoint's native limit when memory fits;
`--chunk` or `TENSORFOLD_PREFILL_ROWS` selects 256..16384 prompt rows. The
client's `--kv-bits 16|8|4` selects BF16, INT8 or INT4 cache storage and
feeds the same mode into context admission and the CUDA State binding. The
client connects the header-only one-GPU weight estimate, capacity search,
mapped tables or opt-in `--ple-on-ssd`, cold loading, reactive I/O/GPU wake and independent serial
State. The complete CUDA benchmark executable compiles and links on the
dedicated `.158` Spark; original-weight numerical equality, memory fit and
performance remain pending.
The ModelOpt SSD selection uses the shared sixteen-worker sparse PLE reader,
skips whole-table startup reads and excludes mapped table pages from the
capacity estimate. The updated client also linked on `.158` from commit
`0d506d2e`; this is build evidence, without an original-weight run.
MXFP8 faces now resolve the pinned prompt GEMM versus lane GEMM predicate on
their resident scale bytes during cold preparation, before the warm prompt.
The optional `--prefill-fp8` path now selects E4M3 row quantization and the
original FP8 prompt GEMM for MXFP8/block-FP8 faces, with cold-prepared resident
group scales. The original BF16 prompt path remains the default; the block-FP8
head keeps its original lane matmul in either mode. Shared MoE faces retain
this FP8 precision choice in decode windows too. The CUDA build passes;
numerical acceptance of the opt-in path is pending.
The ModelOpt lane NVFP4/FP8, routed NVFP4 expert and FP8 prompt device bodies
match the pinned CUDA sources byte for byte; their LIE launch/dispatch wrappers
and the translated BF16/shared-FP4 kernels still require full source and GPU
correspondence.
The default BF16 ModelOpt matmul now queues three K64 staging groups for
aligned rows before its ordered WMMA steps, following the pinned Triton
`num_stages=3` source choice. CUDA compilation, numerical equality and any
throughput benefit of this change remain unverified.
The pattern-BF16 shared FP4 matmul now queues three K16 activation/weight
tiles on aligned inputs while retaining the original dot and split-K order.
Its packed-code path is unchanged; CUDA compilation, numerical equality and
throughput are still unverified.
Its C17 shape planner now applies TensorFold's three `split_for` shape
overrides at every row bucket, preserving the original FP4 slice count and
reduction order for prompt rows above 16.
The shared FP4 split-K reduction now also uses the original 1,024-cell,
four-warp launch geometry; numerical and throughput qualification are pending.
`tools/inspect-safetensors.py --tensor-headers MODEL_DIR` reads only bounded
checkpoint metadata and lists each tensor's dtype and shape, including FP8,
for the pending ModelOpt weight-dispatch audit.
The ModelOpt owner also exposes its CUDA completion notice/watchdog descriptors
for client-side `poll` alongside the existing shared I/O wake.
The C17 ModelOpt runtime owns that I/O/CUDA/model composition and lends its
serial consumer to the benchmark and future server clients. Server integration
and original-weight qualification remain open.

## ModelOpt serial prompt source

The C17 serial request now accepts a per-request sampling override. Its
prefill and decode samplers share that profile; unchanged profiles reuse their
GPU allocations, while a changed profile rebuilds only the idle sampler
owners before the prompt starts. This source path has not yet been qualified
against original-weight CUDA inference or matched throughput.

The serial path also accepts prepared grammar/mask and probability/capture
owners for a reply. It masks the first and subsequent text logits before
sampling, captures the selected token's raw logprob before releasing logits,
and advances grammar only after the selected token is accepted. These owners
use the model's existing CUDA queue; no extra inference thread is introduced.
This wiring still needs CUDA lifetime and numerical qualification.
The same prepared controls now reach kept-point, stop-point and resumed
text prefills, so prefix reuse does not silently bypass final-token masking
or probability capture.

The startup synthetic warm follows TensorFold's zero-token prompt,
one-token-early kept point, greedy first sample and State reset before client
loans. Serial requests lazily select an independent State and use separate
prefill/decode control with eager forward; they share weights, Buffers, scratch
and the CUDA queue with direct decode, which can still select graphs. Graph
capture qualification and GPU parity tests remain open.
Decode graph capture is now connected in source by row/parity/context key,
with eager warmup on a new key and replay on subsequent windows. Its CUDA
build, eager/graph equality and performance remain unverified.
Captured decode rows also retain their C17 layer bindings for the active
context bucket, avoiding a full host-side rebinding on each graph replay.
The model owner now runs startup warm before reporting ready: it captures
decode widths at both recurrent bank parities, then runs the synthetic prompt
and resets State. Higher context buckets can still capture on first use.

The C17 ModelOpt model owner now exposes a separate serial prefill consumer.
It resets the retained State on the shared CUDA queue, commits prompt chunks,
issues the next chunk's n-gram read-ahead and samples the final row's first
token. Prefill and decode borrow the same State only while their own window is
active. The text-only kept-point path now queues the original interior GDN
prefix/suffix, retained State snapshot and same-State resume with exact
prefix-token validation. Stop-point callbacks follow the original chunk
boundaries; callers own any durable copies of callback snapshots. A shared
CUDA cache-prefix primitive also copies accepted rows to a distinct State.
MTP, vision, caller construction of grammar/probability controls, CUDA
execution validation and performance parity remain open; source syntax alone
is not model-serving evidence.

The model owner also exposes a C17 serial autoregressive request controller.
It joins fresh prefill to one-row sampled decode, emits each token only after
its CUDA completion, and waits for the client to take that token before
submitting the next window. This is a text-only, no-MTP path; in-flight
cancellation, request-level grammar/collector construction and complete
OpenAI request semantics remain open.
It reserves `depth+1` context positions and caps the reply before prefill,
matching the original serial request limit.
A client can stop after taking any token, before the next GPU forward starts,
matching the original callback stop point.

ModelOpt text startup now has a C17 owner from cold weight and mapped-table
loading through serial CUDA resource initialization to prompt and sampled
decode consumers. The platform supplies the catalogue, CUDA memory and direct
I/O; complete request control and original-weight qualification remain open.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-cold-to-decode-ownership--2026-10-09).


The ModelOpt text path now has a C17 serial decode window consumer using the
shared CUDA sampler: forward logits are sampled at the original positions,
the first mismatched draft determines the accepted prefix, and State commits
on the same queue. Full model startup and request integration remain open.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-serial-sampled-window-consumer--2026-10-09).


ModelOpt serial inference now has a C17 resource owner for primary and lazy
serial States, shared decode/prompt Buffers, numerical scratch and GPU fault
collector on a shared CUDA queue. Its checked window binding feeds the
reactive serial flow; cold-loaded weights, mapped tables and client admission
are now joined by the model owner; client admission remains external. This is source integration,
not an original-weight GPU or performance qualification.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-serial-resource-owner--2026-10-09).

ModelOpt now has a C17 serial flow that waits reactively for n-gram table rows
and GPU completion around the same stage/compute/commit path. It exposes
completed, fault-checked logits for decode and the last prompt chunk;
intermediate ordinary prompt chunks expose only a same-stream queue descriptor.
The caller still has to connect prompt/request policy and clients.
Decode can now expose logits before the original accepted-prefix commit; the
flow observes that commit separately after sampling.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-reactive-serial-window-control--2026-10-09).

For ordinary full-keep prompts, the ModelOpt flow now queues the next chunk
after its pinned staging copies retire. The final CUDA completion checks a
sticky fault result covering the entire prompt before token publication.
This source correction still needs CUDA and original-weight qualification.

The ModelOpt single-window path now collects all GPU status words, including
each layer's retained MoE fault and prompt attention's sticky tile fault, into
one pinned result after the forward and accepted-prefix commit. Its outer
owner still has to observe GPU completion and reject a nonzero result before
exposing logits. [Scope](docs/ALGORITHM-PARITY.md#modelopt-completed-fault-boundary--2026-10-09).
The serial binder now obtains distinct PLE and attention status cells from
budgeted ModelOpt scratch, so later layers cannot erase earlier faults.
It also borrows prompt GDN's full-window work arrays from that scratch.
The status reducer's pinned and device buffers have a reusable C17 owner on
the shared memory queue; the model owner still needs to drive completion.

ModelOpt scratch now retains a separate GPU MoE fault cell for every decoder
layer. The expert numerical kernels and launch count are unchanged; the
single-window status collector now queues a check of every cell.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-per-layer-moe-fault-retention--2026-10-09).

The ModelOpt prompt attention binder now uses the State's actual HOST
position when setting each CUDA tile's cache end, matching the pinned Python
forward. Decode retains an optional context bucket. This is a source parity
correction, not a measured numerical result.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-prompt-attention-tile-context--2026-10-09).

The ModelOpt serial text source now has one C17 submission entry joining
ordered bind, nonblocking token/PLE staging, GPU compute and the accepted
State commit on the same queue. C17 helpers also derive the original n-gram
IDs from State history and tokens before starting the shared reactive mapped
gather or prefetch. The entry borrows an already-ready row result and an
admitted State/buffer window; success means queued work only. The remaining
outer owner must allocate and retain those resources, drive table futures,
inspect device faults and expose completed output to clients.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-single-window-source-submission--2026-10-09).

ModelOpt now has C17 source for the original one-segment serial
`forward.py::commit` order. Decode can replay a shorter accepted GDN prefix,
flip each recurrent bank and shift the convolution windows; both modes shift
PLE tail/history and advance DEVICE and HOST State position on the same queue.
The new scalar U32 write is a shared CUDA primitive. The outer model owner
must still drive the complete stage/compute/commit lifecycle and fault
retirement. [Scope](docs/ALGORITHM-PARITY.md#modelopt-serial-accepted-prefix-commit-source--2026-10-09).

The ModelOpt TP1 text path now has a C17 binder for the complete ordered
single-segment decoder: resident HC and branch weights, attached PLE, original
State GDN/attention loans, default NVFP4 MoE, embedding and final mixer/head.
It derives RoPE from the resident model and checks the caller's attention and
PLE status capacities before indexing. This is source assembly only. The
prompt GDN now shifts its own convolution window before its projection buffer
is reused and flips that layer's State bank. The outer owner still must drive
staging, decode State/cache commit, GPU fault retirement and request
integration; kept-point cuts and multi-segment execution remain
open. [Parity scope](docs/ALGORITHM-PARITY.md#modelopt-ordered-tp1-serial-binding-source--2026-10-09).

ModelOpt now has a C17/CUDA staging source for original token IDs and
mapped n-gram rows. It copies selected rows through the existing pinned HOST
buffers to the matching GPU planes, supports segmented row offsets and uses
the staged CUDA event before buffer reuse. The outer ModelOpt owner still has
to drive these calls and complete the forward path.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-token-and-n-gram-row-staging-source--2026-10-09).

The shared C17 PLE I/O pipeline now accepts ModelOpt mapped tables and its
cold owner can drive their original check, map, scalar and prefetch order.
Reactive row futures are available to the future outer ModelOpt model owner;
GPU row staging and completed inference are still pending.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-mapped-table-cold-and-reactive-row-path--2026-10-09).

ModelOpt n-gram shard metadata now binds to the shared C17 mapped HostTable
reader for affine4, BF16, FP8 and NVFP4 tables. GPU row staging for inference
is still pending.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-mapped-n-gram-table-binding--2026-10-09).

The ModelOpt serial decode GDN now binds directly to the original State's
recurrent banks, convolution history and per-linear scratch. ModelOpt dense
attention also accepts the original absent QSA score buffer and short-cache
partial layout; a serial text binder connects State cache planes to its
numerical descriptors. A no-cut prompt GDN segment also binds the State with
separate prompt-sized Q/K/V/gate/beta/Y and convolution-tail candidate loans.
The outer State/cache owner and original-weight GPU
qualification are still pending.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-serial-state-gdn-and-dense-attention--2026-10-09).

ModelOpt now has C17 binders from the shared Qwen GPU buffers and its
numerical scratch to the BF16 embedding, HC readout, native face,
routed/shared MoE, PLE, GDN/attention branch faces and final mixer/head.
The original serial decode keeps BF16 MoE pairs (`moe_prefill=1`) even though
the GDN/attention and head steps are decode; the native binder and scratch
now preserve that independent choice through the deferred HC writeback.
They require one CUDA queue, check the original row window and reject a
head output that exceeds the logits allocation. Branch wrappers still need
caller-owned State/cache numerical descriptors and PLE needs staged n-gram
rows; this is source-level work, not a served or
benchmarked model.
One C17 assembler joins already-bound decoder layers to the shared embedding
and final step without submitting any GPU work itself.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-shared-buffer-binding-source--2026-10-09).

ModelOpt now has a separate C17 plan/owner for the GPU temporaries missing
from the shared Qwen State/Buffers layout: BF16 HC F32 down results and
partials, two disjoint MoE face banks, and prompt end-row/status buffers.
The owner also reserves distinct shared MoE gate/up, activation and down
outputs. It uses the shared CUDA memory queue and retains partial allocations
for checked close. It is not yet bound to a serving State.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-numerical-scratch-owner--2026-10-09).

The PLE binder consumes caller-staged n-gram rows, State tail and device
status words; it uses separate BF16 key/value projection partial banks.
The ModelOpt text backbone now has one C17 source-level `compute` entry from
staged GPU token IDs through embedding, every TP1 decoder layer and the final
mixer/head. It consumes the existing cold-loaded resident weights and caller
owned State/buffer bindings. This is still not a served model: State allocation,
completed fault enforcement and the outer request lifecycle remain to be connected.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-text-compute-source--2026-10-09).

The ModelOpt final text step now has a C17/CUDA source path for deferred MoE
writeback, prompt end-row selection, BF16 mixer and the native-format head.
Multiple prompt ends use a shared GPU row gather; the caller still owns
State/buffer binding and numerical fault checks after completion.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-final-mixer-and-head-source--2026-10-09).

The ModelOpt TP1 decoder now has a C17 source composition for one sequence:
previous deferred MoE writeback, attached PLE, attention HC, GDN or attention,
MLP HC, and routed plus shared NVFP4 MoE. It preserves the Python call order
and leaves the new MoE result deferred for the next layer. The outer model
still needs to allocate/bind State and buffers and call this composition.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-single-segment-decoder-order--2026-10-09).

The first complete ModelOpt text cold-load resource chain now has a C17
owner: one Reader, two-layer read-ahead, source/preparation scope, resident GPU
arrays and checked retirement. An attached ModelOpt table pipeline now supplies
n-gram map/prefetch; the outer model forward and serving binder remain open.
Local source syntax is the only current verification.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-cold-load-resource-owner--2026-10-09).

The shared CUDA resident store now owns persistent GPU arrays for native
model loaders. It supplies the ModelOpt preparation callbacks and retains
partial allocations for checked cleanup. The ModelOpt cold owner now binds it
with Reader, read-ahead and an optional attached table pipeline; no GPU run
has qualified this path.
[Scope](docs/ALGORITHM-PARITY.md#shared-cuda-resident-array-owner--2026-10-09).

The CUDA direct Reader backend is now available independently of the MLX
weight store for the coming ModelOpt cold owner. It retains the original
two-slot event/copy sequence on the shared memory queue; GPU behavior is
not yet qualified. [Scope](docs/ALGORITHM-PARITY.md#shared-cuda-direct-reader-backend--2026-10-09).

ModelOpt text weights now have a single C17 call order spanning calibration,
embedding, decoder/PLE layers, mixer/head and RoPE. The native Reader and
persistent owner still need to drive its required read-ahead/table callbacks;
it is not yet a loadable or served ModelOpt model.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-complete-text-weight-call-order--2026-10-09).

The ModelOpt attention branch now has a source-level composition around the
existing attention kernels. Prompt processing keeps the 256-row QSA/attention
window order, and native ModelOpt face formats remain selected. The complete
model owner and CUDA numerical qualification are still open.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-attention-branch-forward-source--2026-10-09).

The ModelOpt GDN branch now has a source-level forward composition: its
prepared dense faces surround the existing DeltaNet GPU numerical chain,
with decode convolution commit kept at the original later boundary. It
still needs outer-model segment dispatch and CUDA qualification.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-gdn-branch-forward-source--2026-10-09).

ModelOpt PLE now has a source-level BF16 forward composition alongside its
GPU weight preparation. The outer owner still needs to stage table rows and
invoke it; CUDA numerical and performance parity are unverified.
[Parity scope](docs/ALGORITHM-PARITY.md#modelopt-bf16-ple-forward-composition--2026-10-09).

The ModelOpt PLE cold-load source now verifies the original n-gram constants
on GPU and prepares its BF16 convolution/projections and F32 norms in pinned
order. Table mapping/staging, BF16 PLE forward and the outer model owner are
still to be connected. [Parity scope](docs/ALGORITHM-PARITY.md#modelopt-ple-cold-gpu-source--2026-10-09).

The ModelOpt source conversion now also composes the BF16 hyper-connection
read-out and the mixed MXFP8/block-FP8/BF16 shared-expert MoE path on CUDA.
The BF16 HC resident weight path now converts its down/up matrices and F32
norm in the pinned loading order, including F16/F32 source norms.
The same face loader now prepares ordinary GDN and attention projections
in their original storage formats and read order, including GDN's explicit
GPU channel selection. The outer ModelOpt model
owner and numerical branch forward remain to be connected.
The original per-layer GPU norm means and host scale/delta classification
also have a ModelOpt source path; the outer loader still must invoke it.
Global ModelOpt embedding and final mixer/head weight phases now have native
GPU preparation entries. RoPE is kept at its separate original post-head
point so MTP's draft-head phase can be inserted without reordering it.
The MXFP8 prefill face selects the original tile-4 prompt kernel only after
its one-time exponent check; decode keeps the lane kernel. These paths are
source-level blocks, not a working ModelOpt model: the outer loader and
forward dispatch remain unconnected, and no CUDA build or GPU parity test has
qualified them. [Current parity scope](docs/ALGORITHM-PARITY.md).

The sections below retain the source-port chronology; current status is in
`docs/ALGORITHM-PARITY.md` and `docs/PROGRESS.md`.

The ModelOpt BF16 embedding copy has a CUDA source path with a checked C17
GPU-loan contract. It has not been connected to the outer model forward or
CUDA-qualified. [Scope](docs/ALGORITHM-PARITY.md#modelopt-bf16-embedding-source--2026-10-09).

Prepared ModelOpt shared faces now have a C17/CUDA forward source path for
BF16, MXFP8 and mixed block-FP8/BF16 runs, including ordered `Concat`
column placement. This is not yet wired into the outer model forward or
CUDA-qualified. [Scope](docs/ALGORITHM-PARITY.md#modelopt-mixed-shared-face-forward-source--2026-10-09).

The plain ModelOpt NVFP4 MoE stages now have a C17 source composition that
queues their numerical kernels on a CUDA stream and returns pair outputs plus
weights for HC. It is not yet selected by the outer ModelOpt model forward,
and CUDA/numerical qualification remains pending.
[Scope](docs/ALGORITHM-PARITY.md#plain-modelopt-nvfp4-moe-source-composition--2026-10-09).

The shared ModelOpt expert's original Triton `_fp4mm` arithmetic has a CUDA
source translation and a C17 GPU-loan ABI, including the ordered split-K
reduction and intermediate BF16 SiLU round. The outer ModelOpt model dispatch
still needs integration, and the target has not been CUDA-built or numerically
qualified.
[Scope](docs/ALGORITHM-PARITY.md#shared-fp4-triton-arithmetic-translated-to-cuda--2026-10-09).

The pinned TensorFold grouped NVFP4 expert CUDA numerical body is now present
behind a checked C ABI. Its prefill route uses the original tile of 16. The
model forward has not yet called this GPU target, and CUDA/numerical parity
checks remain pending. The original shared expert's separate Triton `_fp4mm`
path now has the source translation described above. [Scope](docs/ALGORITHM-PARITY.md#nvfp4-grouped-expert-numerical-source--2026-10-09).

The original CUDA prompt GEMM for NVFP4/FP8/MXFP8 is also present without
Torch, with all six original tile choices and an independent C ABI. Its
numerical kernel matches the pinned source byte-for-byte; the model does not
call it yet. [Scope](docs/ALGORITHM-PARITY.md#nvfp4fp8-prompt-gemm-source--2026-10-09).

The pinned TensorFold NVFP4/FP8 lane matmul kernel is now present as a
Torch-free CUDA source behind a checked C ABI. The numerical kernel and FP4-to-
FP8 staging body match the original source byte-for-byte; the C17 contract
selects the original shape-based split-K and cluster/reduction route. This is
GPU numerical source, not yet model forward or CUDA-built evidence.
[Scope](docs/ALGORITHM-PARITY.md#nvfp4fp8-lane-matmul-source--2026-10-09).

The ModelOpt shared `face` source now preserves mixed block-FP8/BF16 runs as
ordered per-format GPU weights. It also accepts pure MXFP8, block-FP8 and
plain faces through one source contract; the later `Concat` forward source
consumes those runs. [Scope](docs/ALGORITHM-PARITY.md#modelopt-mixed-shared-face-source--2026-10-09).

Pure block-FP8 shared faces now follow TensorFold's two-stage weight path:
expand each checkpoint's 128×128 scale grid to F32 row/64-input scales,
concatenate projection rows, then pack fragment-order E4M3 bytes and F32
scale tiles. The outer model forward dispatch remains open.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-block-fp8-shared-face-source--2026-10-09).

The ModelOpt MoE weight route now also prepares the MXFP8 shared expert:
gate/up and down keep their original E4M3 fragment order, E8M0 per-32 scales
and 128-row padding. The composed source route loads router, shared face and
routed experts in order. The model forward remains
open; no CUDA build or inference result is claimed.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-mxfp8-shared-face-source--2026-10-09).

The ModelOpt MoE source now also prepares the router and plain BF16 shared
expert on the resident GPU queue. It preserves BF16 conversion, row-order
concatenation and the shared expert's identity-scaled FP4 bit-table layout.
The composed plain MoE route reads each routed projection's complete code,
block-scale and tensor-scale arrays before packing any projection.
The complete ModelOpt loader and outer grouped forward are still open; no CUDA
compiler or model run was available locally.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-router-and-plain-shared-source--2026-10-09).

The original ModelOpt routed-expert GPU weight layout now has C-ABI CUDA
pack and gate/up stack operations over resident checkpoint tensors. The
preparation owner obtains all routed projections from the pinned source,
builds the expert-leading arrays, packs them and publishes separate F32
scales. The complete loader, MXFP8 shared expert and grouped forward remain to be
connected; this source has not been CUDA-built or benchmarked.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-nvfp4-gpu-pack-source--2026-10-09).

The C17 ModelOpt single-rank text catalogue now selects pinned sources for
embedding/head, mixer, every decoder HC/branch/MoE and configured PLE shards
in the same model branch as TensorFold `weights.load`. It is metadata-only:
the resident CUDA loader and forward still reject ModelOpt until the selected
sources are loaded and executed. [Scope](docs/ALGORITHM-PARITY.md#modelopt-text-catalogue-source--2026-10-09).

The ModelOpt routed MoE now has a complete pinned-tensor binding for its
single-rank checkpoint triples and a C17 NVFP4 expert byte pack matching the
original 144-word blocks. The resident CUDA loader and grouped forward have
not yet selected these objects; this is source conversion, not ModelOpt
serving. [Scope](docs/ALGORITHM-PARITY.md#modelopt-nvfp4-expert-source--2026-10-09).

The ModelOpt single-rank dense weight catalogue now identifies BF16/F16/F32,
MXFP8 and 128x128-block FP8 linears and preserves `weights.py::face` stacking
order in pinned metadata. The loader and forward still need to consume these
bindings; ModelOpt serving and performance parity are not claimed.
[Scope](docs/ALGORITHM-PARITY.md#modelopt-dense-binding-source--2026-10-09).

The C17 configuration reader now distinguishes ModelOpt from MLX and applies
the original ModelOpt metadata defaults. The model catalogue still refuses
ModelOpt until its weight and forward routes are converted; parsing it is not
model serving. [Scope](docs/ALGORITHM-PARITY.md#modelopt-config-metadata-source--2026-10-09).

The first ModelOpt BF16 matmul primitive now has C17 planning and a CUDA
tensor-core source port with the original split-K and reduction order. It is
not yet wired into model loading or serving, and its generated numerical and
performance correspondence remain open. [Scope](docs/ALGORITHM-PARITY.md#modelopt-bf16-matmul-source-port--2026-10-09).

PLE affine4/BF16 table scales now include the original GPU F8_E4M3-to-F32
scalar conversion and host read. This closes that source-dispatch gap, pending
CUDA build and numerical acceptance; it does not complete ModelOpt or EXL3.

The loader now derives its outer and model-layer key prefixes independently
from the same embedding-key probes as the pinned TensorFold loader. All MLX
binding and read-ahead callers use those names; the MLX embedding still uses
`prefix + model.embed_tokens`, as in the original. This is source-only G5
progress. Alternative linear formats, full ModelOpt admission, EXL3 and TP2
remain open; benchmarks are deferred.
[Source correspondence](docs/ALGORITHM-PARITY.md#checkpoint-key-prefix-source-conversion--2026-10-09).

The source parity work also connects FP8 and NVFP4 n-gram table shards:
their original per-shard mapped gathers produce BF16 selected rows through a
256-entry FP8 LUT or NVFP4 code/block/global scale conversion. Serial and
collective use their existing BF16 staging/embedding path. The stored format,
effective mapped route and physical/final byte counts remain distinct. This
increment is unbuilt and untested; EXL3 table dispatch, ModelOpt/BF16 linears,
complete checkpoint admission and TP2/broader geometry remain open. Benchmarks stay
deferred until those algorithmic differences are resolved.
[Source correspondence](docs/ALGORITHM-PARITY.md#fp8-and-nvfp4-ple-table-source-conversion--2026-10-09).

The next source increment connects the original BF16 PLE table path: per-shard
mappings/gather, single-plane HOST/DEVICE staging, optional BF16-rounded scale
and the GPU group-sum kernel. It uses the shared C17 reactive pipeline.
BF16 remains mapped without future lookups even when SSD is requested; that
request still suppresses cold page prefetch/locking, as in the original.
This is source progress within G4, unbuilt and untested. EXL3 table
paths, alternative linear formats, TP2/broader geometry and numerical
correspondence remain open. [Source mapping](docs/ALGORITHM-PARITY.md#bf16-ple-source-conversion--2026-10-09).

The [current source gap matrix](docs/ALGORITHM-PARITY.md#current-remaining-implementation-gaps--2026-10-08)
now records source corrections for PLE RAM/SSD dispatch and concurrent staging.
Original/collective/serial MLX bench flows now default to SSD PLE; `--ple-on-ram`
selects mapped tables. SSD uses the original unique-row/1 MiB/16-worker read path, with
no whole-table warmup; mapped RAM retains current asynchronous gathers and
omits future lookups. Collective staging preserves individual stream segments,
IDs-first upload and all HOST planes before DEVICE copies. The shared C17
reactive owners retain their completion and cancellation contracts.
These changes are unbuilt and untested. Alternative checkpoint formats, TP2,
broader geometry and numerical correspondence items remain open; benchmarks
stay deferred until implementation parity is resolved. Rates and equal output
tokens do not establish 1:1. [Operation mapping](docs/ALGORITHM-PARITY.md#ple-storage-and-segment-source-conversion--2026-10-09).

The native AR path is integrated, but whole-engine source parity remains open.
The current [implementation-first criterion](docs/ALGORITHM-PARITY.md#implementation-correspondence-comes-first)
requires matching the original operations, precision, state and dispatch before
performance tuning. The previously missing four-bit KV branch now has native
quantization, preparation, attention, State accounting and client source wiring
through `--kv-bits 4`. The integrated benchmark compiles and links on `.158`;
KV4 tests remain deferred. The retained int8 benchmark results below do not
qualify KV4 or prove complete algorithmic correspondence. Numerical and
performance acceptance stay open.

Direct source comparison also identified an omitted optional PLE table scale.
The latest source binds `ngram_embedding.weight_scale`, preserves original
map -> GPU F32 scalar -> HOST read -> table prefetch order, and applies the
scale between two distinct BF16 rounding boundaries. Actual serial/collective
and graph descriptors carry it; missing scale selects the original unit path.
Original flat/nested table shard selection is included. These changes are
unbuilt and untested; validation remains deferred until source integration.
[Implementation mapping](docs/ALGORITHM-PARITY.md#ple-table-scale-source-conversion).

The native `synapse-lie-bench` at checkpoint `bbd09ed5` compiles and links on the
dedicated Spark (GCC 13.3 / CUDA 13.3, SM121, Release, two build jobs).
The native/original AR comparison now runs the actual model. Two concrete KV8
attention corrections restore all 248320 BF16 logits exactly after the retained
8192-token prompt and at its first two decode steps; the uninstrumented engine
also matches all 2048 generated IDs. In this one retained case, native/original
prefill was 2392/2208 tok/s and decode 28.6/33.0 tok/s. The latest focused KV8/HC
implementation changes retain all three full logit vectors and all 2048 IDs;
their uninstrumented observation is 2290/2208 prefill and 29.2/33.0 decode tok/s.
[Correction evidence](docs/benchmarks/2026-10-08/native-original-8k/decode-corrections.json).
The subsequent expert/attention single-CTA initialization correction removes
60 separate status-reset submissions per decode step by source accounting.
Its complete request retains all 2048 IDs, with 2306/2208 prefill and 29.45/33.03
decode tok/s: a 10.8% decode gap remains. These are single observations, not a
sustained speedup. [Initialization evidence](docs/benchmarks/2026-10-08/native-original-8k/status-initialization.json)
and [current acceptance checklist](docs/ALGORITHM-PARITY.md#current-acceptance-checklist).
HC down now also uses one-row register operands while preserving the original
normalization, ordered group sums and paired MMAs. All 2048 IDs and the first
three full logit vectors remain exact. Observed HC down GPU cost falls from
2.096 to 1.881 ms/token; the latest uninstrumented request records 2476 prefill
and 29.50 decode tok/s, still 10.7% below the retained original decode. The
0.16% decode difference from the previous observation is not a sustained gain.
[HC down evidence](docs/benchmarks/2026-10-08/native-original-8k/hc-down-registers.json).
The same executable now also matches all 2048 original output IDs after a
physical 65536-token prompt. This first matched AR pair records native/original
prefill 2407/2533 tok/s and decode 28.31/31.59 tok/s: prefill is 5.0% lower and
decode 10.4% lower at this point. The faster observed 8k prefill does not establish
general prefill parity. [64k comparison](docs/benchmarks/2026-10-08/native-original-64k/comparison.json).
Performance, repeated measurements and further context acceptance remain open.
See [progress](docs/PROGRESS.md) and the
[numerical receipt](docs/benchmarks/2026-10-08/native-original-8k/forward-diagnosis.json).
A bounded paired CUDA trace now localizes much of the decode gap to HC
upmix/down and attention kernels, plus longer intervals without GPU activity.
Both profiled requests preserve all 2048 IDs; these diagnostics do not replace
the uninstrumented throughput figures.
[Decode trace receipt](docs/benchmarks/2026-10-08/native-original-8k/decode-profile.json).
The source chronology below retains earlier compilation/test deferrals, now
superseded by the integrated build and the explicitly scoped model evidence.

Inference conversion now shares Triton-derived FP32 exp/division/sigmoid/SiLU
across HC, attention, PLE and routing, preserving the original BF16 boundaries
and original CUDA GDN/expert operations. Jinja/templates and text frontends are
separate client work; engine comparison uses identical prepared token IDs.
Normalization also shares root and inverse-norm helpers, retaining the existing
fused HC/RMS/PLE and separate preparation/pooling rounding sequences.
Source remains uncompiled/unrun; tests are postponed until functional integration.
[Numerical scope](docs/CUDA-TRITON-F32-SOURCE.md).
[Current source review](docs/CUDA-QMM-EXPERT-SOURCE-AUDIT.md) records matching
selected QMM/expert numerical bodies, explicit native guards and actual serial
dispatch choices; it establishes no current numerical or performance result.

The current source connects the complete native GPU cold loader to the serial
`synapse-lie-bench` client. GPU calibration precedes timed embedding loading;
original Reader/ReadAhead, separate current/next queues, two-layer events,
all typed GPU preparation, checked PLE mapping/startup, mixer/head/draft,
global RoPE and MTP now share one C17 coordinator. Unused keys, touched shards
and original cache-release points retire through their owned resources.
There is no CPU weight-packing fallback in this selected native path.
The source is uncompiled and untested: the owner postponed builds/tests until
functional integration is complete. Native table startup now creates separate
read-only shared words/scales/biases mappings, followed by each first-use whole
file for gather. Forward lock rollback retains its exact remaining interval on
unlock failure. Shared C17 capacity source now selects original header transforms,
serial/indexed geometry, startup/serving peak, context fit and table-lock room.
Native serial `--context` is the logical prompt/reply window; physical cache
capacity adds `depth+1`. Shared original idle workspace selection now supplies
2048 or 4096 prefill rows to the native serial resource/prefill path when no
explicit override is given. Conservative owner bounds remain diagnostics rather
than original capacity admission. Native GPU weights now retain independent
planes/parameters, transfer raw source cuts without a second copy and share
one global RoPE array through actual inference bindings. Graph capture now
selects the shared C17 original context, private pool, dedicated capture queue,
outer/context barriers and original instantiate flags; replay stays on compute.
Shared C17 original artifact input now selects actual marker, HF/XGrammar
TokenizerInfo and unchanged LSE cubin outputs in serial/collective client source.
Preparation and installed artifact acceptance remain work; no
whole-engine numerical or performance acceptance is claimed.
[Artifact input and ownership](docs/ORIGINAL-ARTIFACTS.md).
[Native loading contract](docs/CUDA-NATIVE-WEIGHT-LOADING.md),
[source scope](docs/CUDA-WEIGHT-READ-AHEAD.md).
[Capacity source and receipt](docs/CUDA-CAPACITY.md).
[Resident array ownership](docs/CUDA-RESIDENT-ARRAYS.md).
[Capture context and private pools](docs/CUDA-GRAPH-CONTEXT.md).
The current source audit corrects the engine graph-table estimate to the actual
`max(8,depth+1)` rows; original startup warm still uses `depth+1`. Builds and
tests remain postponed. [Reviewed correspondence and remaining work](docs/ORIGINAL-SERIAL-SOURCE-AUDIT.md).
The shared group32 QMM source now admits all twelve original prefill variants
and their padded-column copy bounds; selected model tile0 is preserved. Sources
and adapted controls remain uncompiled/unrun. [Current numerical source scope](docs/CUDA-QMM-PREFILL-V061.md).
QMM setup now reuses a bounded C17 registry owned by the shared CUDA memory parent
through serial/twin/MTP/collective projection bindings. Matching calls skip the
SDK setter; source is uncompiled/untested and no speedup is measured.
[Setup lifetime and extended ABI](docs/KERNEL-SETUP.md).
Grouped-expert preparation/admission/dispatch now also live in C17, and actual
model constructors reuse the same parent setup registry for three prefill
symbols. QMM, router and experts share one C17 CUDA setter; the conservative
envelope is now 81 of 128 entries including two retained decode capacities.
The shared C17 query core reuses exact occupancy/SM results per parent; entry
metadata grows and is admitted upfront. Numerical bodies and reactive ownership
stay. Source remains uncompiled/unrun; eager preparation and lifetime differences
are recorded in the [expert source scope](docs/CUDA-EXPERTS.md).
The original complete QMM fragment helpers and selected group32 decode body are
now aligned in source with v0.6.1. SM121 arithmetic is preserved; source remains
uncompiled/unqualified. [Decode correspondence and limits](docs/CUDA-QMM-DECODE-V061.md).
Separate HC normalization/mix now restore original512/128 and256/64 GPU block
geometry, with selected LOW320 vector4 activation and ordered SK32 reduction.
Shared numerical operators preserve C17 reactive ownership and HOST worker
counts. Source is uncompiled/unrun; [scope and deferred gates](docs/CUDA-HC.md).
Selected MoE routing now carries original NE512/TOPK10 constants and parallel
weight normalization. Standalone combination restores512/128 vector geometry;
actual model callers keep deferred HC blending. Source remains uncompiled;
[pipeline differences and deferred acceptance](docs/CUDA-MOE.md).
Router source now also restores compiler-inferred warp grids and stages4/3,
with three/two shared buffers and the shared C17 opt-in owner. Extended MoE
arguments require coherent rebuilds. Generated-layout and performance acceptance
remain deferred; [source mapping and remaining work](docs/CUDA-ROUTER-PIPELINE.md).
Router operand source now also uses compiler-inferred shared swizzle and x4
matrix loads and selected D2560/NE513 constants, preserving staging and ordered
MMA. It remains uncompiled/unrun;
actual generated-code and performance acceptance are deferred.
Preparation and QSA pooling now share the same RoPE numerical helper, retaining
the existing math binding and rounding. Actual compiler/range/FTZ correspondence
remains unqualified; [source scope](docs/CUDA-ROPE-SOURCE.md).
Preparation/pooling now also restore complete original partner reads and
independent normalization/BF16 boundaries before that rotary helper. Native
vector input preserves aligned4 loans and the existing score arithmetic/layout.
Source is uncompiled/unrun; [producer scope](docs/CUDA-ROTARY-PRODUCERS-SOURCE.md).
Selected PLE and attention now restore original compile-time model constants
and native serial storage selects the current BF16 chunk operand order used
by multi. Source remains uncompiled/unqualified; tests are postponed.
[Source changes and limits](docs/CUDA-PLE-ATTN-SOURCE.md).
Attention chunk source now prepares complete Q/K/P fragments, reads BF16 Q/P
with matrix instructions, restores BF16 shared sectors/P stores/transposed V loads
and prepares V before QK. KV8 retains its packed numerical order. Source remains
uncompiled/unrun; [matrix mapping and deferred gates](docs/CUDA-ATTENTION-MATRIX-SOURCE.md).
BF16 Q/K/V global vectors and two N32 K shared exchanges now also follow the
original PTX; softmax operation sequence is restored. KV8 now restores the
complete raw-code/scale conversions before final-register FP32x2 dequantization,
original vector Q/P reads and retired raw-space reuse for P. Its shared source
declarations decrease18432 bytes; compiled footprint and performance remain
unaccepted. Current generated/numerical acceptance stays open; builds and tests
remain postponed.
Current serial storage and multistream also share the complete original merge
producer, paired accumulation, denominator conversion and KV8 H32/output source.
Existing four-warp grids and C17 reactive ownership stay; source is uncompiled/
unrun. [Merge source scope](docs/CUDA-ATTENTION-MERGE-SOURCE.md).
QSA now also restores parallel histogram digit selection and full-position
cutoff bytes; common integer reductions/scans use parallel cross-warp trees.
Source is uncompiled/unrun; [selection scope](docs/CUDA-QSA-SELECTION-SOURCE.md).
Separate HC now uses complete four-channel producers; shared RMS restores
eight-channel producers/paired F32 math and stream add the original packed
BF16 addition. C17 reactive ownership stays; build/tests remain postponed.
[Source scope and original lowering](docs/CUDA-HC-RMS-PRODUCERS-SOURCE.md).
Fused HC prefill upmix now restores the full original MMA→BF16→blocked
conversion before gate/mix, with direct vector group sums. Fused write/norm
has complete producers and decode down/up retains selected original constants.
Source is uncompiled/unrun; [scope](docs/CUDA-HC-FUSED-SOURCE.md).
Fused write/norm now restores whole-tensor producer phases before blend,
normalization and reductions. HC retains rounded BF16 values for output and
group sums; [source scope](docs/CUDA-HC-PHASES-SOURCE.md). Tests remain postponed.
Decode HC now has complete normalized producers, selected GPI2 loops and
retained BF16 mix/group-sum transport. Padded activation sums use original
zeros; [uncompiled source scope](docs/CUDA-HC-DECODE-PRODUCERS-SOURCE.md).
The shared C17 core now contains native BPE/ByteLevel output decoding from
tokenizer metadata, original Unicode streaming windows and token-by-token stop
bodies. It is uncompiled/unselected; actual model metadata, prompt encoding,
templates and client integration remain open. [Decoder](docs/TOKENIZER-DECODE-SOURCE.md),
[streaming/stopping](docs/TOKENIZER-STREAM-SOURCE.md).
Original prompt-message normalization and the late-system template probe now
have shared C17 bodies, using the JSON parser/serializer extracted from grammar
input. Source is uncompiled/unselected; rendering, encoding and actual client
integration remain. [Scope](docs/PROMPT-MESSAGES-SOURCE.md).
Jinja/template and prompt encoding are separate chat/HTTP work; prepared-token
inference does not depend on their native completion. Eligible original HC
decode now binds resident tiled down/up weights and unpadded parameters, with
original internal-only XS/UP. This source is uncompiled/unrun and changes the
HC source layout; all consumers need a coherent rebuild. Reactive C17 ownership
stays. [Inference scope](docs/CUDA-HC-DECODE-TILED-SOURCE.md).
Selected HC now retains complete raw/B/A operand producers, N-first down
register repetitions, original launch axes and direct post-dot parameter/XS
reads. The selected executor now retains two outer GPI2 pairs of raw inputs,
normalizes H with SCALE at the current group and retires complete register
loans before g+4 slot refill. Declared scratch and prefetch policy are not
compiled footprint, installed scheduler identity or performance evidence.
[Current operand and staging scope](docs/CUDA-HC-DECODE-STAGING-SOURCE.md).
[Paired input executor and deferred gates](docs/CUDA-HC-DECODE-PAIRED-SOURCE.md).
Embedding now uses the original one-group/one-warp grid, and shared HC residual,
RMS and stream-add source retain selected original constants. These changes
are uncompiled/unrun; [scope and deferred gates](docs/CUDA-EMBEDDING-HC-SOURCE.md).

The earlier qualified serial loader selected the original C17 O_DIRECT Reader for raw
embedding upload: 64 MiB pieces, two pinned slots, alternating event reuse and
EINVAL-only buffered fallback. Its shared HOST/device byte-flow and retirement
controls passed, also with Debug ASan/UBSan. Complete native loading was outside
that checkpoint; whole-model performance acceptance remains.
[Conversion checklist](docs/ALGORITHM-PARITY.md#conversion-checklist-2026-10-08),
[loading contract](docs/CUDA-SERIAL-LOADING.md).

The earlier serial checkpoint selected shared C17 whole-table PLE startup during weight
loading. Temporary page buffers/readers retire before complete State; the
shared engine applies conditional best-effort page locks before graph warm.
Six focused HOST controls passed, also with Debug ASan/UBSan, at that checkpoint.
Current native weight read-ahead/GPU overlap, installed SDK/model and matched performance
acceptance remain. [Current loading scope](docs/CUDA-SERIAL-LOADING.md).

Earlier source checkpoints below retain their historical scope.

The serial client now uses shared C17 MTP load selection and the original outer
weight-loading order: embedding, decoder with attached PLE, mixer, head and MTP.
Checkpoint metadata stays intact; State plans use actual loaded presence.
Seven affected HOST controls pass, also with ASan/UBSan. Complete overlapping
cold loading and whole-model performance parity remain pending.
[Current loading scope](docs/CUDA-SERIAL-LOADING.md).

The shared C17 [original table-page helpers](docs/CUDA-SERIAL-LOADING.md) now
compile and pass focused HOST/ASan/UBSan controls. They preserve original
16 MiB buffered spans, bounded eight-reader policy and best-effort lock rollback.
Complete overlapping cold loading and real model/GPU parity remain pending.

The benchmark now selects the shared C17 serial engine with `--gdn-flow serial`,
including startup/warm, cached prefill, first output, AR/MTP and a lazy independent
no-draft twin. It reports original raw PP/TG windows, cache counts and actual
returned/committed outputs. Strict local Clang builds and 18 focused HOST CTests
pass, also with ASan/UBSan; real SDK/model/GPU and matched performance acceptance
remain. [Current client, controls and remaining gates](docs/CUDA-SERIAL-BENCH.md).

Earlier source checkpoints below retain their historical scope.

Earlier shared C17 source connects original serial startup (complete State,
graphs and synthetic warm/reset), primary cached prefill/first-token/AR-MTP
request selection and the lazy independent no-draft twin. Reply-specific profiles
can change while a fully queued final unused absorb stays model-owned; its guard
is observed at the next actual consumer without a new explicit fence. Actual
bench/client selection and grouped qualification remain. All new serial source
is uncompiled/unrun; no whole-engine parity or performance claim.
[Contracts and remaining gates](docs/CUDA-SERIAL-REQUEST.md).

Current C17 source connects the actual serial/MTP outer decode loop: original
initial draft, trimmed verification, full keep/grammar/output ordering, bounded
callback emission, returned versus committed prefixes and end-clock-before-final
absorb. Existing wakes/queue/bridge are reused; original device sync boundaries
remain. Startup/request/fallback source is connected as described above; actual
client selection remains before one grouped campaign. All new serial source is uncompiled/unrun;
no whole-engine parity or performance claim. [Scope](docs/CUDA-SERIAL-DECODE.md).

Current C17 source connects original serial absorb/chained draft with actual
mapped/unmapped confidence0 and original confidence packet/full top_k0. Lazy map
HOST transfer and zero-count unused head/source lifetime are preserved. The outer
decode source is described above; fallback, synthetic warm and client remain. All new serial source
is uncompiled/unrun; no new GPU/performance result.
[Source and gates](docs/CUDA-SERIAL-DRAFT.md).

Current C17 source connects original serial first-token/main-round mask,
sample_rows single ordering, direct raw capture, accepted-prefix commit and
grammar advance. Whole draft/decode/fallback, synthetic warm and client remain.
All new serial source is uncompiled/unrun; no new GPU/performance result.
[Source and gates](docs/CUDA-SERIAL-SAMPLE.md). Earlier checkpoint scopes follow.

Current unqualified C17 source connects original serial prefix lookup/branch
invalidation, four-key replacement, template marker decisions and cache-backed
prefill callbacks. The API preserves final-prefix reuse without markers;
real constructor/client, first-token/decode consumers and full warm remain.
All new source is uncompiled/unrun. [Scope](docs/CUDA-SERIAL-CACHE.md).

Current unqualified C17 source connects original fresh/resumed prefill, chunk/
stop/Cut decisions, clone-before-MTP order, shifted MTP, full commit and kept
callbacks. It returns original DEVICE clones before grammar/first sampling.
Request cache/consumers, synthetic warm and client adoption remain. All additions
are uncompiled/unrun. [Current scope](docs/CUDA-SERIAL-PREFILL.md).

Current unqualified C17 source adds original serial Cut/snapshot/restore and
accepted main/MTP cache-prefix copy. Snapshot order preserves lazy allocation,
pre-MTP clones and post-commit boundary copies; no KV clone or new HOST wait.
Full prefill/request prefix reuse, synthetic warm and client adoption remain.
All additions are uncompiled/unrun. [Scope](docs/CUDA-SERIAL-KEPT.md).

Current unqualified source adds serial MTP stage/compute/graph dispatch, original
absorb rewind/prefill/draft length order and consumer retirement. Graph warm runs
both recurrent parities/all main windows, restores cur, then warms MTP windows
on the existing queue. Full serial prefill/kept-state/request, synthetic prompt
warm/reset and client selection remain. All new source is uncompiled/unrun.
[Current scope and gates](docs/CUDA-SERIAL-MTP-WARM.md).

Earlier unqualified source adds original serial graph keys/buckets and actual
CUDA capture/replay/destruction to the shared C17 owner. Main decode selects
the attached cache after staging; private MTP compute supports the same cache.
Original startup warm, complete serial MTP/request adoption and client selection
remain. All new/inherited serial source is uncompiled/unrun; no new GPU result.
[Scope, SDK differences and remaining gates](docs/CUDA-SERIAL-GRAPHS.md).

Earlier unqualified source adds a shared C17 serial reactive owner with finite
family admission, exact original token/PLE stage and prompt read-ahead, bounded
numerical advancement, queued output loans and checked consumer retirement.
It uses original serial State/forward/commit and the existing queue/completion;
no new inference worker, compute queue or completion event. Independent twin
State still shares main/prompt scratch. Full prefill/kept-state/request adoption,
graphs, startup and client selection remain before grouped checks and actual
original-weight parity/performance. All new source/controls are uncompiled/unrun;
no new GPU result. [Source, ABI and remaining gates](docs/CUDA-SERIAL-CONTROLLER.md).

Earlier source checkpoint adds original default/prefix/file/ALL draft-head
selection and MTP depth0..15. ALL borrows the existing main head and retains
the original unmapped initial sampler on the same reactive queue/completion.
The actual CUDA benchmark exposes the options and resource plans. Dedicated
SingleEngine/twin and remaining initialization still precede grouped checks,
original-weight parity and repeated performance; there is no new GPU result.
[Source, contracts and input boundaries](docs/CUDA-DRAFT-SELECTION.md).

Earlier source checkpoint supplies shared C17 original structured request selection,
schema/choice normalization and tool-call refusal, with --grammar-fields in the
actual benchmark and cached compiler preflight in the model core. Original
CPython3.12.3 number parsing/shortest formatting is retained without a Python
interpreter. Existing reactive inference still owns its queue and completion.
Remaining configuration/single-engine source precedes grouped compilation,
sanitizers, original-weight parity and repeated performance; no new GPU evidence.
[Current source/ABI/provenance/acceptance boundaries](docs/GRAMMAR-REQUEST.md).

Earlier source checkpoint: unqualified source connects original grammar window/masking/advance to the
shared C17 collective/controller and actual CUDA benchmark. Per-model compiler
reuse is lazy; reply-owned masks use the existing queue/completion, with no new
inference workers/events. Source includes structured bench options and scoped
decode failure handling. Original wire-field/refusal and remaining configuration/
single-engine branches precede grouped checks; no compile/test/SDK/GPU or new
performance acceptance yet. [Current scope](docs/GRAMMAR-CONTROLLER.md).

Earlier source checkpoint: New unqualified source supplies the original separate Torch CUDA grammar mask
sequence and C17 reactive owner: unpack/cast/pad and original advanced gather,
invert, clone, masked fill and scatter. It preserves the original transfer HOST
frontiers using the existing completion, with final retirement covered by parent
sampling. No new event/queue/worker, fused mask or CPU logits operation. Core/
controller/client wiring and all grouped runtime/GPU/performance gates remain.
[Current source boundary](docs/CUDA-GRAMMAR-MASK.md).

New unqualified source converts original grammar constraint/window/advance
control to a shared C17 library with the same optional original XGrammar
compiler/matcher behind a private ABI. It preserves draft pruning before
forward, speculative rollback, thinking activation and reply-local failures.
Frozen official dependency sources/licenses are retained independently. CUDA
logit masking and collective/client wiring remain; prepared controls and the
original tokenizer artifact tool are uncompiled/unrun. No native structured
serving, GPU parity or performance follows. [Scope](docs/GRAMMAR-CONSTRAINT.md).

Unqualified C17 source now connects original raw-target logprob capture to the
shared inference core. It preserves original chunking, selected rows, LSE,
gather/key/I64 top-k order and three separate HOST frontiers before State commit.
The collective bench selects --logprobs N and exports completed physical-token
rows/resources. It reuses the existing completion/queue, without another worker.
Source remains uncompiled/untested; original LSE artifacts and full algorithm/
performance qualification remain. The original vectorized/general gather
fallback now covers selected chunks beyond16 rows without changing chunk size.
[Selected-row source boundary](docs/CUDA-LOGPROB-ROW-GATHER.md).
[Current scope and grouped verification gates](docs/CUDA-LOGPROB-CAPTURE.md).

Current functional C17 source supplies original indexed copy drafting in the
shared core/Stream after first MTP enqueue and before remaining head sampling.
It retains original min_match8 and longest/latest selection, with bounded
metadata admission and no new worker/event/wait. Default remains0; the device
collective bench accepts --mtp-copy and original environment, including warmup.
Source is uncompiled/untested: native fit, whole-engine parity and performance
remain pending after other functional blocks and grouped checks.
[Scope](docs/CUDA-COPY-DRAFTING.md).

Current functional C17 source also preserves accepted GDN K/V/G/beta operands
of omitted/waiting streams across shared-scratch generations, then restores
those exact inputs to the original tree. Ordinary all-selected rounds add no
preservation DEVICE copy/allocation. Shared metadata uses retained serial
ownership tickets; State reset/restore/close retires the loans. This is a
waiting-operand lifetime extension with unchanged CUDA numerical bodies, not
qualified pressure/whole-engine parity or a measured gain. Prepared controls
remain uncompiled/untested until the remaining functional blocks and grouped
checks. [Current scope and explicit limits](docs/CUDA-PENDING-PRESERVATION.md).

Current functional source also selects original MultiDecoder.warm in the shared
C17 core, with exclusive startup, synthetic greedy/MTP prefill/cut/join/one-round
and drop/shrink/free. Per-Stream sampling reconfiguration retains model State,
buffers, queue/completion and cache policy. Original rounded Stream statistics
and continued() carry are exposed beside raw timings; the device bench reports
warmup separately and times decode before prompt joining. This source remains
uncompiled/untested pending the remaining functional blocks and grouped checks.
[Current source, contracts and remaining gates](docs/CUDA-ORIGINAL-WARM.md).

Current unqualified source also selects original text prefix admission,
interior prefill cuts, owned snapshots, cache-prefix copies and asynchronous
State restore in the shared C17 core and device collective bench. Numerical
CUDA bodies are unchanged. This block remains uncompiled/untested until the
remaining functional blocks precede grouped checks and integrated GPU tests.
[Implemented source and remaining gates](docs/CUDA-PREFIX-STATE.md).

The current source work connects serial prompt first-token emission and
initial MTP drafting to shared C17 request control, including serial attention
and distinct positive-confidence/confidence0 mapped sampling. The device
collective bench now selects shared Stream requests and exposes `--mode ar|mtp`
and `--mtp-confidence` in source. This checkpoint is **unqualified source**:
functional blocks are completed before the grouped build/control/sanitizer/
GPU checks requested by the owner. No new measured performance follows.
[Current work and remaining gates](docs/CUDA-PROMPT-JOIN.md).

The following checkpoints retain their recorded qualification scope; their
earlier prompt/client selection gaps are advanced by the unqualified source
above, without extending their passing tests to that source.

Original world1 initial-draft sampling now has an additive shared C17 packet
producer: LSE precedes greedy first-max or unsorted top-k; positive top_k0 uses
the full draft vocabulary. Eight unchanged original sample_draft controls match
physical tokens and confidence bits, and11 focused sanitizer suites pass.
This advances the1:1 conversion; serial prompt/draft/client orchestration and
GPU/performance acceptance remain open. [Scope](docs/CUDA-INITIAL-PACKET.md).

Original decode request completion now runs in shared C17 source: chosen-row
capture precedes checked partial State commit, then grammar advance and all
eligible MTP drafts precede emission. Shared Stream metadata preserves replay,
fresh-only emit and stop/EOS/count/error handling. A previous MTP input error is
corrected: absorption uses sampled physical tokens, not GDN row indices.
Unchanged Python round/Stream controls match6 round scenarios/8 stream cases;
sanitizers pass. Bench request-controller adoption, serial prompt initial
drafts/providers and remaining whole-engine/GPU/performance gates remain open.
[Correction, qualification and remaining scope](docs/CUDA-REQUEST-ROUND.md).

Original main grouped/nucleus sampling now composes the existing numerical
ports in the shared C17 core and binds actual collective head logits, absolute
positions and completed producer rows to partial verification. The collective
bench selects it by default in source; prompt sampling retains original
post-commit single-row order. Ten focused Debug/sanitizer controls and24 original
HOST cohorts/102 tokens/182 operations pass over synthetic readbacks. This
advances1:1 conversion; no new GPU/performance result follows. Full request,
warm/cut, prefix and pressure branches still precede integrated acceptance.
[Current main producer boundary](docs/CUDA-MAIN-SAMPLER.md).

The following component checkpoints retain their recorded qualification scope;
their earlier main-producer selection gaps are advanced by the source above.

Original completed-packet choose_rows now has shared C17 full I64/F32 stable
lexsort, original score/mask order and keyed draws. The prepared draft consumer
selects it instead of heap candidate selection. Debug/sanitizer3 and221 original
HOST packet cohorts/331 tokens pass;52 complete order cases include both actual
vocabularies. This advances1:1 source conversion without a new performance
claim. Main group/request binding and GPU acceptance remain. [Scope](docs/CHOOSE-ROWS.md).

Original one-rank nucleus mass, shares, HOST draw and whole-stream retry now
have one shared C17 controller. It borrows the existing completion/event/queue,
preserves both transfer frontiers and reuses mass on retry. Three focused Debug
and sanitizer controls pass; unchanged original HOST control matches216 synthetic
cohorts/432 token-probability bit pairs. Main grouped/request selection and
integrated CUDA/model/performance acceptance remain open. This advances the1:1
source conversion without a new measured speedup. [Exact scope](docs/CUDA-NUCLEUS-FLOW.md).

Original one-rank unmapped nucleus shares now has shared C17 top-k/offset/
padding/mass-gather/shard-copy/sum/packed-readback composition. Original transfer
frontiers and contiguous HOST value preparation remain. Debug/sanitizer and360
original HOST cohorts/3384 operations pass. The controller above supplies draw/
retry; main selection and CUDA/model/performance acceptance remain open.
[Exact scope](docs/CUDA-NUCLEUS-SHARES.md).

Original2-D BF16/F32/8-byte concatenation now has shared C17 control, all four
original NVIDIA dispatch paths and17 retained definitions. Debug/sanitizer
controls pass;4431 original HOST cases match5841 batches. CUDA bit-copy and
shares/main selection remain open. [Exact scope](docs/CUDA-CAT.md).

Original nucleus mass now has a shared C17 ten-operation composition, retaining
both maxima, separate numerical stages and explicit temporary-buffer lifetimes.
One Debug/sanitizer control passes;240 original HOST cohorts match2400 operation
traces and65535 original singleton-axis layouts match. Shares/packet/main
selection and CUDA/model/performance acceptance remain open. [Exact scope](docs/CUDA-NUCLEUS-MASS.md).

Original sampling casts, scalar scaling, row subtraction, exp/floor and fills
now have a standalone C17 contract and63 preserved numerical definitions.
One Debug and one sanitizer control pass; HOST template syntax passes. CUDA
compilation/arithmetic and main producer selection remain open. This component
advances source conversion without claiming whole-engine parity or new measured
performance. [Exact scope](docs/CUDA-POINTWISE.md).

Original sorted top-k now has shared C17 selection/sort/existing-ID gather and
separate ID/value copies for admitted F32/F64 widths, including full vocabulary.
Four Debug/sanitizer controls pass;408 original gather layouts and263 original
orders match. New CUDA arithmetic and main producer/request selection remain
open. [Exact scope](docs/CUDA-TOPK-ORDER.md).

Original small/large sort now has shared C17 control and preserved source:
bitonic, warp merge, block radix and three original backup branches. Two Debug/
sanitizer controls and1470 original HOST geometry cases pass. New CUDA/main
sampling integration remain unqualified. [Exact scope](docs/CUDA-SORT.md).

Current typed/F32 reductions, F32/F64 top-k/sort and draft packet components
now compile on the ARM64/SM121 SDK:4 CUDA and21 C17 objects,14 archives. This
is device-free compilation; GPU arithmetic and main/whole-engine integration
remain open. [Current SDK scope](docs/CUDA-SAMPLING-SDK.md).

A standalone C17 original/native numerical checker also compiles/links using
the preserved CUDA archives. Its88 GPU checks are prepared, unrun. Remaining
functional implementation precedes new GPU/evaluation campaigns; main sampling,
warm/cut, prefix and pressure integration remain open.
[Completion boundary](docs/ALGORITHM-PARITY.md#current-completion-boundary).

Original BF16 argmax, F64 maximum and I64 sum now have shared C17 planning and
submission. Numerical source preserves the complete original ReduceOp, also
selected by F32 reductions. Debug12/sanitizer12 and2060 typed/960 F32 original
HOST configurations pass. SDK/GPU math and main producer integration remain
open; no new performance result follows. [Scope](docs/CUDA-REDUCE.md).

Original F64 top-k and the inplace CUB sort used by the nucleus1024 shortlist
now have shared C17 planning/submission and preserved numerical source. Whole
main cohorts up to65,535 rows use the original selectors; no16-row splitting.
Eleven Debug/sanitizer controls pass, with2088 original F32/F64 layouts and208
sort geometries matching. GPU math/main producer and full algorithm/performance
acceptance remain open; bench stays AR. [Scope](docs/CUDA-TOPK-F64.md).

Original main-stream grouping and fixed-point nucleus HOST sampling now have
shared C17 contracts. Eleven Debug/sanitizer suites pass; 253 original packets,
392 exact picks/probabilities, 600 rational cutoffs and 24 grouping traces match.
The main GPU producer/request integration and full algorithm/performance
acceptance remain open; bench stays AR.
[Current main sampling boundary](docs/MAIN-SAMPLING.md).

Original token verification now selects partial main-State prefixes in the
shared C17 core, with matching GDN counts, PLE history/shift and positions.
Verified outputs become available only after the existing checked commit.
Ten Debug/sanitizer suites pass; 1,800 original HOST tree cases and 38 collective
segments match original accept/keep/commit. Main GPU sampling/request output
integration, warm/cut/prefix/pressure and numerical/performance acceptance remain
open; bench stays AR. [Current boundary](docs/CUDA-MAIN-VERIFY.md).

The following component checkpoints retain their recorded qualification scope.

Prepared collective drafts now produce original small candidate packets and
consume them in the C17 core before the existing completion frontier. Optional
BF16 filtering, F32/top-k/max/logsumexp, float indices, one D2H and mapped
sampling are connected; clients need no numerical picker. Eight Debug/sanitizer
controls pass, with 30 original HOST packet cohorts and 38 exact picks/confidences.
CUDA math, speculative acceptance and whole-engine/performance remain open;
bench stays AR. [Current packet flow and exact scope](docs/CUDA-DRAFT-PACKET.md).

Original single/multiblock radix top-k now has standalone C17 ownership and
selected CUDA source: 27 original definitions are mechanically preserved,
with uniform kernel guards. 1,088 original HOST geometries match; seven focused
Debug/sanitizer suites pass. SDK/GPU arithmetic and candidate packet/collective
selection remain open. [Top-k component and exact coverage](docs/CUDA-TOPK.md).

Original candidate maximum/first-index and logsumexp now have standalone C17
planning/submission and selected CUDA source, preserving ten separate original
stages and reduction trees. 960 original HOST geometry cases match; six focused
Debug/sanitizer suites pass. CUDA compilation/arithmetic and radix top-k/packet
integration remain open; no new model or performance result follows.
[Candidate reduction component and exact boundaries](docs/CUDA-ROW-REDUCE.md).

The collective C17 owner now binds drafting to original main residuals,
MTP staging/tables, full compute and checked head-cache advancement on one
queue. Sixteen original HOST traces and four Debug/sanitizer suites pass.
GPU candidate production, verified prefix acceptance and model/performance
qualification remain open; bench stays AR.
[Numerical draft binding and remaining boundaries](docs/CUDA-MTP-DRAFT.md).

The shared C17 draft controller now preserves original trimming, chain rows,
output room, copy continuations and confidence stopping. Its candidate consumer
keys sampling with physical mapped token IDs and preserves original min-p and
temperature-1 confidence. Eight original HOST chain traces and 128 packet picks
match; two focused Debug/sanitizer controls pass. Live CUDA candidate production/
draft binding, warm/cut and full-engine acceptance remain open.
[Draft policy, remaining work and qualification scope](docs/DRAFT-POLICY.md).

The shared C17 collective core now selects original prompt MTP staging and
absorption through an additive core entry before the existing completion and
commit frontier. Saved main residuals and original n-gram history survive reuse;
four HOST traces match unchanged original stage/absorb methods. Three focused
controls pass Debug and sanitizers. Bench requests still select AR; warmup/cut,
chained drafts and CUDA numerical qualification remain open.
[Staged absorption and exact scope](docs/CUDA-MTP-ABSORB.md).

The shared C17 core now composes the complete original MTP compute path,
including independent attention/cache, draft F32 expert slots, final mixer
and last/all/skipped head branches. Focused AR/MTP HOST controls pass Debug
and sanitizers. Original warm/cut and chained draft selection are not yet
connected; CUDA arithmetic and whole-path acceptance remain open.
[Compute composition and scope](docs/CUDA-MTP-FORWARD.md).

The original default MTP draft head now binds/loads in C17: the exact 79,591-ID
set, clipped to the model vocabulary, selects unchanged affine4 lm_head rows
and preserves the I64 mapping. Loading budgets include head/map/gather scratch
and catalogue metadata. Focused HOST byte/ownership tests pass Debug and
ASan/UBSan/LeakSanitizer; CUDA MTP forward/warm/cut acceptance remains open.
[Default draft-head scope](docs/CUDA-DRAFT-HEAD.md).

The next MTP input module now preserves embedding, whole-row norms, both FCs
and BF16 stream add in C17/CUDA source, with actual resident-weight/original-buffer
bindings. Its focused wiring/guard tests pass Debug and sanitizers. Original
compiled artifacts and real checkpoint headers guide the new numerical ports;
CUDA build/equal-input arithmetic and full MTP/warm/cut integration remain open.
[Input-stage scope](docs/CUDA-MTP-INPUT.md).

The C17 catalogue/loading owner now includes configured TensorFold MLX MTP:
both FCs/norms, attention, MoE, HC branches and final mixer. Bench loading and
budgets include the final MTP group by default. Four focused HOST byte/lifetime
tests pass under ASan/UBSan/LeakSanitizer and the client object compiles. CUDA
MTP forward and original warm/cut remain open; this earlier loading increment
changes no reported GPU rates. [Loading receipt](docs/benchmarks/2026-10-06/mtp-weights/verification.json).

`synapse-lie-bench --gdn-flow collective` now selects a shared C17 model
executor over the original buffer/GDN/State group. It composes collective
decode, segmented prefill, joined MoE, sparse PLE read-ahead, dynamic caches
and asynchronous full-window acceptance outside the HTTP/client layer.
The production CUDA benchmark now selects this route by default for the patched
MLX model, including C1 AR; explicit eager and serial controls remain. Matched
recipe runs still set the context and workload options explicitly.
The current benchmark caller distinguishes a queued foreground request at the
configured slot limit (five for C1) from a request held after `NoRoom`,
matching the original
`Scheduler.arrived` decision between prompt-only fill passes in source.
An admitted stream whose collective round has no runnable window now waits on
the existing reactor notice and retries admission. A lone `NoRoom` remains an
error, matching `Scheduler._admit`.
The collective owner now creates its GDN and attention tables after both
decode and prompt staging, as `MultiDecoder.round` does. Nine focused HOST
collective CTests pass in regular and ASan/UBSan builds; no current CUDA model
comparison qualifies this new source-order correction. The actual CUDA
checkpoint builds on .158 and its C1 8K/256 runs match all 256 greedy output
IDs from unchanged TensorFold. The one-to-one conversion now also shows
positive same-input observations after restoring original request/cache
admission, reset ordering and prompt/round selection: prompt-to-first-sample
throughput moves from **2,296.66 to 2,315.07 token/s (+0.80%)**
and inter-output decode from **21.18 to 31.05 token/s (+46.60%)**. Each result is
one first trial; full logit/state/algorithm comparison and matched performance
acceptance remain open. Retained original rates are 2,722.83/33.10 token/s.
No concurrency or reactive gain follows from this C1 result.
The later `3f242791` C2 test now also passes: **512/512 output IDs match a
fresh unchanged-original C2 control**, with 192 mixed decode/prefill layers.
Common-interval aggregate decode is **50.19 versus 49.29 token/s (+1.83%)**.
Cumulative prefill through both first outputs remains **2,290.45 versus
2,643.87 token/s (-13.37%)**; whole-generation throughput is 29.62 versus
30.98 token/s (-4.39%). These are single observations with different startup
histories; complete one-to-one and performance acceptance remain open.
[C2 values, formulas and graph](docs/benchmarks/2026-10-06/collective-c2-gpu/comparison.json).
[Current integration and remaining gates](docs/CUDA-QWEN-COLLECTIVE.md).

The GPU-tested admission increment connects original request/cache admission
to actual core State owners: full-prompt growth before prefill, shared MemoryGate,
LIFO slots, shrink/accounting and newest-request pressure retirement. The
benchmark now preserves the original seven additional physical cache rows.
The incremental SDK build reuses verified numerical objects and compiles six
C17 units. A subsequent source correction restores original grow-then-reset
ordering before request publication; focused HOST/sanitizer checks pass, and
that correction is included in the latest `a0dd250a` C1 output match. Measurements use 8K input in
a logical 256K window, rather than a 256K prompt.

Current source also moves original prompt/round selection into the shared C17
core: foreground/shortest priority, stable arrivals, the eight-pass starvation
guard, live/idle row bounds and decode-share EWMA. The benchmark consumes core
selections, including actual prompt-join order for decode. Six focused Debug/
sanitizer CTests and 16 original selections/six timing observations pass;
the later scheduling increment is included in that C1 GPU comparison.

Its source checkpoint `56904418` now passes the actual CUDA SDK build with
seven C17 units and zero numerical recompilations. Current source also fixes
sampling-position binding: both samplers receive original absolute context
positions from the core, instead of generated-token ordinals. Focused owner
Debug/sanitizer checks, HOST client compilation and 24 report cases pass.
Its SDK/model C1 comparison now passes, with all 256 greedy IDs matching;
stochastic position-keyed sampling and full state/logits remain unqualified.
Current source additionally moves selected-only read-ahead forecasts into the
shared core and preserves original mixed I/O submission order. Sixteen forecasts
match unchanged original bodies; focused owner/sanitizer/client checks and 25
report cases pass. The `305bdfa1` SDK passes, but its C2 run exposes a misaligned second
sampling workspace and exits3. Shared planning now supplies the required tail
padding; packed C1..C16 and benchmark lifetime/budget controls pass Debug/
sanitizers. Corrected `3f242791` builds eight C17 units with zero numerical
CUDA recompiles and completes the C2 model/control comparison above. Failure
evidence remains retained and excluded from throughput. C1 and C2 use the same
16 gather workers, one direct I/O worker and one future I/O worker; the core
retains one inference owner and one ordered compute queue.
Existing C1 observations retain their original source.
[Current progress and receipts](docs/PROGRESS.md).

The entries below describe historical component checkpoints.

Original five-State startup now has a C17 resource owner composing the complete
shared buffer/GDN group and original single CONV/double REC/global PLE layout.
Sixty-three focused HOST CTests pass with sanitizers; unchanged original
constructors match 129,600 tensor descriptors across three retained datasets.
[Current physical startup contract](docs/CUDA-QWEN-SLOTS.md) still requires
collective model/bench selection and fresh GPU/full-algorithm/PP-TG acceptance.
The following component counts/open gates apply to their historical checkpoints.

The shared C17 DeltaNet owner now creates exact original I32/I64 round tables
and nonblocking pinned uploads, with cached power-of-two/LIFO HOST buffers.
No Y or table DEVICE allocation occurs at startup. Fifty-four focused HOST
CTest executions pass, including ASan/UBSan/LeakSanitizer; original table and
Scratch metadata match. [Current ownership and qualification](docs/CUDA-QWEN-GDN.md)
still exclude collective model/bench selection and GPU/performance acceptance.
The previous Scratch receipt is historical; a recorded preparation build
incident invalidated 17 old build-artifact bindings without changing its raw
results or frozen source. New campaigns preserve separate artifact copies.

Historical component qualifications follow. Their test counts and open-gate
statements apply to their recorded source checkpoints; the current GDN table
factory boundary is described above and in [the current owner contract](docs/CUDA-QWEN-GDN.md).

Original shared DeltaNet Scratch now has a C17 owner holding the model's buffer
group and native allocator/queue. Exact-row Y allocation follows front and
retirement follows back. 48 focused HOST CTests and 480 unchanged-original
Scratch tensor comparisons pass with sanitizers. Collective graph selection,
round-table/state/warmup parity and fresh GPU/PP-TG qualification remain open.
[Current shared DeltaNet boundary](docs/CUDA-QWEN-GDN.md).

DeltaNet cycles can now borrow separate original scratch/model-window tensors,
preserving replay, convolution acceptance and both completion frontiers. Thirty
focused HOST CTests pass including ASan/UBSan/LeakSanitizer. The actual shared
model caller, original transient-Y factory and fresh GPU/full-algorithm/PP-TG
qualification remain open. [Current DeltaNet loan boundary](docs/GDN-FIELDS.md).

Complete original window resources now have an additive C17 owner: all 80
tensor slots, separate native allocations/pinned HOST loans, and the original
decode/draft/prefill group. Five-slot/depth-six geometry keeps 35/35/2083 rows,
including AR. 78 HOST tests and 105,132 original tensor comparisons pass with
sanitizers. The collective model/bench caller and fresh GPU/full-algorithm/
performance gates remain open. [Current resource boundary](docs/ORIGINAL-BUFFERS.md).

Original numerical layers now share explicit pre-MoE preparation. The
linear-cycle layer accepts a cohort, and an additive joined expert stage
copies decode rows after prefill rows and runs the grouped BF16 experts once.
72 HOST CTests and 60 preserved original mixed-stage comparisons pass with
sanitizers. The joined collective model graph and fresh GPU/performance
acceptance remain open. [Current mixed-stage boundary](docs/MIXED-MOE.md).

Original-profile CUDA memory observation now follows integrated MemAvailable/
discrete CUDA availability, source reserve rounding and global idle-pool
accounting. The bench observes live bytes after all current slots are ready.
57 HOST CTest executions and 1,920 preserved unchanged-original byte-policy
comparisons pass, including ASan/UBSan/LSan. Collective round/buffer ownership
and fresh GPU/full-algorithm/PP/TG acceptance remain open.
[Available/live memory and qualification scope](docs/MEMORY-LIVE.md).

Original-profile CUDA bench weights, graphs, state/cache, pending scratch and
sampling now share one C17 native allocator and ordered compute queue. 48 HOST
CTest executions pass in Debug/Release/ASan/UBSan/LSan, including real owner
fault/reuse tests and unchanged-original cache/admission controls. This source
has no fresh GPU or performance qualification. Whole-cohort memory policy,
original shared buffers/batching and startup warmup remain open.
[Resource ownership and remaining gates](docs/CUDA-MEMORY.md).

Shared C17 cache resource policy now reproduces original growth, idle kept-slot
eviction, alone admission, newest-stream termination, finish and output-count
clipping.12 HOST CTests compare447 resource records and6144 gate operations
with unchanged original Python methods in Debug/Release/ASan/UBSan/LSan.
The core adds no inference thread or wait. CUDA cohort-policy selection and matched
GPU/performance qualification remain open. [Policy and exact scope](docs/CACHE-POLICY.md).

The dynamic C17 text executor now supports retired-slot reset/shrink/rebind.
Resident original-profile CUDA bench trials reuse one slot per user and keep
ticket/cache counters monotonic.45 focused HOST CTests,12 unchanged-original
reset/shrink controls,72 cache byte/operation cases and three round controls
pass in Debug/Release/ASan/UBSan/LSan. A new shared C17 MemoryGate separately
passes six HOST tests and6144 original metadata operations. Global CUDA gate
selection and original startup warmup remain open.
[Reusable-slot scope](docs/REUSABLE-SLOTS.md), [shared gate](docs/MEMORY-GATE.md).

The dynamic original-profile C17 path now physically owns the model's head
cache even with AR drafting disabled. Shared cache storage supports ordered
initialization partitions and independent accepted frontiers: main caches keep
their committed text, the dormant head keeps zero rows. The first decode joins
whole-prompt admission without an extra room check, matching original round.
All45 focused HOST CTests,72 unchanged-original State/KV byte-and-operation
comparisons and three original round/_fill control comparisons pass, including
ASan/UBSan/LSan. Its fresh source-bound ARM64/SM121 SDK passes58 ARM64 HOST
tests and recompiles13 C17 units; four ownership/admission archives change,
85 archives and all numerical CUDA members stay identical. The128K/256-output
GPU diagnostic now matches2102 fields and all logits/samples/outputs;255 room
checks, physical extents and13-group accounting match. Its strict gate remains
125 for native version1 versus original3 after startup warmup. R3 reruns only
original and reuses unchanged native R2 evidence; full independent byte
postflight is pending. New reset/reuse source above has no fresh GPU qualification.
The earlier65996ae7 numerical match/cache-gate125 below remains its separate
source-bound evidence. Full global memory policy, shared35/7/2083 buffers,
physical banks/transfers/converged batching, startup warmup and matched PP/TG remain open.
[Corrected HOST scope](docs/benchmarks/2026-10-06/read-ahead/dynamic-head-round-host-qualified.json).
[Corrected source-bound SDK](docs/benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-sdk-qualified.json).
[Retained GPU diagnostic](docs/benchmarks/2026-10-06/read-ahead/qwen-dynamic-head-model-diagnostic.json).

The original-profile C17 bench now selects dynamic cache ownership through
the pending cycle, shared session/execution and reactive generator. Caches
start at min(256,physical limit) and grow in8192-row steps. Whole-prompt
admission prepares prompt+8 rows once at the first credited dispatch, inside
generation/prefill timing; each AR decode round checks position+8. Prompt
pieces do not grow separately. No inference worker is added.

All45 focused Debug/Release/ASan/UBSan/LSan HOST executions and three unchanged
original Python control comparisons pass, including41 dynamic-cycle creation
failure boundaries per configuration. These are byte/metadata/lifetime
fixtures. A fresh source-bound `.158` SDK now passes58 ARM64 HOST controls,
compiles13 C17 units and links the bench, preserving all numerical CUDA members.
A fresh128K GPU comparison completes both model arms0 and matches all2090
fields and256 logits/samples/outputs, independently verifying4436 binary files.
Its algorithm gate fails125: original AR still owns13 cache groups including
the dormant MTP head, while C owns12, and C adds a first-decode room check.
These differences remain open; the numerical match does not establish whole
algorithm or performance parity. The preceding fixed-cache witness retains
its source identity. Global memory gate/eviction, shared buffers,
physical banks/transfers/batching and matched performance remain open.
[Dynamic admission scope and receipt](docs/CACHE-STORAGE.md#dynamic-session-and-whole-request-admission).
[Current SDK receipt](docs/benchmarks/2026-10-06/read-ahead/qwen-dynamic-sdk-qualified.json).
[Diagnostic matches and retained failure](docs/benchmarks/2026-10-06/read-ahead/qwen-dynamic-model-diagnostic.json).

The shared C17 cache owner now supports same-queue deferred retirement without
per-group fences or polls. Six HOST tests,108 retained original comparisons
and72 new ordered failure cases per configuration pass. A separate leased
original CUDA storage campaign passes14 KV8/BF16 growth/shrink cases up to
262151 rows and records the actual Python3.12/Torch native allocator order.
The ordered owner now backs the additive dynamic CUDA state above; actual
model selection and whole performance remain open. [Scope and receipt](docs/CACHE-STORAGE.md#same-queue-retirement-and-original-cuda-storage).

Text prefill now has an additive C17 path for actual KV/index/pool extents,
fixed QSA score stride and original 256-row attention windows. It pools once
per prompt piece and skips score/selection when the fixed extent is at most
2048. Block and deferred-layer lifetime controls pass 33 focused HOST CTest
executions and 2,076 unchanged-original structural comparisons in Debug,
Release and ASan/UBSan/LSan. The original-profile C17 model graph now selects
this entry, including short prompts. Another 27 focused HOST executions pass
78 prefill graph cases and 28 failure boundaries per configuration. Actual
CUDA compilation now passes on `.158`: 16 current C17 units, four CUDA units,
actual bench linking and 89 bound artifacts. Twenty-eight Release and28
ASan/UBSan/LSan ARM64 controls pass on the identical source tree. A fresh
C1/128K GPU comparison passes all2090 fields/2.83GB,256 full-vocab logits/
samples/outputs,19200 prompt records and24 sampled decode numerical traces.
Independent postflight verifies4436 actual binary files and all owned process/
container retirement. State still allocates final capacity; dynamic allocation,
shared buffers/transfers/batching and whole algorithm/performance remain.
[SDK receipt](docs/benchmarks/2026-10-06/read-ahead/qwen-prefill-sdk-qualified.json),
[current numerical result](docs/CUDA-QWEN-PATH.md#current-selected-prefill-model-qualified).
[Prefill qualification and remaining gates](docs/CACHE-STORAGE.md#text-prefill-with-actual-cache-extents).

Dynamic multi-stream attention now carries each request's actual KV/index/pool
loans through C17 projection, attention and deferred HC/MoE layers, preserving
original fixed score stride and compact partial buffers.24 focused HOST CTest
executions and612 unchanged-original comparisons pass in Debug, Release and
ASan/UBSan/LSan. Each configuration covers240 composed geometries and8347
injected submission failures. Eleven CUDA bodies and three legacy runtime units
stay unchanged; new DEVICE guards now compile but remain numerically
unqualified and not model-selected.
Prefill GPU qualification, dynamic state and fresh GPU/model integration remain.
[Exact qualification and integration gates](docs/CACHE-STORAGE.md).

The QSA primitive now separates actual cache storage from fixed score-column
stride through additive C17 contracts/enqueue entries.12 focused HOST test
executions and432 unchanged-original shape/launch comparisons pass; the
numerical kernel source body is unchanged. CUDA wrappers now compile;
the selected C1/KV8 prefill model case passes. Dynamic state integration remains
before whole algorithm/performance acceptance. [Storage/stride scope](docs/CACHE-STORAGE.md).

The [shared C17 cache-storage owner](docs/CACHE-STORAGE.md) now passes six
focused HOST CTest executions and108 unchanged-original byte/order/peak
comparisons, including dynamic256-row/8192-step growth, shrink and same-size
resize. ASan/UBSan/LeakSanitizer and96 injected error controls per configuration
pass. This owner is not yet selected by model inference; actual storage loans
must first be separated from fixed QSA/workspace strides. The current GPU path
still allocates its final admitted cache extent. Whole algorithm/performance
acceptance remains open.

The original-cycle bench also carries the frozen profile's seven physical
cache positions through shared C17 state/graph/session/execution planning.
Logical256K remains262144 tokens, with262151 physical positions and QSA stride65538.
60 focused HOST executions and486 unchanged-original comparisons pass.
The fresh ARM64 SDK additionally passes40 Release/sanitizer controls and
compiles23 current C17 units, preserving68 archives and all retained numerical
members. A fresh C1/128K actual-model comparison now passes all2090 complete
fields/2.83GB, all256 logits/samples/outputs and the original numerical dispatch,
with admitted reserve/score stride matched. Dynamic growth and whole memory/
batching/transfer/performance remain open. [Logical/physical cache contract](docs/CACHE-EXTENT.md),
[source-bound SDK and model campaign](docs/CUDA-QWEN-PATH.md).

Algorithm parity is the prerequisite for the next performance comparison.
The frozen source audit verifies its tested source identities and records
fusion, attention dispatch, QSA and PLE read-ahead differences. Subsequent
restorations retain separate source/build-bound evidence.
Exact numerical outputs do not establish a one-to-one port.
[Algorithm parity gate and remaining work](docs/ALGORITHM-PARITY.md).
The patched MLX recipe's actual five-stream C1 executor now has a matched
physical 8K/256 original/native witness: all 692 captured State, pending-GDN
and BF16-logit fields, plus all 256 output IDs, agree byte for byte. This
closes that bounded numerical case; the instrumented run provides no timing
comparison. [C1 receipt](docs/benchmarks/2026-10-09/mlx-c1-collective-state-logits-r1.json).
The same current engine build also matches all 692 fields and 256 output IDs
at physical 64K/256, with only the observer recompiled for that frontier.
[64K receipt](docs/benchmarks/2026-10-09/mlx-c1-collective-state-logits-64k-r1.json).
The [shared C17 read-ahead owner](docs/READ-AHEAD.md) now matches the original
depth2 keyed-future behavior in HOST controls, including independent progress
of anticipated reads and ordinary misses. Six CTest executions and nine
unchanged-original comparisons pass in Debug/Release/ASanUBSanLSan. The
original-cycle bench now binds model-wide tables, actual next prompt pieces
and a shared completion wake to that owner. A lazy gather pool is now shared
by each table's current/future reads. The selected original-cycle gather now
uses mapped files, preserves duplicates and submits original balanced per-file
jobs together.33 focused HOST executions and54 unchanged-original comparisons
pass, including exact job partitions and complete raw-to-pinned bytes.
[Mapped gather contract and qualified receipt](docs/ROW-GATHER.md).
The fresh current-source [C1/128K model witness](docs/CUDA-QWEN-PATH.md) now
qualifies mapped gather/read-ahead and reserve/score stride for that case;
full transfer/memory/batch alignment and performance remain open.
The first restoration sends FP32 output-projection slices to their original
HC consumer in both decode branches. Host/ARM64 ownership tests and the actual
128K model comparison pass: all1848 complete fields agree, including864 new
projection/HC boundary fields. Whole-path algorithm parity remains open;
these diagnostic captures provide no new throughput result.
The long QSA selector also passes30 direct controls against original TensorFold
and64 native fault/replay/sanitizer fixture cases, including synthetic1M bounds.
Its original tile/warp/listing policy is restored. The subsequent integrated
128K model comparison passes1944 complete fields, including96 new QSA fields;
all1848 preceding fields retain their values.
The next candidate restores whole-piece prompt pooling and per-window launch
bounds. All76 GPU operator/sanitizer controls pass, followed by the complete
128K model: all1944 fields retain identical values, and19200 prefill dispatch
records match original stage order, actual positions and context ends. Decode
attention tables, PLE read-ahead and wider stage/shape reviews remain open.
Comparative timing waits for the full algorithm gate.
The next decode restoration has [shared C17 row/cache tables](docs/ROW-TABLES.md):
280 unchanged-original HOST cases per compiler and Debug/Release/sanitizer
ownership tests pass. The following GPU witness qualifies the four multi
operator dispatches; model integration and whole-path parity remain open.
The [four multi dispatches and original merge geometry](docs/CUDA-ATTN-MULTI.md)
now pass unchanged-original GPU controls:13 cases,248 complete fields and2.61GB
of exact bytes per phase, including two graph replays and original launch
geometry. Mixed-stream fault/recovery and all four CUDA tools pass. A real
BF16 accumulation-order mismatch was fixed from the current original compiler
witness (kWidth2 for BF16, kWidth4 for KV8). Actual model selection, PLE read-ahead
and wider algorithm reviews remain open; synthetic1M operator controls are not
actual1M model inference or new throughput evidence.
Additive C17 block/deferred-layer APIs now compose that multi path with
projection/gate and HC/MoE, checking all retained loans before submission and
preserving pending output on failure. Four focused HOST tests pass in Debug,
Release and ASan/UBSan/LSan.
The [original-cycle graph/session](docs/CUDA-QWEN-MULTI-GRAPH.md) now owns pinned
staging and separate DEVICE tables, repacks current cache loans and selects
the multi layer for decode. Seven focused HOST tests pass in each of Debug,
Release and ASan/UBSan/LSan, including async-copy/failure retention. The
source-bound SM121 SDK links the bench and passes 18 ARM64 Release/sanitizer
tests, with 74 archives unchanged and no numerical recompilation. The actual
C1/128K model witness now passes2090 complete fields, all256 logits/samples/
outputs,19200 prompt dispatch records and24 actual attention launch traces.
R6 explicitly reuses the source/executable-bound native R5 witness and runs
original; it is not a new native timing pair. Physical reserve/stride/memory
parity, PLE read-ahead, broader batching and whole-engine algorithm/performance
gates remain open. No diagnostic throughput or reactive gain is claimed.

The native Qwen executor now has an explicit `--gdn-flow original` path through
state-owned pending tables, retained projections, original GDN multi decode and
convolution acceptance. Session/execution/shared generation retain the sampled
token until asynchronous acceptance completes; no inference worker is added.
Nine focused CPU tests pass in GCC Debug, Clang Release and ASan/UBSan/LSan.
The full SM121 model build and nine ARM64 Release/nine ASan/UBSan/LSan ownership
tests pass. All five complete CUDA cycle controls pass. The actual `.158`
model comparison also passes at physical prompt131072/output256: all984 whole
fields, 256 full-vocabulary logits/device samples/output IDs and final pending
metadata match the unchanged original. Uninstrumented C1/128K controls also
complete: one warmup and three measured trials per backend, all output IDs
exact. Native/original medians are 1873.72/2351.55 prefill and 27.49/32.31
AR decode token/s. The original control was rerun cold with 30-second idle
between requests after a retained thermal stop; histories differ. These rates
do not establish performance parity or a reactive speedup.
[Every value, CSV and plots](docs/benchmarks/2026-10-05/model-cycle/performance/README.md).
At that historical checkpoint, the benchmark default was eager. The current
CUDA benchmark default is collective as described above; neither historical
timings nor model-level fault/replay qualification transfer to that new route.
[Integration, current evidence and limitations](docs/CUDA-QWEN-CYCLE.md).

Standalone ordinary, memcheck, initcheck, racecheck and synccheck each pass all
eight geometries, 72 rounds and 1,032 whole fields: 11,305,173,984 exact bytes
per mode, with identical original inputs/compiler identities. R6 and R7 retain
sanitizer OOM failures. R8 changes only diagnostic equality to a fixed-storage
opaque GPU byte comparator; all engine kernels/inputs/fields remain unchanged.
All 46 arms finish0, postflight preserves every source/artifact and the stopped
reference configuration, and the supervisor has retired.
[Cycle scope and receipt](docs/CUDA-GDN-CYCLE.md).

The [original GPU window commit](docs/CUDA-WINDOW-SHIFT.md) is a shared C17/CUDA
helper for convolution and PLE history. It preserves original 256-channel blocks,
four warps and the load-before-store barrier, without floating-point arithmetic.
Seven focused host tests pass in three configurations; the private SM121
comparison matches all 19 geometries/475 controls under ordinary execution and
all four CUDA sanitizers. All 2605 archive members and 6,575,836,640 raw witness
bytes verify locally. The subsequent cycle and selected-model numerical results
are recorded above; broader model fault/performance acceptance remains open.

The [C17 original GDN cycle](docs/CUDA-GDN-CYCLE.md) retains two scratch banks,
per-layer projections and sealed tables, with actual CUDA event queries and
irrevocable accepted-prefix admission before in-place commit. Six focused
CTests and786 original/native host rounds pass. Dedicated `.158` passes real
CUDA SDK linking and ten ARM64 CPU fixtures, including ASan/UBSan/LSan;33
preceding artifacts remain unchanged. That SDK/CPU checkpoint introduced no
numerical GPU/model run.
Real GPU cycle qualification now passes as described above. Selected-model
numerical/performance acceptance and model-level fault/replay qualification
remain required before complete conversion acceptance.

The [shared C17 accepted-row owner](docs/PENDING-ROWS.md) now retains stable
stream prefixes and original scratch parity outside HTTP/model/device code.
Its CUDA metadata boundary produces original Tables bytes with copied selected
per-layer state loans. Five focused CTests pass in three compiler/sanitizer
configurations;786 consecutive original/native host rounds match all48,071,528
table/pointer bytes per GCC/Clang control. This implements metadata ownership,
not actual CUDA model selection: device completion/commit integration and the
complete model numerical/performance gates remain open.

The [original GDN multi implementation](docs/DGX-GDN-MULTI.md) preserves the
complete front/back namespace, C17 `front → tree → back` submission and original
host tables/accepted-prefix metadata. Ten focused CTests pass in three compiler/
sanitizer configurations;506 unchanged-original host cases match byte for byte
with GCC/Clang. Dedicated SM121 GPU qualification matches all34 complete original
operator cases: both state/scratch banks,36-layer geometry, guards and graph
replay,442 executions/8364 fields per ordinary/host-sanitizer/four-CUDA-sanitizer
control. Actual pending-state ownership and full-model acceptance remain open;
this additive code is not selected by the current model executor.

The [complete v0.6.1 GDN prefill body](docs/DGX-GDN-PREFILL.md), including its
original register prefetch, is restored in the selected native kernel. The
fresh complete-source build and private GPU qualification pass on dedicated
.158: 24 complete original/native byte pairs, guards, captured replay and all
host/CUDA sanitizer controls. The same-source 128K model comparison matches
all 548 equivalent-frontier fields, 256 full logits and device token/status
records. Separate uninstrumented native/current-original controls measure
prefill 1871.266/2346.475 and decode 25.910/30.957 tok/s, one AR pair without MTP.
All 1542 phase archive members/four independent postflights verify, alongside a
direct local comparison of 5,154,648,640 captured model bytes. ABI/reactive
ownership stay unchanged. Last original pending recurrent state remains excluded;
complete execution and performance acceptance remain open.

The [complete original GDN tree/replay numerical body](docs/DGX-GDN-TREE.md)
now passes a source-bound GPU comparison on dedicated .158:154 private cases,
including all six kernel selections, both key types and actual live slots
through31. Complete outputs/states match the unchanged original byte for byte;
guards, graph capture/replay, ASan/UBSan/LSan and all four CUDA sanitizer controls
pass. The model still needs original pending-state ownership and multi front/back
integration; the selected prefill restoration above has separate pending gates.
This operator proof adds no model or performance acceptance.

The [DeepGEMM source assessment for DGX Spark](docs/DGX-DEEPGEMM.md) identifies
dedicated SM12x GEMMs in the pinned development branch, with BF16 prefill/MoE
experiments as possible follow-up work. The current affine INT4 checkpoint is
not DeepGEMM FP4. No library installation, GPU run, executor substitution or
performance claim follows from this inspection; the original-path conversion
and its numerical qualification remain the priority.

The [deferred TensorFold flow candidate](docs/DGX-DEFERRED-FLOW.md) now connects
preceding MoE branches at the next HC, shares mutable HC scratch/in-place
residuals, flushes before PLE, and performs the original final stream copy and
readout even when logits are omitted. The fresh .158 campaign completes all28
CPU/CUDA qualification arms, including ordinary and all four CUDA sanitizer
controls for exact copy/in-place PLE and both graph placements. All448 archived
members and the independent retirement/reference/lease postflight verify.
The same-binary full128K comparison matches all548 observed fields,256 full
logits/IDs and the actual deferred-dispatch counts. Separate uninstrumented
native/current-original controls measure prefill1851.209/2345.699 and
decode26.142/31.094 tok/s. All1867 members/four postflights and a direct local
comparison of5,154,648,640 captured bytes verify. Complete conversion/performance
acceptance remains open; that preceding128K proof belongs to this candidate,
while the selected prefill above has its own fresh qualification.
The [host tree scheduling preparation](docs/DGX-TREE-PLAN.md) matches2356
original metadata cases with GCC/Clang/sanitizers; multi/tree numerical dispatch
and state integration remain open, and the frozen CUDA build stays unchanged.
The prepared raw-evidence collector passes nine private CPU corruption fixtures
and a read-only replay of the preceding548-field/256-logit capture; the current
candidate's own numerical/performance/raw comparisons are now complete at the
documented equivalent-frontier scope. Three original execution groups remain;
the last original pending recurrent candidate is excluded from this capture.

The [final HC readout preparation](docs/DGX-HEAD-READOUT.md) adds a C17 API for
the original `finish(logits=False)` branch, with three focused Debug and three
ASan/UBSan CPU fixtures passing. The deferred-flow candidate above now selects
it; its fresh synthetic GPU and observed128K model controls pass. The preceding qualified
.158 write/norm build stays unchanged.

The [HC writeback/normalization conversion](docs/DGX-HC-WRITE-NORM.md) now passes
all12 frozen-build CPU/CUDA qualification arms on dedicated .158. All47 original
private fields match in six controls, with60 guarded cases per control;
all282 raw byte witnesses and 384 archive members verify. Full128K model capture
also matches all548 observed fields,256 full logits/IDs and actual6144 write/norm
selections. Separate uninstrumented controls measure prefill1828.688/2345.349
and decode26.095/31.002 tok/s, one paired AR trial without MTP. All1802 archived
members/four independent postflights verify; complete conversion/performance
acceptance remains open across four other original execution groups.
At qualification the frozen build excluded two additive readout API runtime
changes; the current deferred-flow candidate introduces further runtime
differences qualified at the observed128K boundaries. The other full-model values below belong to the
preceding checkpoint; complete conversion remains open.

The [C17 HC prompt integration](docs/DGX-HC-PROMPT.md) now passes a fresh CUDA
build, original-input device self-check, host/CUDA sanitizer controls and an
activated128K model comparison. All548 observed state/logit fields and256 output
IDs are byte exact; the owner records6144 prefill upmix submissions. Separate
uninstrumented native/original controls measure prefill1788.386/2350.432 and
decode25.880/31.019 tok/s, one paired AR trial. All192 runtime and421 compiled
source hashes verify, with all1665 archived members and independent postflights.
The C17 reactive path adds no inference wait, allocation or thread. Five original
execution groups and final broader-context/quality/performance acceptance remain
open; the following results describe preceding qualified checkpoints.

The [original private HC self-check inputs](docs/DGX-HC-CHECK-RNG.md) now match
all64 CUDA RNG fields/counter transitions, six GPU tiled/fragment weight planes
and ten frozen unchanged self-check inputs. All ten corrected qualification
arms pass, including host and CUDA sanitizers; the initial FMA failure is
preserved. This prepares the native self-check without selecting the fusion
or changing the qualified model benchmark. Complete conversion remains open.

The [rebuilt HC loader model control](docs/DGX-HC-TILED-MODEL.md) now matches
all548 fresh128K state/logits fields, all256 full logits and complete256 AR
outputs. Separate uninstrumented native/original controls measure prefill
1722.700/2338.477 and decode25.795/31.011 tok/s. All183 runtime/build hashes,
shared C17 reactive contracts and six loader binaries remain unchanged. Original
fusion activation and complete execution/performance acceptance remain open.

The [original HC tiled/fragment loader](docs/DGX-HC-TILED-LOADER.md) now matches
all1164 fields across97 actual model connections, plus108 selected GPU fields.
All14 build/CPU/CUDA/sanitizer arms pass; memory plans include both layouts from
one source read. Static weight-view consumers are rebuilt together. Fusion
activation and complete original execution/performance acceptance remain open.

The [original HC prefill upmix primitive](docs/DGX-PREFILL-UPMIX.md) passes
the unchanged original self-check, all30 exact output comparisons through
chunk2048, host and CUDA sanitizer gates. Its isolated candidate library is
not selected by the model executor; original self-check/fallback integration
and full model/performance requalification after activation remain open.

The [full logits and equivalent state comparison](docs/DGX-STATE-LOGITS.md)
matches all548 observed128K fields, including all256 complete vocabulary
logit vectors, committed prompt KV/PLE/recurrent states and every late linear-layer
input at the same frontier. All GPU arms/controller exit0; production and shared
C17 reactive contracts retain the router checkpoint. The final original pending
recurrent candidate, broader quality and execution/performance acceptance remain
open. Diagnostic timings are excluded from benchmarks.

The [router rounding restoration](docs/DGX-ROUTER-ROUNDING.md) identifies the
observed4K drift in one MoE weight and restores the original CUDA instructions.
All22528 actual-input weights/IDs and CPU/CUDA sanitizer gates pass. The model4K
recapture matches all921 observed fields, including final logits. Fresh128K
recapture matches all72 attention fields and the full256-output control;
native/original prefill1720.745/2342.860 and decode25.829/30.978 tok/s. Complete
execution and performance acceptance remain open.

The [original QSA64 restoration](docs/DGX-QSA-LAYOUT.md) passes byte-exact
scoring on393216 actual original128K score values and24576 selected IDs,
plus synthetic geometry
through1M. Full model numerical parity remains open:128K queries, pooled keys
and selected IDs differ, despite complete256-output equality. Current
native/original128K prefill is1723.18/2346.69 and decode25.90/31.14 tok/s.
That saved baseline changes only the score kernel; shared C17 reactive inference
also remains unchanged by the subsequent router arithmetic correction.

The [complete-path execution audit](docs/DGX-EXECUTION-PATH.md) identifies two
original prompt HC fusions still absent from the native prefill. Both saved
64-token and128K original controls use eager MultiDecoder with zero graph replay.
Matching output IDs does not yet establish one-to-one execution or performance;
the frozen original flow must be preserved before engine reorganization.

The native QMM plan now matches the original PLE key/value reduction order.
All 1,534 observed fields at the preceding decode divergence and all 873 GDN1
frontier fields are exact. Complete 256-output controls match the fresh original
at 64 and 131072 physical prompt tokens. The remaining 178 production hashes,
including shared C17 reactive inference, are preserved. Performance stays below
the target: native/original 128K prefill 1600.90/2341.08 and decode 25.81/27.91 tok/s.
See [the corrected dispatch, complete values and qualification](docs/DGX-PLE-DISPATCH.md).
Historical numerical failures and their source-bound receipts remain below.

The first two native AR decode steps now match all1,513 observed fields of
the unchanged complete original, including every48-layer MoE and all vocabulary
logits. Observed committed states of the first two linear layers also match.
At the retained98th-output mismatch, the second layer's incoming state already
differs despite exact current projection/replay inputs. All179 qualified
production source hashes, including C17 reactive inference, remain unchanged.
Complete decode and native performance remain open.
See [selected positions, state semantics and all evidence](docs/DGX-DECODE-FRONTIER.md).

The native first AR decode now matches all897 captured fields and all248320
BF16 logits of the unchanged v0.6.1 original. The base-model MoE uses grouped
BF16 pairs independently of surrounding decode mode, matching original
multi-dispatch. Debug/Release/ASan/UBSan contracts and mixed-mode GPU guards
pass. Shared C17 reactive ownership is unchanged. Fresh256-output sequences
match through97 outputs, then differ at the98th; quality/performance acceptance
remains open. Observed decode medians30.29/36.09 tok/s are unqualified because
the outputs differ. See [dispatch diagnosis, all values and scope](docs/DGX-MOE-POLICY.md).

The native 48-layer text prefill now matches all captured comparable fields of
both complete original GPU paths, including all248320 initial BF16 logits.
HC RMS normalization now preserves the final original cubin's FP32 FMA;
focused operators and CUDA sanitizers pass. The preceding256-output AR control
diverges from current v0.6.1 at the21st token; its evidence is retained separately
from the MoE policy correction above. C17 reactive ownership is preserved;
complete decode quality and matched native performance remain open.
See [all values, retained failure and scope](docs/DGX-HC-NORM.md).

The native first HC prefill now matches all11 retained original GPU fields
bit for bit. Adjacent-four reductions and the original floating-point
normalization instructions replace the preceding native arithmetic order.
The native build and12 focused GPU arms pass, including three CUDA sanitizers.
No inference host wait, allocation or thread is added; shared C17 reactive
ownership remains unchanged. The later RMS correction closes the captured
initial prefill; full decode and native performance remain open.
See [first-HC exactness and provenance](docs/DGX-HC-ORDER.md).

The complete TensorFold v0.6.1 recipe baseline is qualified, and its numerical
conversion resumes against those controls. All814 original engine files and27 recipe files
are imported; only the official default patch is applied. The original GPU/HTTP
cycle passes on .158: 139 requests, full serial/MTP/concurrent token parity,
tool/image checks and the original needle at 62.9K. Original C1 prose/code
reasoning decode medians are 53.83/65.31 tok/s; fresh 64K prefill is 2443.29
tok/s. Additional original-path controls complete three actual 2048-output requests
at every8K–64K point: 64K prefill/decode2425.78/44.07 tok/s. These results use
TensorFold's original HTTP server; the new v0.6.1 C-entry comparison follows below. Historical
headline performance parity and owned C17 conversion remain open.
See [complete source, protocol and scope](docs/TENSORFOLD-V061.md).

The experimental C17 `synapse-lie-bench` now selects that complete v0.6.1 path
with a [pinned recipe profile](adapters/tensorfold/profile-v061.json); MTP and
sampled chat are enabled by default. Native .158 Debug/Release/ASan each pass
the three focused lifetime/parser/thermal cases. The matched GPU comparison
completes100 requests per entry: all200 full sequences equal the original HTTP
IDs. C/Python C1 prose decode is53.52/53.77 tok/s, code65.17/65.28, and64K
fresh prefill2412.53/2414.92. The completed reverse-order8K repetition differs
by0.022%, accepting tested baseline continuity while preserving the earlier
variation and failed arms. The shared C17 confirmed-window gate now controls
original numerical admission/round calls: all122 full output sequences and14
demand-control prefixes remain exact. Prose/code C1 decode medians are
53.53/65.01 tok/s; fresh64K prefill2445.57 and occupied64K decode44.90.
Observed rates remain close to the original control; a reactive speedup is not
established. CPU lifetime/error checks pass Debug/Release/ASan/UBSan. The
numerical engine remains Python/Torch/Triton, and the production shared-core
job provider remains open. The262144-token window is capacity; physical
prompt length, reply limit and2048-row prefill chunks are distinct.
See the [complete C-entry baseline](docs/TENSORFOLD-C-ENTRY.md) and
[reactive inference comparison](docs/TENSORFOLD-REACTIVE.md).

The owned C17/CUDA engine now samples completed logits on the GPU through the
shared reactive generator, reducing the vocabulary D2H loan from 496640 to 8
bytes. Native Debug/Release/ASan pass 7/7 focused tests; GPU vectors and bounded
sanitizers pass. All 26 native host/device requests through 128K preserve output
IDs. Short-prose decode medians are 29.87/29.83 token/s; one 128K pair gives
25.07/27.84, with prefill 1575.53/1585.22. A sampled-prose diagnostic finds a
forward-logit difference from upstream at output 21, so numerical and performance
parity remain open. See [complete values, chart and diagnostic](docs/DGX-NATIVE-SAMPLING.md).

Full 256-output controls now verify the original speculative baseline against
AR through the same C17 entry: **35.07 → 55.66 decode token/s** on short prose,
and **31.81 → 102.87** on predictable counting at 128K. Every full output ID
matches in both modes. Long prefill is **2237.47 → 2152.72 token/s**, exposing
the speculative path's first-token cost alongside its decode gain. Modes run in
separate windows; this is upstream delegation, not autonomous C17 MTP. See
[all values, charts and scope](docs/TENSORFOLD-DECODE.md#ar-controls-with-the-same-256-outputs).

The complete imported speculative path now measures **55.58 / 55.66 decode
token/s** on a 64-token prose prompt (direct Python / C17 entry, five measured
256-output trials), and **102.73 / 102.87** on a predictable 128K counting input
(one 256-output observation each). Long prefill is **2155.19 / 2152.72 token/s**.
MTP6/confidence0.6 and original prompt lookup are active; all 14 sequences agree
between entries, with no prefix-cache hits. `--drafts on|off` now exposes this
choice in both benchmark entries. TensorFold HTTP remains stopped. See
[full values, counters, graph and published-target limits](docs/TENSORFOLD-DECODE.md).
This preserves the full upstream speculative baseline; autonomous C17 MTP and
production reactive/shared-client binding remain open.

The complete imported TensorFold path now also completes **128K physical prompt
tokens and 32 greedy outputs at C1**. Direct Python measures **2246.81 prefill /
30.85 decode token/s**; the C17 entry measures **2239.81 / 30.96**. Both output
sequences match the preceding owned C17/CUDA result. This is one observation per
entry with drafts off, not the MTP-enabled recipe's headline decode. Native
Debug/ASan/Release pass three focused CTests each. The fan-aware supervisor
continues at 12/12 and records GPU/ACPI peaks 75/87.8 C without violations.
TensorFold stays stopped between tests under the owner's latest direction.
See [full timings and charts](docs/TENSORFOLD-PATH.md#128k-complete-path-baseline).
The complete-path baseline is delegated; the autonomous C17 port remains open.

Historical v0.3.6.3 controls retain the **complete unchanged engine path**
qualified before conversion. A separate opt-in
`LIE_TENSORFOLD_PATH` composition embeds all independently fetched upstream
sources with the reference recipe's eight patches behind a small C17 benchmark
entry. Native Debug/Release/ASan boundary tests pass. At original8K/C1, direct
Python and C17-entry medians are **2575.95/34.42** and **2569.50/34.33 token/s**
(prefill/decode); all12 sequences match32 reference IDs. The complete path
preserves this baseline. This is explicitly upstream delegation, not the
completed autonomous C17 port. See [all values, graph and limits](docs/TENSORFOLD-PATH.md).

The owned C17/CUDA engine executes all48 original text layers and now ports the
three-kernel small-row HC decode path. All41 native arms pass, and all13 complete
8K/C1 sequences match32 reference IDs. Five measured trials per arm give medians
**1997.05 → 1991.58 prefill** and **28.54 → 28.16 decode token/s**: no speedup is
established. The existing reactive flow, one inference owner and16 I/O workers
remain. See [full values, chart, exactness and profile](docs/DGX-HC-FUSION.md).
The full port/performance target is open: numerical parity, graph replay, native
batching and tokenizer/shared HTTP binding remain; MTP/vision belong to another fork.

The complete original 48-layer CUDA engine now uses an exact warp tree for HC
writeback, halving its four-stream block barriers. Original 8K/C1 repeated
medians are **1986.80 → 1999.40 prefill** and **28.18 → 28.61 decode token/s**;
the small difference does not establish stable improvement or TensorFold parity.
All 13 output sequences agree, native exactness/sanitizer checks pass and the
reference is restored unchanged. See [complete values, profile, chart and retained
controller failures](docs/DGX-HC-WRITEBACK.md). GPU sampling, native
batching and tokenizer/HTTP binding remain; MTP/vision belong to another fork.

The CUDA bench now runs explicit resident warmups/repetitions after one weight
load, with fresh KV/GDN/ngram/session state each trial. The original **8K/C1**
campaign completes all18 trials with identical32 reference IDs. Five measured
trials at1/16/64 I/O workers give prefill medians **1997.92 / 1995.16 / 1991.18**
and decode medians **29.62 / 28.65 / 28.34 token/s**. Warm observations show no
throughput gain from more workers on this workload. Native Debug/ASan41/41,
synthetic CUDA and memcheck/initcheck pass; the reference is restored unchanged.
See [complete timings, startup, limits and figures](docs/DGX-RESIDENT-BENCH.md).
The full port/performance target remains open; MTP/vision belong to another fork.

The shared C17 engine now runs PLE reads through a fixed I/O pool, selected by
`--io-workers 1..64` (default16), with one inference owner. In the preceding single original
**8K/C1** comparison, 1 → 16 workers raise prefill **1781.33 → 1983.58 token/s**
and decode **21.75 → 26.95 token/s**, preserving all 32 output IDs. The trace
confirms concurrent reads and GPU overlap; more I/O threads are not proof of a
general reactive speedup. Native Debug/ASan 41/41 suites and GPU sanitizer checks
pass. The reference restoration is independently verified after a retained
controller mount-comparison failure. See [full values, limits and charts](docs/DGX-PLE-POOL.md).
The TensorFold performance target remains open; MTP/vision remain with the other fork.

The preceding original-model **8K/C1** comparison adds vector KV-cache reads to
attention while preserving all 32 greedy output IDs. Prefill-to-sample is
**7.547 → 4.421 s** (1085.49 → 1853.10 token/s), decode **18.84 → 24.12 token/s**
in one unprofiled pair. The TensorFold performance target remains unmet. The
new 128K candidate stops at the existing 85 C platform limit before producing
output; it has no completed throughput result. Exact native
int8 oracles, BF16 controls, tiled-block regression and CUDA memcheck/initcheck
pass. See [complete values, profiles and charts](docs/DGX-ATTENTION-VECTOR.md).
No inference thread or host synchronization is added; C17 reactive ownership
and completion remain unchanged. MTP and vision remain with the other fork.

The original model now completes matched LIE before/after runs at **8K and
128K physical input tokens**, with all 32 output IDs unchanged. Bounded
attention scratch saves **673.7 MiB per session** at capacity262144/chunk2048.
Prefill-to-sample is 7.801 → 7.623 s at 8K and 141.703 → 143.475 s at 128K:
one observation per arm, with no established prefill speedup. See the
[complete results](docs/DGX-ATTENTION-TILES.md). MTP and vision belong to another
fork; native CUDA batching and shared-client integration remain this branch's
next engine work.
The exploratory 8K TensorFold reference returns the same raw IDs but takes
3.154 s prefill and reaches 34.76 inter-output token/s with drafts off: LIE's
performance target is not met. Its 128K reference client was stopped at the
existing ACPI thermal limit; the service returned healthy/idle.

The owned C17/CUDA path now executes the **original 48-layer model** on `.158`.
The first 34-token prompt / 32-token greedy output agrees with the acquired
TensorFold reference on every output ID. LIE measured 0.493 s prefill-to-sample
and 22.24 token/s over the 31 inter-output intervals, excluding 124.67 s loading.
This is one short smoke, not matched performance: context/session capacity and
measurement boundaries differ from the reference. See the
[original-model receipt](docs/benchmarks/2026-10-03/dgx-original-ar/verification.json).
MTP and vision are owned by another fork; this worktree continues the base
engine, native batching and shared-client integration.

AR sessions now reserve one vocabulary row independently of prefill chunk size.
Matched metadata-only plans for the original model save **1016622080 bytes per
session** at chunk2048, or **5083110400 bytes at C5**. Four focused native Debug/
ASan tests and synthetic GPU graph/session memcheck/initcheck pass, with unchanged
logits and generated IDs. See the
[memory receipt](docs/benchmarks/2026-10-03/dgx-logits-memory/verification.json).
The authorized original-model stop/restore smoke passes as described above;
these allocation plans remain separate from measured performance.

The shared generator now skips unused vocabulary heads and readbacks on
intermediate prefill chunks. Native `.158` qualification passes six focused
Debug and ASan/UBSan CTests, synthetic GPU checks and graph/generation
memcheck/initcheck. With two prompt15/chunk7 requests, head calls and logits
copies each fall from 14 to 10 with identical generated IDs. No inference thread
is added. `--prefill-heads` retains the previous path for comparison. See the
[state-only prefill receipt](docs/benchmarks/2026-10-03/dgx-prefill-state/verification.json);
original-model throughput gains remain to measure.

The CUDA build now supplies an experimental C17
[`synapse-lie-bench` client](docs/CUDA-BENCH.md) over the shared generator. It
accepts physical token files, plans memory without loading weights, runs bounded
C1/concurrent AR and records exact IDs plus separate loading/prefill-to-sample/
output timings in JSONL. Native 40/40 Debug/ASan suites and synthetic GPU
memcheck/initcheck pass. Original metadata plans cover 128K and 258000-token
inputs. Original execution now passes through 128K on a controlled repetitive
prompt; long-context quality and repeated matched performance remain unqualified.

The optimized `dgx-spark-cuda-release` preset now passes focused native CPU,
synthetic GPU and memcheck checks, with test assertions preserved. An original
34-token/32-output AR reference has been acquired and LIE reproduces its IDs
in the original-model smoke above. See the
[Release/reference receipt](docs/benchmarks/2026-10-03/dgx-release-reference/verification.json).

The [benchmark reporter](docs/CUDA-BENCH.md#offline-reports-and-figures) now reads
CUDA JSONL and exports complete per-request/per-run CSV, JSON and optional
SVG/PNG figures. It distinguishes prefill-to-sample, inter-output and total
generation-wall rates. Raw observations retain their provenance limits;
automatic model ranking requires identity metadata absent from CUDA v1.

The [shared C17 generation controller](docs/GENERATION.md) now connects chunked
prefill, position-keyed sampling and output credits to the asynchronous CUDA
session. Two requests share one I/O worker with independent cancellation and
held-output pressure. Native Debug/ASan suites pass 39/39; synthetic GPU
composition, memcheck and initcheck pass. No inference thread is added. Original
threaded worker/HTTP binding and matched performance remain in progress.

The [shared C17 sampler](docs/SAMPLING.md) now implements position-keyed
top-k/top-p/Gumbel choices and prompt-derived seeds. On `.158`, 436 reference
choice vectors, 128 uniform bit patterns and 22 prompt seeds agree with the
pinned TensorFold host rule; native Debug and ASan/UBSan suites pass 37/37.
It adds no advancing RNG state, inference thread or per-choice allocation.
Production client binding and matched model performance remain work.

The [shared C17 CUDA Qwen session](docs/CUDA-QWEN-SESSION.md) now binds the exact
weight store, graph/state, sparse PLE reads and asynchronous logits completion
outside HTTP. Two sessions share one bounded I/O worker with independent
cancellation. Native Debug/ASan suites and the complete synthetic GPU fixture,
including memcheck/initcheck, pass. The shared generator now connects sampling and output credits; production
worker dispatch and matched original-model performance remain in progress.

The [C17 staged CUDA text graph](docs/CUDA-QWEN-GRAPH.md) now connects embedding,
PLE, complete linear/attention layers and the final vocabulary head with shared
workspace and explicit state completion. A complete synthetic GPU checkpoint
passes PP/TG, asynchronous PLE and exact discard/recovery checks. Original
whole-model smoke passes; matched throughput qualification remains in progress.

The reusable [C17 CUDA completion bridge](docs/CUDA-COMPLETION.md) now supplies
reactor notifications with error observation and checked callback retirement.
The session waits on completion FDs for graph status and host logits; production
core scheduling remains integration work; the shared generator now publishes
bounded native token frames.

The [shared C17 model catalogue and CUDA loading owner](docs/CUDA-MODEL-WEIGHTS.md)
now collect these text-backbone weights with bounded staging, explicit memory
budgets and consumer pins. PLE tables remain on disk. The staged graph pins this
store; the model executor and shared-core integration remain work.

[Device fault propagation between layers](docs/CUDA-LAYER-GUARDS.md) now lets
linear and attention layers consume the preceding device status without a CPU
wait. Zero-status numerical equivalence and failure suppression are qualified
separately from the pending complete-model performance measurements.

The [C17 CUDA session-state owner](docs/CUDA-QWEN-STATE.md) now keeps accepted
and candidate recurrent/PLE state separate and advances the shared frontier only
after checked device completion. The staged graph now uses these transactions;
model-level reactive performance remains unmeasured.

The [shared bounded I/O queue](docs/IO.md) now runs sparse PLE reads on one
dedicated I/O worker, with completion notifications and consumer-held buffer
loans. Original-row and GPU staging checks preserve exact bytes. The synthetic
session submits current-window reads before its GPU stages. Next-chunk
read-ahead and its measured overlap benefit remain pending.

Primarily C17, initially targeting Qwen3.8 Flash Next on AMD Strix Halo. An
**explicit embedded Gufo adapter** bootstraps inference; it is subsequently
refactored toward LIE-owned model/session/memory/execution. Delegation is not
reimplementation. See the [backend evolution contract](docs/BACKEND.md).

The isolated [DGX Spark preparation](docs/DGX-SPARK.md) records ARM64 build
checks and the [TensorFold execution path to extract](docs/TENSORFOLD-EXTRACTION.md)
for the already downloaded MLX affine32 checkpoint on `.158`. It includes pinned
source/settings, PLE SSD overlap, long-context QSA selection, quantized KV and
MTP requirements. The first [C17 weight-input library](docs/WEIGHTS.md) now provides
bounded whole-index/shard reads, affine4 row staging and TensorFold fragment
packing without requantization. The C reader and [Qwen configuration mapping](docs/QWEN-MLX-CONFIG.md)
now open all 3747 tensors in the actual 22-shard checkpoint on `.158`, reading
metadata only. The opt-in [CUDA affine32 operators](docs/CUDA-QMM.md)
now pass native GB10 numerical and memory/race checks behind a C ABI.
The [grouped MoE projections](docs/CUDA-EXPERTS.md) also pass synthetic and
selected original-weight GPU checks for gate/up and down, with C17 expert-plane
reads/packing and a reusable GPU grouping plan. This includes batch/C1 row
invariance and memory/race checks for the projections.
The subsequent [C17 MoE composition](docs/CUDA-MOE.md) now adds
the CUDA router, deterministic top-k, shared gate and ordered combination. It
passes the complete first-layer MoE branch with the original 513-entry table,
including native batch/C1 and CUDA Graph replay checks.
The [C17 DeltaNet composition](docs/CUDA-GDN.md) adds asynchronous prefill,
decode and accepted-prefix state reconstruction, with explicit immutable input
states and caller-owned candidate buffers. Its [original-weight branch](docs/CUDA-GDN-BLOCK.md)
now includes both affine32 projections and a C model-weight binding, with native
chunk/graph invariants and reuse of DeltaNet group sums.
The [C17 hyper-connection operators](docs/CUDA-HC.md) add residual writeback,
normalization, split-K readout and stream mixing. Fourteen native synthetic
PP/TG cases pass independent GPU arithmetic checks and exact chunk/graph/alias
invariants. The C17 HC binding and normalization convention detector also pass
ten original-weight cases across layer-zero attention/MLP HC and the final
mixer. The [C17 linear-layer composition](docs/CUDA-LINEAR-LAYER.md) now connects
both HCs, projected DeltaNet and the entire MoE table. Original layer-zero
PP/TG cases at 1/7/33 rows pass exact decomposed, chunk and graph comparisons,
with immutable inputs and guarded numerical candidates. Shared completion and
the fused small-row HC fast path remain work.
The [native QSA selector](docs/CUDA-QSA.md) preserves stable block IDs and tails
through synthetic 256K/1M-position tests, with the recipe's tiled radix path.
Its pooling/scoring path now includes text offsets and image-axis rotary history,
with same-stream fault propagation into selection.
The [Q/K/V preparation](docs/CUDA-ATTENTION-PREP.md) now adds RMS/RoPE and
H32/int8 cache writes, with the producer status guarding QSA on the device.
The [native attention and output gate](docs/CUDA-ATTENTION.md) now consume
selected BF16/int8 cache rows with device fault propagation and no host wait.
Int8 partials, merged output and gate match the compiled reference; original
attention projections and complete layer composition also pass their GPU checks.
The owned CUDA graph/session/generator now runs the complete original text
model through the shared physical-token client. Binding it to the production
HTTP executor remains pending, and Spark performance parity has not been measured.

## Current implementation: reactive OpenAI text/function API

The isolated `feature/openai-reactive-api` increment adds stateless Responses
JSON/typed SSE and per-sequence sampling to the same C demand-driven worker/flow.
See [API surface, reactive ownership and explicit limits](docs/OPENAI-REACTIVE.md).
It is not complete OpenAI platform coverage. Tests run on `.157`; CPU fixtures
and original-weight HIP evidence remain separate.

Native AR batching through eight rows and C17 cross-request RAM prefix reuse
are implemented. RAM retention is on by default (4 GiB, allocated lazily);
`--prefix-cache-mib 0` disables retention explicitly. Optional SSD persistence
is off and pending, as are MTP and vision. The
[separation assessment](docs/BACKEND.md#separation-assessment--2026-10-02) defines
the C17 engine/model ownership target and phased removal of C++ dependencies;
the [RAM/SSD state contract](docs/STATE.md) requires independent RAM reuse and
explicit opt-in persistence with directory, quota and bounded I/O controls.
The [shared-core contract](docs/ARCHITECTURE.md#shared-core-and-client-boundary)
places engine features behind a common C17 API for HTTP, direct benchmark
and future chat/eval clients. `lie_core` now owns model/job lifecycle, copied
normalized input, reactive scheduling and output retirement independently of HTTP.
`--suite core` exercises it directly with raw text or physical token IDs and
exports latency/prefill/throughput graphs. The [extraction receipt](docs/CORE-EXTRACTION.md)
records headless, Debug and ASan/UBSan checks on `.157`. The first
[GPU regression](docs/CORE-GPU-RESULT.md) also passes: identical tested tokens and
executor frontiers, native batching through C8 and fresh prefill through 128K,
with no sampled median regression beyond the declared 5% threshold. Full PP/TG,
client latency, thread observations and graphs are included in that report.
The subsequent [RAM-state GPU qualification](docs/STATE-GPU-RESULT.md) passes
16/16 arms: exact restored logits through 128K, cache-off numerical controls,
core C1/C2/C4/C8 and default-on HTTP. At 128K a repeated full-prefix hit reduces
core TTFT from 98.384 s to 0.225 s; full recomputation and first-capture costs
remain explicitly separate. This is reuse, not faster fresh prefill.

## Native tool API baseline

The C17 server now accepts OpenAI function tools, assistant calls and correlated
tool results, returning structured calls in JSON/SSE. The existing Qwen formatter
is used through the adapter; numerical kernels are unchanged. **Pi's standard
OpenAI provider has completed a real `read` tool round trip against the synthetic
CPU test server**, without a custom extension. The linked Gufo build and CPU
template checks pass. On this isolated branch, the original-weight HIP run now
passes a native function call/result and Responses JSON/SSE; see
[the exact GPU scope and cleanup](docs/OPENAI-GPU.md). Pi 0.87.1 also passes real read/edit/read against this GPU model over direct
HTTP on `.157:8000`; [HTTP 256K and Pi evidence](docs/HTTP-256K-PI.md) separates
that tool test from the successful 262075-token capacity requests.
See [server tools, limits and the normal Pi profile](docs/SERVER-TOOLS.md).

The original-weight records below precede the tool extension.

The C worker, bounded admission, reactive flow and HTTP nonstream/SSE path are
implemented. The optional HIP executable **links actual pinned Gufo code**.
On 2026-09-30 at 20:07 UTC, after a fresh operator handover and lease acquisition,
`t0-model-smoke-r4` ran the original UD-Q4_K_XL model on Strix Halo: all six
predeclared JSON/SSE requests passed, with identical content/usage/finish per
pair and clean shutdown. This is **LIE serving with embedded Gufo**, not an owned
numerical backend or full numerical/quality/performance qualification.

Earlier lock refusals and a subsequent runner defect are preserved, not erased
by this success. The runner fix has a CPU-only regression test.
See [the exact smoke scope and record](docs/T0-SMOKE.md).

Without a configured model, readiness remains 503, models is empty and chat is
503. No production fake-output switch exists. A separate `test-synthetic-server`
is visibly labelled `cpu-test-fixture-NOT-INFERENCE` and is never model evidence.
A scoped [C1 executor baseline](docs/C1-BASELINE.md) is now measured: at actual
prompts 502 / 2042 / 8191 tokens, median PP is 988.68 / 1642.65 / 1607.13 tok/s,
and TG128 is 26.851 / 26.049 / 25.965 tok/s. Three measured repetitions per size,
context 9216, chunk 2048, fresh sessions, original UD-Q4_K_XL, no HTTP or tuning.
This is embedded-provider throughput, not a reactive gain or independent comparison.
**v0.1, full numerical/hardware qualification and deployment remain open.**

New server source adds C per-request [PP/TG timings](docs/HTTP.md#per-request-executor-timings)
in JSON/SSE: completed synchronous executor-call wall time, excluding queue/credit
waits and HTTP delivery. CPU clock fixtures and the new original-weight lifecycle
run verify this contract; it is not a new throughput baseline. The C17
`synapse-lie-bench` now implements a simplified direct-executor AR depth and
concurrency suite, with optional SVG/PNG and CSV/JSON exports. Python handles
lease supervision and graph generation. See [usage and scope](docs/CONTEXT-COMPARISON.md)
and [methodology/prerequisites](docs/BENCHMARKING.md). The executable also has full-prompt `fresh` and a separate Python HTTP client
harness (`--suite http`), including exact corpus replay and multi-turn timing.
The [full-prefill/HTTP result](docs/FULL-PREFILL-HTTP-RESULT.md) reaches 258794
physical prompt tokens and records a real 100K follow-up. Cache/MTP execution,
cold-file loading and exact allocation peaks remain open.
The [test coverage and 1M gate](docs/TEST-COVERAGE-LONG-CONTEXT.md) list the remaining
work. A dedicated HTTP `long-context` preset prepares reproducible 256K/512K/768K/1M
workloads; the current LIE provider still supports native 256K only.

**The Q2 experiment has been withdrawn at the owner's request.** Its active
source, recipes, build helpers and tests are removed; rollback commit `ffca17e`
restored the original-Unsloth baseline `4307486`, before the new server tool work. The C17 server/runtime, original Gufo
adapter and UD measurements are retained. Git history, reports and local evidence
remain as an archive, not current build instructions or Q2 support.

**Current scope: a general OpenAI-compatible server and measured reactive
inference**, using the existing Unsloth model. Pi uses the standard client
protocol; no Pi-specific server interface is required. Q2 is deferred under the [replacement plan](docs/REPLAN.md):
measure a working native Q2 reference first, then compare the smallest integration
before undertaking another port. No performance preservation has been demonstrated.

The server now also validates returned executor frontiers and token-text bounds
before publication, fails closed across peers on provider contract errors, and
exposes dispatch/credit-stall diagnostics. The [T0 lifecycle protocol](docs/T0-LIFECYCLE.md)
exercises prefill/decode cancellation, a stalled SSE client, peer isolation and
recovery. Both its synthetic CPU checks and the separately admitted original-
weight **GPU run** (`t0-model-lifecycle-r1`, 23:01 UTC) pass. Final counters are
9 completed / 3 cancelled / 0 failed, no active/queued/blocked jobs, clean exit and
unchanged binary/model stat identities. This does not establish native batching,
GPU-kernel preemption, independent numerical equivalence or a reactive speedup.

## Reactive path

```text
HTTP admission -> bounded queue -> one device-owner worker -> lie_flow -> SSE write
                                          ^                              |
                                          +------ credits / release -----+
disconnect / deadline -> flow stop + executor cancellation latch -> safe retirement
```

Eight admitted jobs; one active sequence by default, optionally up to eight
with `--max-active`. The shared C inference dispatcher gathers prefilled rows
with available output credits and invokes native decode batches immediately.
A single ready row keeps the scalar path; no timer waits for peers. Each flow has eight
preallocated 256-byte token slots. Text-only SSE keeps a loan until its write
callback; nonstream and tool-enabled turns drain into bounded aggregation buffers.
Tool-enabled SSE publishes the validated complete message before its finish,
usage and DONE; it is not incremental argument streaming. Wakeups use eventfd/poll and
libuv, not periodic token polling. CPU fixtures exercise deterministic failure/
lifetime edges; the separately leased GPU lifecycle run covers bounded real-
model UTF-8, cancellation, slow-client pressure, peer progress and retirement.

[REACTIVE.md](docs/REACTIVE.md) specifies ownership and remaining gates. Reactive
scheduling **inside pure inference** is a separate [investigation](docs/INFERENCE-REACTIVE.md):
the shared ready-row dispatcher is implemented and GPU-tested on `.157`.
At eight users, median aggregate decode is **107.15 versus 26.08 token/s** on
the serial path (**4.11×**); C1 decode medians stay within 0.35% through occupied
128K. Physical inputs, outputs and full PP/TG frontier hashes agree. See
[complete PP/TG tables, graphs and limits](docs/REACTIVE-INFERENCE-RESULT.md).
This measures concurrent batching; numerical kernels remain unchanged and no
new HTTP latency improvement is claimed. The [implementation audit](docs/INFERENCE-REACTIVE.md#implementation-audit-how-far-the-reactive-flow-reaches)
records exactly where the flow stops; [prefill analysis](docs/PREFILL-ANALYSIS.md)
separates cold long prompts from cache-dependent follow-ups. No JVM, Project Reactor
or Reactive Streams TCK claim.

## CPU build and verification

Installed dependencies: Linux, C17 compiler, CMake, pkg-config, libuv, llhttp,
json-c, libcurl, Threads and libm. Python is development/test tooling only.
CPU benchmark tests additionally need installed OpenSSL Crypto development headers.
Nothing is installed by the build.

```sh
cmake -S . -B build/debug -G Ninja -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug -j1
ctest --test-dir build/debug --output-on-failure

# Use a fresh build label; local serial sanitizer check, no model:
cmake -S . -B build/new-cpu-label -G Ninja -DCMAKE_BUILD_TYPE=Debug -DLIE_SANITIZERS=ON
cmake --build build/new-cpu-label -j1
env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 \
  ctest --test-dir build/new-cpu-label --output-on-failure
# The .157 qualification capsules retain explicit source SHA-256 inventories.
```

Twenty-three CPU suites cover flow, parser/UTF-8/wire, worker, metrics, monitor parser,
C ABI layout, HTTP/monitor, HTTP/SSE with the separate synthetic executor,
CPU-only smoke-runner HTTP/identity checks, the executor benchmark contract,
per-request completed-call timing with a test-only deterministic clock,
executor failure/dispatch contracts, the HTTP lifecycle checker, native tool
protocol and HTTP tool round trips, Responses, shared inference dispatch,
256K admission, headless core ownership and direct/core/HTTP benchmark accounting. An additional formatter test is available
in the linked Gufo build; the installed-Pi integration check is separate.
The withdrawn Q2 tests remain only in Git history and local evidence.
The active tests cover bounded overload, stalled consumers, peer progress, disconnect,
in-flight cancellation, poison, error terminals and shutdown. They do not
qualify real model output, numerical equivalence, native batching, GPU faults,
state restore, memory fit or performance. No TSan/independent review claim.

## Explicit HIP build, local compilation only

Additional installed toolchain/libraries: C++20, HIP/ROCm, hipBLAS, hipBLASLt,
rocBLAS, hipCUB/rocPRIM headers, ICU, OpenSSL, PNG and JPEG. Runtime/source
provenance and licensing are in [third_party/README.md](third_party/README.md).

```sh
# Only on a fresh checkout; fetch refuses an existing source directory:
python3 -B tools/fetch-gufo.py
python3 -B tools/build-gufo.py new-gufo-label --qwen-only --state-access
cmake -S . -B build/new-link-label -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DLIE_GUFO_RUNTIME=ON -DLIE_GUFO_STATE_ACCESS=ON \
  -DGUFO_SOURCE="$PWD/.deps/gufo-state-access-new-gufo-label" \
  -DGUFO_BUILD="$PWD/build/new-gufo-label"
cmake --build build/new-link-label -j2
# Run build-info and tests only on the designated .157 verification host.
```

The Qwen-only build uses the upstream model target. The explicit state-access
variant adds only hash-checked friend declarations in two headers, in a separate
source tree; numerical code and pristine sources/archives remain unchanged.
This is a **LIE-owned build subset, not the complete upstream release build**.
It avoids an unrelated full-tree rocWMMA requirement, without fake headers.
Both source and private archives are verified before linking. Compiler commands,
failures, hashes and logs are retained. Verification masks GPU visibility, uses
private HOME/cache directories, and starts only no-model or synthetic tests.
No weights, kernel execution, remote build or dependency installation occurs.
The independent `LIE_GUFO_HEADER_CHECK` option still builds only an object.
The optional HIP build also provides `lie-executor-bench`; its real-model use is
lease-gated by `tools/bench-model.py` and the [C1 protocol](docs/C1-BASELINE.md).
The separate `test-synthetic-bench` is NOT-INFERENCE.

The same opt-in build provides `synapse-lie-bench` and the benchmark-only
`synapse-lie-bench-gufo-reference`. Both use the original HIP executor; the latter
exercises native upstream batching. On shared `.157`, real-model invocations
run under `tools/run-bench.py` with a fresh admitted manifest and four leases.
The new `--suite core` mode binds its input file to the run manifest and staged
SHA-256 inventory. Its first GPU qualification follows the
[shared-core regression protocol](docs/CORE-GPU-PROTOCOL.md).
`synapse-lie-bench --help` opens no model. Graphs can be generated afterwards:

```sh
python3 build/openai-tools-link-r1/synapse-lie-bench-report.py single.jsonl \
  --output charts --compare gufo-single.jsonl
```

The optional Matplotlib dependency is required only for graph export; no automatic
installation. CPU fixture plots are visibly marked NOT-INFERENCE.

After the coordinated lease, fresh preflight and private runtime setup—not as
part of the local verification—an original-weight candidate can be started with:

```sh
# On the qualified target, with private HOME/XDG_CACHE_HOME and the original
# read-only first shard. MODEL is explicitly supplied by the operator.
build/new-link-label/synapse-lie-server --model "$MODEL" \
  --context 4096 --prefill-chunk 2048 --max-active 1 \
  --port 8000 --management-port 19880
```

The RAM budget is shared by core clients, including `--suite core`; use explicit
RAM-off mode for full-prefill performance baselines. `--suite state --help`
describes the direct typed-state/full-logit qualification probe. Cache savings,
capture/restore costs and executed PP are separate metrics; see [STATE.md](docs/STATE.md).

Opening succeeds asynchronously on the worker; health becomes ready only after
model/executor open, and goes unavailable on poison. Readiness is not a quality
certificate. `--build-info` never opens a model. Diagnostics disclose source pin,
build label, delegated ownership, capabilities and `hardware_qualified:false`.
A build label locates evidence; it is not self-attestation.

The server accepts text `system/developer/user/assistant/tool` messages, OpenAI
function tools, per-sequence sampling (greedy by default), thinking off, 1–4096 output tokens and physical
context-budget validation. The [Pi profile](config/pi-unsloth.models.json) requires
`--context 262144` and direct LAN port 8000; use the supervised recipe in
[SERVER-TOOLS.md](docs/SERVER-TOOLS.md) rather than the small-context example above. Unsupported
controls/images are explicit errors. See [HTTP.md](docs/HTTP.md) for the subset.

## Management and monitor

```sh
build/debug/synapse-lie-server --port 19879 --management-port 19880
build/debug/synapse-lie-monitor check --url http://127.0.0.1:19880
# Exit 3 while model readiness is unavailable:
build/debug/synapse-lie-monitor check --require-ready
build/debug/synapse-lie-monitor watch --duration 10 --interval 1
build/debug/synapse-lie-monitor record --duration 10 --output run.jsonl
```

Open `http://127.0.0.1:19880/monitor`. Missing memory/latency/throughput
values remain null. The page is an en_US development fallback, not a localized
release GUI. SIGINT/SIGTERM waits for owned work/write retirement; cancellation
is not GPU preemption. **Keep loopback defaults:** no TLS/authentication exists.
No service, deployment, merge or publication is implied.

## Further contracts

[GPU performance results](docs/PERFORMANCE-RESULT.md) ·
[128K and native-batch comparison](docs/BENCHMARK-RESULTS.md) ·
[Performance protocol](docs/PERFORMANCE-PROTOCOL.md) ·
[DS4 coverage comparison](docs/DS4-COVERAGE.md)

[Progress/evidence](docs/PROGRESS.md) · [Architecture](docs/ARCHITECTURE.md) ·
[Execution ABI](docs/ABI.md) · [Metrics](docs/METRICS.md) ·
[State design—not implemented](docs/STATE.md) · [Baseline](docs/BASELINE.md) ·
[DS4 coordination](docs/COORDINATION.md)

Next: qualify the extracted core on the GPU with matched inputs, then implement
C-owned RAM prefix policy and complete hybrid capture/restore, followed by
optional SSD persistence, MTP/vision and measured T1/T2 extractions. Independent
numerical/quality and GPU failure gates remain open; future platform providers
require their own qualification. Native AR batching and real Pi read/edit/read
already have scoped original-weight evidence. Replayed tool history is not prefix reuse.
