# TensorFold execution path to extract for LIE on DGX Spark

The [whole-forward diagnostic](DGX-HC-BLEND.md) now compares both complete
originals on the fixed 64-token AR input: all 1,297 common captured fields
match. The native first DeltaNet/projection and corrected single-BF16-FMA
writeback are exact, with reactive contracts preserved. Complete native
forward still differs and performance acceptance remains open. Original
functions/source bytes remain unchanged; observers are diagnostic only.

Current owner-directed order: import and test the **complete unchanged upstream
path before further conversion or reordering**. The separate experimental
`LIE_TENSORFOLD_PATH` build imports the entire pinned source tree and the
reference recipe's eight patches; a small in-process C17 entry delegates to the
original engine for the performance baseline. It is not a completed C17 port
or production HTTP/reactive binding. See [source, API and test scope](TENSORFOLD-PATH.md).
The qualified owned C17/CUDA work below remains a separate implementation.

The complete v0.6.1 [C-entry baseline](TENSORFOLD-C-ENTRY.md) and
[shared C17 demand gate](TENSORFOLD-REACTIVE.md) now preserve original outputs
and measured rates through64K. Numerical conversion resumes against those
controls. The [native first HC correction](DGX-HC-ORDER.md) matches all11
retained original GPU fields exactly and adds no host wait, allocation or
thread. Full48-layer parity, native batching, production core jobs and matched
native performance remain acceptance gates; the complete original numerical
path is still available unchanged.

The [complete speculative campaign](TENSORFOLD-DECODE.md) now enables the
unchanged upstream MTP6/confidence0.6 and prompt-lookup path. Direct/C17-entry
decode is55.58/55.66 token/s on short prose, five measured trials, and
102.73/102.87 on predictable128K counting, one observation each. Its long
prefill is2155.19/2152.72 token/s. The CLI now selects `--drafts on|off` explicitly;
defaultoff retains AR behavior. Numerical/model/scheduler source is unchanged,
and the custom MTP/vision port remains with the other fork. Full native C17,
reactive/shared-client and published-headline parity remain acceptance gates.

The unchanged imported path now has complete 8K and 128K AR baselines. At 128K,
direct/C17-entry prefill is2246.81/2239.81 and decode30.85/30.96 token/s, one
observation each, with drafts off. These are not the recipe's speculative
62.4 token/s short-context prose result. The additional owner-supplied
[Spark recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark)
uses vLLM and an NVFP4 checkpoint with MTP3/FP8 KV; it is a separate comparator,
not the imported MLX4/int8 TensorFold engine. Benchmark protocols must retain
context occupancy, draft mode, output length, sampling and workload identity.
See [full values](TENSORFOLD-PATH.md#128k-complete-path-baseline).

Status: **C17 weight ownership, numerical text stages and shared CUDA session
qualified; shared generation and physical-token benchmark execute the original
model; 32-token greedy reference smoke passes; matched performance pending**.
Date: 2026-10-03.
Worktree: `feature/dgx-spark`, based on
the qualified AMD checkpoint `07427b1`. The owner's target is the same checkpoint
and comparable performance on `.158`, preserving the shared C17 reactive engine.

## Current integration scope — 2026-10-03

The original 48-layer text path executes without Python/PyTorch model forwarding.
The [first whole-model smoke](benchmarks/2026-10-03/dgx-original-ar/verification.json)
reproduces all 32 acquired-reference output IDs. Its 22.24 inter-output token/s
is a single short observation, not a matched speedup or the final target.
The owner assigns **MTP and vision to another fork**. This worktree owns base
CUDA execution, native multisequence batching, shared workspace/reactive
scheduling, client binding and whole-model performance qualification. Integrate
those paths as complete working increments, using focused regression checks
plus original-model measurements rather than a new campaign per small component.

The [8K/128K before/after campaign](DGX-ATTENTION-TILES.md) now runs the full
original model at capacity262144/chunk2048 with identical greedy output IDs.
Bounded attention scratch saves 673.7 MiB per session; its single-observation
timings show no consistent prefill gain. Native batching, shared prefill
workspace, next-chunk PLE reads and shared-client binding remain open.

The [8K CUDA profile and attention layout comparison](DGX-ATTENTION-LAYOUT.md)
identify attention chunks as the largest C1 kernel cost. The owned kernel now
distributes shared-memory operands across banks while preserving TensorFold's
arithmetic and all C17 state/completion contracts. Focused native oracle,
fault/cache, tiled-block and CUDA sanitizer checks pass. This is integrated in
the complete 48-layer path; the remaining performance gap still requires the
other optimized engine paths, including small-row HC fusion and GPU sampling
candidates, alongside native batching/client work.

The subsequent [vector cache-read comparison](DGX-ATTENTION-VECTOR.md) increases
observed 8K prefill from 1085.49 to 1853.10 token/s and decode from 18.84 to 24.12
token/s with identical output IDs. One pair is complete; the 128K candidate is
thermally interrupted with no rate. The trace now prioritizes PLE I/O alongside
the remaining numerical paths: 0.230 s of decode gaps occur at the PLE boundary,
without an isolated causal measurement yet. The configured five-slot reference
uses eager MultiDecoder execution (`graphs=None`); optional one-slot CUDA graphs
are not the explanation for this comparator's measured advantage. MTP/vision
remain assigned to the other fork.

The [native PLE read pool](DGX-PLE-POOL.md) now ports the recipe's read
parallelism into the shared C17 runtime, with bounded scratch and complete
retirement. Original 8K output IDs match at 1/16/64 workers; the historical
16-worker arm observes 1983.58 prefill / 26.95 decode token/s versus the serial
control's 1781.33/21.75. New native SSD comparisons select 64 to match the
source configuration.
The OS/CUDA trace confirms parallel preads and overlap; this remains a single
comparison, with target parity open. Next-chunk read-ahead, remaining fused
numerics, native GPU batching and production shared-client binding remain work.

## Exact reference, including the existing server

The owner's [Mia AI page](https://mia-ai.net/models/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
could not be fetched by the browser. Its official
[recipe repository](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold)
was fetched independently; no start, preparation, installation, or publication
script was executed. The following identities are deliberately distinct:

| Input | Audited identity |
| --- | --- |
| TensorFold v0.3.6.3 | `191188075bca56a7c71074a79375eb4c1cb22e1c` (annotated tag object `ffa3202c7966e724b4d6e22cb10ab46db6204060`) |
| Current official recipe | `c506d4c1498a32be7f8f9bd5555a2105caea9c10` |
| Recipe checkout observed on `.158` | `856bb6be4b58ce6a6727e6d071fb1c52f3f80e6e`; local banner/config edits retained |
| Existing image ID | `sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a` |
| Existing image patch label | `5f313914582d`: patches 0001–0008 |
| Those eight patches, concatenated SHA-256 | `5f313914582debc3ce8c54649a6e379ecb263cab7ab02c58c0702d27bcb7d1af` |
| Current recipe's nine default patches | `c1f5d72f8d160bd36f910338cbfdd9cfe68206849c6240bdf7914644cb31f847` |
| Checkpoint | `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP`, HF revision `dadefa8066e3be900a0d148d0f5a2f4eb1cf6534` |

All eight local recipe patch hashes match the corresponding independently fetched
official files. The image label and checkout are observations, not a byte audit
of every installed container module. The additional current patches (many-image
support and opt-in language draft vocabularies) are not part of this observed
baseline. Never update the running reference as part of an LIE comparison.

The existing `qwen38-flash-next-tf` container has served on **port 8000** since
2026-09-30T21:08:15Z. Read-only inspection found GB10, ARM64, NVIDIA driver
580.178.04, host CUDA compiler 13.0.88 under `/usr/local/cuda/bin` (not in PATH),
and approximately 103 GiB attributed to its GPU process. That initial observation did not mutate the service. Subsequently, the owner
authorized stopping TensorFold for experiments on the dedicated `.158`. The
original-model smoke stopped and restored the same pinned container with its
configuration preserved; its new PID/start identity is recorded in the receipt.

Observed settings: five slots, 262144 prompt/reply tokens, int8 KV, six MTP drafts,
confidence 0.60, PLE from SSD, vision and thinking enabled, temperature 1.0,
top-p 0.95, top-k 20, prompt chunks 2048, prompt-copy drafts enabled. The explicit
configuration is also retained in
[`config/dgx-spark-tensorfold-baseline.json`](../config/dgx-spark-tensorfold-baseline.json).

## Same checkpoint means MLX affine quantization

The metadata-only inspector read **527431 header bytes** across **22 Safetensors
shards**, checked **3747 indexed tensors** and their declared shapes/extents, and
did not read or hash tensor payloads. Tensor bytes total **113209155128**.
This is structural/identity evidence, not whole-weight integrity qualification.

| Tensor group | Payload bytes from headers | Consequence |
| --- | ---: | --- |
| PLE embedding tables | 32000153600 | About 29.80 GiB; candidate for sparse SSD reads |
| MTP | 1631332416 | Draft weights already present; predictor execution still has to be ported |
| Vision | 897862112 | Tower already present; not evidence of LIE vision support |
| Other | 78679807000 | Includes main model and non-table state/parameters |

The model uses packed **U32 words holding eight 4-bit values**, with BF16 scale
and bias per group of 32: `w = q * scale + bias`. This is neither LIE's existing
GGUF UD-Q4_K_XL layout nor NVIDIA NVFP4. Renaming the format or converting it to
another 4-bit scheme would invalidate the same-checkpoint comparison.
TensorFold repacks the same nibbles for its CUDA lane layout; a faithful LIE
loader must preserve every code, scale and bias. Sources:
[model qmm](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/families/qwen4_exp/cuda/qmm.py),
[shared packing and dispatch](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/cuda/kernels/qmm.py).

## Actual execution sequence

```mermaid
flowchart TD
    A[Same checkpoint, tokenizer, template and sampling] --> B[C core admission and prefix lookup]
    B --> C[Chunk: token IDs and PLE row IDs]
    C --> D[Consume completed PLE reads and stage GPU input]
    D --> E[GPU forward for chunk N]
    D --> F[Read PLE rows for chunk N+1 from SSD]
    F --> D
    E --> G[Commit complete hybrid frontier]
    G --> C
    G --> H[Last prompt row: target sample]
    H --> I[MTP or prompt-copy proposals]
    I --> J[Batch pending tokens and proposals across ready requests]
    J --> K[Target forward and position-keyed verification]
    K --> L[Commit accepted prefix; retire rejected state]
    L --> M[Publish only committed tokens through reserved credit]
    L --> I
```

In LIE, completion of F must wake the existing owner through a bounded completion
queue; it must not own a model session or invoke HTTP. The current completed-call
executor contract remains completed: a future asynchronous submission must have
an explicit completion/lifetime contract, rather than returning `LIE_OK` early.

### PLE I/O overlap: the first prefill target

The pinned Gufo path on Strix Halo **already keeps ngram tables on disk** and
overlaps their reads with preceding GPU layers. `NgramTable::Open` opens an owned
FD with `O_DIRECT` when available (buffered fallback), allocates a quantized-row
cache with an 8 MiB budget, and starts up to 32 resident I/O workers. `StartRead`
deduplicates rows and sorts larger gathers; `ReadOne` reads the requested row's
aligned file window with `pread`. It does not populate the whole table from the
GGUF mapping. `PleFetch` starts the current chunk's gather before forward;
`Ple`/`WaitPle` consume it at the PLE layer. Decode graph replay is split at that
layer to preserve the overlap; the native batch path also starts reads early.
Sources at LIE's existing pin:
[ngram reader](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/src/models/qwen38_flash_next/ngram.cpp),
[HIP executor](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/src/models/qwen38_flash_next/kernels/rocm/executor.cpp),
[batch path](https://github.com/gufo-org/gufo/blob/f783fedb9bea2ec7de941f6da4e02f4a4596b29e/src/models/qwen38_flash_next/kernels/rocm/batch.cpp).

The TensorFold patch's additional scheduling distinction is **next-chunk**
read-ahead, not the existence of on-demand SSD reads or I/O/GPU overlap. LIE's
Gufo adapter already inherits the latter. Extracting that mechanism into C17
preserves existing behavior; only a matched incremental comparison can establish
an improvement. The two paths also use different weight encodings and row
conversion/staging, so their raw rates cannot isolate a scheduling benefit.

Patch 0002 splits `forward` into host `stage` and GPU `compute`. After staging
chunk N, it computes the ngram history for N+1 and requests those rows before
executing N. The existing read-ahead helper has a single background executor and
a two-entry lookup map. Its map eviction does **not** establish a bounded work
queue or cancel an already submitted future: LIE must implement its own strict
request/byte limits and retirement. Source:
[read-ahead patch](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/c506d4c1498a32be7f8f9bd5555a2105caea9c10/patches/0002-flash-next-ssd-read-ahead.patch),
[upstream helper](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/families/qwen4_exp/host_table.py).

Patch 0003 removes the Python/GIL cost of row reads. It deduplicates row IDs,
coalesces adjacent file spans up to 1 MiB, reads packed words/scales/biases and
scatters them back in the requested order. The native path requests up to 64
workers (caller participates); this is an I/O policy, not 64 inference owners.
The `pread` loop handles EINTR and short reads. LIE should retain the algorithm
with a bounded C17 I/O pool, pinned file/buffer ownership and explicit shutdown,
without the upstream process-lifetime singleton or a hidden Python fallback.
Source: [native reader patch](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/c506d4c1498a32be7f8f9bd5555a2105caea9c10/patches/0003-flash-next-ssd-native-reader.patch).

The measured hypothesis is overlap: a chunk's critical path can approach
`max(read_next, gpu_current)` rather than their sum, after pipeline startup.
That is a concrete use for reactive inference. It does not predict a speedup
when I/O is already hidden or when all PLE tables are resident.

**PLE storage, active quantized KV, RAM prefix checkpoints and SSD checkpoint
persistence are four different resources.** The recipe's `--ple-on-ssd` is
read-only sparse weight access, not KV paging. Preserve separate options and
metrics; the owner's RAM-on / SSD-opt-in cache policy is unchanged. Matching
this reference explicitly selects PLE SSD access in the comparison profile.

### Long-context sparse selection

Patch 0004 avoids holding the entire sparse-index score row in registers. When
the rounded block count exceeds 32768 (compression ratio four), selection uses
4096-element tiles and four 8-bit radix histogram passes, followed by an ordered
write of chosen block IDs and the incomplete tail. Ties choose lower block IDs.
The cutoff is based on the launch/context bound, not simply the currently used
token count. The port must preserve score ordering, ties, tails and selected
IDs before any timing claim. This changes selection overhead; it does not make
every component of fresh prefill independent of context length. Source:
[tiled selection patch](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/c506d4c1498a32be7f8f9bd5555a2105caea9c10/patches/0004-flash-next-qsa-tiled-select.patch).

The [native C17/CUDA selector](CUDA-QSA.md) now implements both selection paths,
with exact synthetic GPU heap-oracle checks through 1M positions, ordered ties,
tail handling and the launch-bound threshold. Pooling/scoring now also have
native C contracts and GPU implementations, including text offsets and absolute
image rotary history. Their fault words feed guarded selection on the same
stream. [Q/K/V preparation](CUDA-ATTENTION-PREP.md) now supports BF16/int8 candidate
caches, H32 and all rotary modes. [Native attention/gating](CUDA-ATTENTION.md)
now reads selected BF16/int8 keys, preserves the compiled softmax/MMA/H32
arithmetic and propagates faults without a host wait. The [original-weight
attention branch](CUDA-ATTN-BLOCK.md) now binds both projections and four norms,
composes the entire branch from C17 and suppresses output projection on upstream
failure. The [complete attention layer](CUDA-ATTN-LAYER.md) now joins both HCs
and MoE with shared guards; no full-model context or speed claim follows.

### CUDA kernels and arithmetic identity

TensorFold's model orchestration is Python/PyTorch with both native CUDA and
Triton kernels. A C wrapper around its HTTP server would retain that engine;
it would not meet LIE's ownership requirement. The extraction boundary is a C
buffer/shape/stride/workspace API to selected numerical kernels, with the layer
graph and resource policy owned by LIE.

| Source family | What LIE needs |
| --- | --- |
| `cuda/kernels/qmm*.cu`, `qmm_frag.cuh`, model `qmm.py` | Exact affine32 packing; separate PP/TG arithmetic; shape-based split-K and ordered reduction; ragged rows/alignment |
| `cuda/experts.py`, `experts.cu`; model `forward.py` | MoE routing, gather/scatter, fused projections and hyper-connections; avoid host dequantization or dense expansion |
| model `gdn.cu`, `gdn_io.cu`, `gdn.py`, `gdn_io.py` | DeltaNet chunked prefill, decode state, accepted-prefix replay and convolution history |
| model `attention.py`, `kvquant.py`, `kvcache.py` | QSA scoring/selection, rotary positions, quantized cache writes/reads and scales |
| model `glue.py`, `ngram.py`, `mtp.py` | Norm/gates/residuals, PLE identity/staging, draft-head forward |

The PP matmul rounds dequantized weights to BF16 and uses one FP32 accumulation
chain; TG uses ordered affine group arithmetic and fixed split-K. The upstream
code explicitly distinguishes them. Do not demand or advertise PP-vs-TG bit
identity where the reference does not. Check row/chunk invariance within each
path, numerical error versus its matching reference, and end-to-end output.
Source: [native qmm](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/cuda/kernels/qmm.cu).

KV int8 is not a raw integer cast: it uses H32 rotation, groups of 32, FP16
absmax scales and a midpoint quantizer. The attention path consumes that
representation. It needs a distinct state dtype/packing/codec identity; it
cannot restore the current HIP attention buffers by byte reinterpretation.
It is a lossy cache representation. Speed-patch output equality with the same
int8 reference does not establish equivalence to BF16 KV or another checkpoint.
Source: [KV representation](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/families/qwen4_exp/cuda/kvcache.py).

### MTP and concurrent rounds

For five slots and six drafts, the verification buffer admits up to **35 rows**
(one pending token plus up to six proposals per request). Target verification
accepts the matching prefix, commits/replays recurrent state at that frontier,
and handles MTP cache rollback separately. The next proposals are generated
across active streams. Patch 0007 may instead propose copied text after an
eight-token match, still verified by the target. Sources:
[multi-request decoder](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/families/qwen4_exp/cuda/multi.py),
[copy drafts](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/c506d4c1498a32be7f8f9bd5555a2105caea9c10/patches/0007-flash-next-copy-drafts.patch).

The source uses Gumbel draws keyed by seed, absolute position and token ID,
including deterministic candidate ordering. This lets its speculation match
its own serial sampler. LIE's current Gufo sampler has a different RNG contract:
the same seed is not sufficient for cross-engine sampled equality. First compare
greedy paths and captured logits; port/qualify the keyed sampler as a separate
identity before claiming the reference's sampled equality. Source:
[exact sampling](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/engine/exact_sampling.py).

**The observed five-slot path is eager, without CUDA Graphs**, even for a single
active request. `FlashNextEngine` chooses `MultiDecoder` when configured slots
exceed one; `_slot` explicitly sets `graphs=None`. The one-slot `Engine` has
separate graph capture by row count, context bucket and recurrent-buffer parity.
Do not attribute five-slot recipe performance to the graph path, or mix these
two baselines. Source:
[engine selection](https://github.com/ashhart/TensorFold/blob/191188075bca56a7c71074a79375eb4c1cb22e1c/src/tensorfold/families/qwen4_exp/cuda/engine.py).

LIE executor ABI 2 currently publishes at most one AR token per row. MTP requires
a new versioned committed-token vector contract, reserved output credit for the
maximum burst, verified positions and per-row cancellation. Keep one inference
owner. I/O helpers and GPU batching must not become one owner/thread per request.
The upstream unbounded Python queues and full-prompt admission are not LIE's
backpressure implementation.

## Implementation order and acceptance

The first slice now implements [C17 shard metadata/row reads and affine32
packing](WEIGHTS.md), preserving quantized bits and the TensorFold fragment
layout. The [raw-pointer CUDA primitive](CUDA-QMM.md) now passes 30 synthetic
PP/TG cases on native GB10, memory/race checks and ARM64 core sanitizers.
Whole-checkpoint index and [typed config parsing](QWEN-MLX-CONFIG.md) now pass
native ARM64 checks against all 3747 indexed tensors in the actual snapshot.
The [grouped expert port](CUDA-EXPERTS.md) and [C17 MoE composition](CUDA-MOE.md)
now execute the complete first-layer expert branch with original weights,
synthetic activations, deterministic routing and graph/batch checks. Broader
original-weight parity, the full tensor graph and model quality/performance remain.
The [DeltaNet primitive](CUDA-GDN.md) now supplies C17-owned submission of
prefill/decode and candidate-state reconstruction, with synthetic native
chunk/replay/graph invariants. Its [projected branch](CUDA-GDN-BLOCK.md) now binds
and executes both original affine32 projections and the recurrence parameters.
The [hyper-connection operators](CUDA-HC.md) now pass native synthetic readout,
writeback, 32-slice down projection and graph/chunk checks. Original HC binding
and normalization-convention loading now pass ten native cases across layer-zero
attention/MLP HC and the final mixer. The [first linear layer](CUDA-LINEAR-LAYER.md)
now connects both HCs, projected DeltaNet and all 513 MoE entries with C17
orchestration, shared sums and deferred combination. Original-weight PP/TG
composition, chunk/graph and candidate-fault checks pass on synthetic inputs.
The [original-weight attention branch](CUDA-ATTN-BLOCK.md) now connects its
projections and complete int8 QSA path on one stream. The reference's fused
small-row HC path remains a performance gate. The [complete attention layer](CUDA-ATTN-LAYER.md)
now connects HC/attention/MoE and propagates faults without CPU waits.
[Token embedding and the final HC/head](CUDA-MODEL-IO.md) now preserve separate
quantized input/output matrices and pass native full-vocabulary projection
checks. [PLE](CUDA-PLE.md) now adds C17 n-gram indexing and sparse affine4 reads,
GPU gating/convolution and explicit accepted-prefix candidates. The original
table stays on disk; a bounded asynchronous I/O owner, sampling and the complete
model/reactive owner are still required. Component graph replay does not yet
establish end-to-end overlap or throughput parity.

The [shared C17 catalogue and CUDA loading owner](CUDA-MODEL-WEIGHTS.md) now
unify all text-backbone bindings, preserve quantized packing and enforce budgets,
pins and drained failure retirement. Selected original groups compare byte-exactly
and the complete original linear layer runs through the shared store in PP/TG.
The metadata plan declares 78721167360 resident packed weight bytes, excluding
the 32000153600-byte disk table, MTP/vision and all session/runtime overhead.
This advances model ownership; session composition is described below. Sampling
and the comparative performance matrix remain pending.

[Cross-layer device guards](CUDA-LAYER-GUARDS.md) now connect incoming status
through DeltaNet and complete linear/attention layers without a CPU wait.
Original-weight zero-guard equivalence and fault propagation are qualified
separately; this adds no throughput claim or complete-model capability.

The [shared bounded I/O queue](IO.md) now provides a C17 worker/completion path
for sparse PLE gather, with copied descriptors, cancellation and consumer loans
through H2D completion. Original table rows compare exactly on host and device.
Full-model scheduling of this read-ahead and its overlap benefit remain unproven.

The [C17 CUDA session-state owner](CUDA-QWEN-STATE.md) now owns double
recurrent/conv/PLE banks, append-only KV/index storage, staged IDs and explicit
whole-window acceptance after event completion. Native CPU failure injection
and GPU byte fixtures qualify those lifetimes.

The [staged C17 text graph](CUDA-QWEN-GRAPH.md) now composes embedding, PLE,
decoder layers and head with reusable scratch and explicit completion. A full
synthetic GPU checkpoint passes PP/TG, asynchronous sparse reads, cancellation
and exact discard/recovery. This establishes neither original-model generation
nor measured overlap/throughput. The subsequent shared session composes these
resources; tokenizer/sampling and committed output remain required.
Attention still uses full-window scratch, small-row HC is unfused, and shared
scratch does not preserve MTP replay intermediates; those are explicit remaining
performance/feature differences, together with native batching and capture.

The subsequent [C17 completion bridge](CUDA-COMPLETION.md) supplies reusable
notice/watchdog FDs and owner-side CUDA event/error observation. The synthetic
graph now waits on those FDs, with callback storage drained before stream
destruction. Production model/core scheduling, sampling and output integration
remain required; no original-model throughput gain is established by this step.

The [shared C17 Qwen session](CUDA-QWEN-SESSION.md) now constructs graph/state
from one exact weight store, admits bounded current-window PLE reads and advances
GPU stages without normal waits or allocations. It returns host last-row logits
after explicit completion/readback, then accepts or discards the input window.
Two sessions interleave on one I/O worker with independent cancellation; this is
not native GPU batching. The 47-window synthetic GPU fixture and 12 direct graph
comparisons pass memcheck/initcheck. The generator below adds sampling/output
credits. Original-model generation, production worker integration, portable
checkpoint identity and the
recipe's next-chunk read-ahead remain work. No performance parity is claimed.

The [shared C17 keyed sampler](SAMPLING.md) now matches the pinned reference's
host rule on 436 synthetic choice vectors, 128 exact uniform bit patterns and
22 prompt-derived seeds, including full vocabulary 248320. Final native Debug
and ASan/UBSan suites pass 37/37. It selects from completed host BF16/F32 logits
without per-choice allocation or RNG advancement. Production worker dispatch,
GPU candidate extraction, penalties/logprobs and
original-model sampled equality remain work. Full-vocabulary host-rule agreement
does not qualify the reference CUDA top-k truncation under large boundary ties.

The [C17 asynchronous generator](GENERATION.md) now connects the CUDA session
and sampler to physical prompt chunking, accepted input and bounded native token
output. Twelve synthetic requests interleave over one I/O worker, with independent
cancellation and exact agreement to manually driven session/sampler predictions.
Native 39/39 Debug/ASan suites plus GPU memcheck/initcheck pass. This completes
the reusable controller composition; original-model AR, tokenizer and production
worker/HTTP binding remain work. No speedup is inferred from the fixture.

The [CUDA physical-token benchmark](CUDA-BENCH.md) now drives that shared
controller with explicit budgets and separate loading/prefill-to-sample/output
timings. Synthetic C1/C2 and memory checks pass. Actual original metadata plans
include 131072 and 258000-token input and C5, without reading tensor payloads.
Original-model AR, an optimized build and repeated matched performance remain
pending; the new CUDA JSONL schema still needs chart export.

1. **Same-format input and numerical primitive**: bounded C17 Safetensors/model
   metadata and affine32 loader/packing; C CUDA boundary; one raw-pointer qmm
   primitive stripped of ATen wrappers. Validate packed bytes and PP/TG operators
   on ragged/aligned shapes before full-model integration. No CPU forward.
2. **One-session CUDA AR**: LIE-owned Qwen graph/state over selected kernels,
   including DeltaNet, hyper-connections, MoE, PLE and QSA; explicit PLE read-only
   SSD mode and int8 KV. Compare same physical tokens/weights to serial TensorFold.
3. **Bounded overlap and long-context kernels**: stage/compute split, owned I/O
   completions, tiled selection, cache accounting. Verify cancellation/drain,
   late completions, failed/short reads and 8K through 256K frontiers.
4. **MTP and native concurrent verification**: keyed sampler, predictor identity,
   accepted-prefix rollback, output reservations and draft/accept counters; C1,
   C2, C4 and C5 under the same admitted slot count. This is required for a fair
   comparison to the recipe's headline TG, not a later optional speed claim.
5. **Vision and remaining features**: the same checkpoint tower, bounded inputs
   and 3-D rotary positions through shared model events; then optional one-slot
   graph optimizations, each compared to its own control.

C17 owns orchestration, scheduling, memory and I/O policy. Native CUDA selected
numerical ports may remain CUDA/C++ initially, with TensorFold's MIT notice;
this is not complete C++ removal. Triton kernel translation is a separate
numerical port, not an import of the Python serving engine. No new unused public
device-vtable framework has been added by this audit.

## Performance comparison that can support parity

The recipe publishes 62.4 tok/s for one prose request, 119.3 aggregate for five,
and 2200 prefill tok/s at 131110 prompt tokens. Those are **author results**,
not measurements made here. Its PP table used four configured slots and 4096-row
text chunks, while the observed server has five slots, vision and 2048-row chunks.
Source: [published measurements](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Single-DGX-Spark-TensorFold/blob/c506d4c1498a32be7f8f9bd5555a2105caea9c10/README.md#performance).

Use the existing server identity as the first reference, then an isolated,
coordinated matched reference if a launch change is needed. Save exact physical
prompts and request bodies, template/tokenizer identities, full output hashes,
termination, sampling, cache hits and draft counters. Separate:

- Fresh random-prompt PP at 8192/16384/32768/65536/131072/195000 and near-native
  256K, reserving output and speculative space; three measured repeats after
  warm-up. Report actual token counts, not requested labels.
- TG with C1/C2/C4/C5, prose/code/repetition workloads, AR and MTP; same configured
  slots for every matched pair. Report per-job TG and aggregate total-wall rate.
- RAM-prefix reuse and PLE SSD read locality separately; a cache hit must not
  appear as faster fresh prefill. Cold filesystem state needs its own isolated
  protocol; do not drop system caches or perturb the live service.
- Server PP/decode wall times versus client TTFT, first reasoning/content
  separately, inter-token percentiles, total wall, memory headroom, I/O bytes,
  page faults and observed threads. Account for compilation/load/warm-up outside
  steady-state metrics, while reporting them separately.

The recipe's `tools/bench.py` generates new time-seeded random prompts per run
and does not reproduce every published context/concurrency row. Replaying its
generator independently for two engines would compare different inputs. Save a
corpus once, then replay both; extend LIE bench with explicit physical replay and
TensorFold stats before calling the comparison matched. LIE already has those
core workload inputs, but cannot execute this checkpoint yet.

Predeclare numerical/quality checks before promotion and a paired performance
bound (initial proposal: no median regression beyond 5%, with per-sample ranges
and enough repeats for observed variance). Speculation versus its own AR target,
MLX versus GGUF quality, C1 kernel throughput, multi-request throughput and HTTP
responsiveness are distinct gates. A source port or ARM build alone passes none
of the CUDA inference/performance gates.

No model run, weight conversion, heavyweight hash, install, tuning, container
change, service deployment or benchmark request occurred during this extraction.
Raw read-only observations are retained under local `evidence/dgx-158-*`; pinned
research source stays under this worktree's `.deps/`, outside `/tmp`.
Selected metadata and source-bound verification receipts are tracked in the
[audit bundle](benchmarks/2026-10-02/dgx-spark-audit/verification.json).
