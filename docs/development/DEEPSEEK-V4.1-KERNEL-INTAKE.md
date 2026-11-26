<!-- SPDX-License-Identifier: MIT -->
# DeepSeek V4.1 Flash integration

The shared LIE code now admits the official 1017 IQ2_XXS/Q2_K GGUF
catalogue and JoyAI tokenizer. The model metadata owner supplies
15,360 expert source records to the generic SSD expert cache contract.
The owner and inspector read metadata and tensor descriptors only.

The Engram layout follows upstream DS4. Both tables are represented as
disk ranges. The first starts at a host page boundary. The model owner
checks that every other tensor ends before that boundary and that the two
tables do not overlap. Future GPU providers can use the returned limit to
exclude both tables from their main weight mapping.

The same owner now opens bounded asynchronous Engram readers on the pinned
GGUF inode. It validates the compressed token map, eight multipliers, 48
prime entries and the table extents. Token hashing matches the upstream
n-gram history and image-mask semantics. It writes table-major row IDs to
feed both readers without a transpose. The graph must suppress Engram
addition for masked positions. The row reader expands each 264-byte
encoded row to 256 BF16-rounded values held in F32. Row I/O completion
releases the reader borrow. The caller retains staging through device
completion and commits history with the accepted token frontier.

The `LIE_DEEPSEEK41_HIP_KERNELS` build adds the gfx1151
`lie_deepseek41_hip` library. Its Engram stage takes a collected table's
rows after upload. It borrows the respective layer's F16 projection, two
F32 norm tensors, writable F32 residual and caller-owned scratch. The
singleton follows the shared-input DS4 ROCm projection. Batched
projection converts the staged input to F16 and uses the caller's
stream-bound rocBLAS handle. The gate rounds projected keys, projected
values and updated residuals at the upstream BF16 boundaries. The text
mask leaves the corresponding residuals untouched. The library is a
device stage for the future model executor. Host tests and local
gfx1151 compilation cover its current qualification.

The same device library supplies ratio-two KV pooling through
`lie_deepseek41_pool2.h`. Each output row combines two adjacent physical
tokens using the original per-channel score-weighted pool and BF16
rounding. The first token of an odd-frontier chunk combines with the
previous even token's saved KV and score rows. The caller binds the
output slice at `output_at` in its compressed cache. The stage updates
carry after pooling on the same stream. The caller advances the physical
frontier after completion. Host tests cover odd and even frontiers,
chunk partitions and invalid device spans. Both HIP stages compiled
locally for gfx1151.
The opt-in `lie-deepseek41-pool2-qualify` target compares the production
HIP stage with the scalar test oracle on synthetic operands. The gfx1151
run matched output and carry bit for bit for a single chunk and a split
that crosses odd frontiers. See the [qualification record](../PROGRESS.md#november-24--deepseek-v41-pair-pooling-on-strix-halo).
[Pinned DS4 pair pooling](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_deepseek41_cuda.cuh#L417).

The sparse index stage now scores groups of eight visible positions and
filters index scores in place with the source layer's block mask. The
newest visible group receives the upstream forced-selection score.
Invisible positions and masked groups receive negative infinity, and
the binding supports packed and padded mask rows. The gfx1151 source
compiled locally. The C17 contract passed sanitizer tests for partial
groups, mask stride, span aliasing and the model context boundary.
[Pinned DS4 candidate scoring and filtering](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_deepseek41_cuda.cuh#L454).

The index score producer covers a causal batch and the block-masked
single-token route. It preserves the AMD path's one wave per key,
32 query heads, 128 values per head, F32 arithmetic and reduction order.
The expanded FP4/E8M0 query and key arrays are accepted as F32 to retain
the original exponent range. The C17 binding passes tests for the
last visible key, mask bounds and masked batch rejection. The AMD
code compiled for gfx1151.
[Pinned DS4 index scores](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_deepseek41_cuda.cuh#L599).

The index selection stage combines block scoring, top-k and mask
publication on layer 20. Later indexed layers apply the block mask
before selecting the final compressed positions. The AMD sorter uses
the upstream 4,096-entry merge tree and the smaller direct bitonic tiles.
Equal scores prefer the lower position. Prefill writes the visible IDs
directly for rows with at most 512 keys and sorts the remaining rows.
Decode writes the score-ordered IDs. The mask path switches on when a
row sees more than 2,048 blocks. Plans and buffer spans are checked before
enqueue. Block and position sorts reuse caller-owned scratch in stream
order. The GPU source compiled for gfx1151. Host tests cover the two
thresholds, the 1M context boundary and compare planned merge output to
an independent full sort.
[Pinned DS4 top-k](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_indexer.cuh#L969).
[Pinned DS4 prefill index sequence](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4.c#L42972).

The mixed attention stage consumes the selected IDs and the last
128 raw vectors per token. It preserves the source ring, causal
compressed frontier, sink contribution and AMD F32 accumulation
orders for raw, contiguous and indexed attention. Indexed prefill sorts
the IDs by position and fills the unused short-row suffix without
reading it. The single-token decode path keeps score order. The model's
BF16 output boundary remains an explicit step in the device graph.
[Pinned DS4 attention](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_attention.cuh#L773).

The separate activation stage ports the original BF16, FP8 E8M0,
FP4 E8M0 and FP4 E4M3 rounding rules for F32-backed activations. The
strided RoPE stage supports both frequency tables, the inverse and
an optional BF16 round of the full input before rotation. Rotation
uses the pinned F32 phase and double trigonometric range reduction
through the 1M physical limit. These stages accept device spans and
a caller stream. Device compilation and host contracts passed. Original-weight
GPU parity, the upstream tuned WMMA attention route and runtime timing
remain open.
[Pinned DS4 activation rounding](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_deepseek41_cuda.cuh#L77).
[Pinned DS4 RoPE](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_deepseek41_cuda.cuh#L317).

The KV layer plan assigns each of the 40 layers its own 128-row raw
ring and allocates compressed KV and index caches by owner group
(2, 8, 14 and 20). A separate index source can refresh the selected IDs
while borrowing the same owner cache. The raw stage rotates and FP8-rounds
each new key. Prefill reads the old ring in chronological order, appends
the new keys in scratch and publishes the final ring after attention.
Decode publishes the new raw key directly.

The compressed publication stage accepts the original compressor projection
outputs. It keeps the ratio-two carry and writes nothing to the compressed
caches until a pair is available. The publication sequence applies RMS
normalization, the F16 index projection with F32 input, RoPE at the first
physical position of the compressed row, and the different FP4 rounding
rules for index and attention keys. Both cache arrays use the same committed
compressed frontier. HIP compilation and host checks cover the planned
ring copies, grouped ownership and publication offsets for split batches.
The model graph must supply the compressor projections and advance the
device/session frontier after completion.
[Pinned DS4 cache publication and staging](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4.c#L42868).

The index batch path runs RoPE, FP4/E8M0 query rounding, score calculation,
and selection on slices of at most 32 rows. It reuses score and sorting
scratch across slices and preserves the full batch's ID and mask strides.
Rows with all visible keys use the upstream direct ID path during
multi-token prefill. A one-token request keeps the score order even
when it comes through prefill.
[Pinned DS4 bounded index batch](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4.c#L42925).

The attention layer entry point takes projected inputs and runs the
query transform, raw and compressed publication, index refresh when
required, attention, inverse RoPE and raw ring retirement on one stream.
It binds shared buffers once at the layer boundary and checks all active
spans for overlap before enqueue. A CPU launch recorder checks order for
owner, index-source and borrowing layers and refusal on a failed
substage or cross-stage alias. The device code compiled for gfx1151.

The full-width attention entry point now binds the resident GGUF
tensors for input RMS, the Q8 query A/B and raw KV projections, F16
compression and index projections, and both Q8 output projections.
Query B accumulates in F32 and rounds to BF16 before RoPE in both
prefill and decode.
The first output projection keeps eight independent groups and rounds
each low-rank slice at the BF16 input boundary of the second projection.
The fixed Q8 geometry uses eight ordered partials per output, each
covering 16 Q8 blocks. PP2048 reuses each decoded weight for two tokens.
The shared HIP projection and RMS primitives also serve compressed
publication. The baseline retains F32 input reductions and the native
F16 or Q8_0 weight bytes. Tuned prefill variants and numeric GPU
qualification remain open. The bounded original 1017 header admitted
395 active attention tensors across all 40 layers. The host recorder
checked the projection order, optional layer roles and refusal before
enqueue. This entry point accepts the flat residual after hyper-connection
collapse.
[Pinned DS4 attention projections](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4.c#L42839).
[Pinned DS4 Q8 F32 projection](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_q8.cuh#L345).

The hyper-connection attention entry point takes the four-channel
residual and binds the F16 projection, F32 scales and F32 bias.
Collapse uses the previous sublayer's pre coefficients or the model's
initial coefficients. The new split uses the pinned 20 Sinkhorn
iterations and feeds expansion and the next sublayer. Expansion
rounds its output to BF16. A caller can use the same prepare and expand
stages for FFN with its own tensors and shared plus routed output.
Layer-zero Engram addition is supplied by the caller before attention.
The official header admitted 80 weight triples across attention and FFN.
Host tests cover the split, alias refusal and enqueue order. AMD Clang
compiled the stage and ordered singleton F16 projection for gfx1151.
GPU numeric comparison, the tuned batch projection, routed FFN and
session ownership remain open.
[Pinned DS4 AMD hyper-connections](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_hc.cuh#L6).
[Pinned DS4 attention graph](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4.c#L42706).

The text and visual MoE router use the bound F32 bias tensors from
the original GGUF. The front end applies weighted RMS with BF16 output,
projects to F32 logits and uses one wave per token for biased
top-six selection. The mix weights use unbiased square-root softplus
probabilities, the upstream denominator floor and its 1.5 scale.
Equal scores prefer the lower expert ID. A mixed batch can split into
contiguous rows sharing the same bias. The header test checked text
weights and the optional visual bias at all 40 layers. Local gfx1151
compilation emitted wave32 and zero private segment. The LIE projection
is the baseline route. Numeric GPU comparison and downstream expert
execution are pending.
[Pinned DS4 AMD selection](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_router.cuh#L1).

The streaming routed stage binds the core cache loan to the exact
IQ2_XXS gate/up and Q2_K down layout in the original 1017 file.
The caller uploads one checked pointer triple per route and keeps
both that table and the underlying loan live until device completion.
The HIP stage quantizes each normalized row to Q8_K, uses packed
signed integer dots for the paired IQ2_XXS projections, and applies
upper gate clipping, symmetric up clipping and the route weight before
down. The Q2_K kernel consumes the F32 middle. Its accumulator walks
the six router slots in order before the final wave reduction.
The real header passed the geometry for all 15,360 expert keys.
Host tests compare the Q2_K addressing and affine decode over
1,048,576 values to an independent scalar oracle.

| Streaming stage | Original weight bytes per token per layer | gfx1151 compile evidence |
|---|---:|---|
| Q8_K input quantization | 0 | wave32, 1,280 B LDS |
| IQ2_XXS gate/up for six experts | 36,495,360 | wave32, packed dot4 |
| Q2_K down for six experts | 23,224,320 | wave32, F32 activation input |

The byte totals are encoded operand demand from the header. Device
traffic, prefill reuse and stage timings are unmeasured. The baseline
uses the upstream compact streaming dispatch structure. Execution
through the model session still needs the host route/loan lifecycle
and the original-weight GPU baseline.
[Pinned DS4 pointer-table gate/up and Q2 down launch](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_moe_launch.cuh#L899).
[Pinned DS4 F32 down accumulation](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_moe.cuh#L4382).

The FFN composition consumes the attention residual and its split.
It produces the new split, normalizes the collapsed input and queues
routing. The shared Q8_0 expert uses the normalized input and can
execute independently of the routed expert loan. Dense projections
round gate and up to BF16, the pointwise stage applies clipped
SwiGLU and rounds the middle, and down projection rounds its output.
Expansion adds the shared and routed branches, rounds their sum,
and updates the four residual channels. Both phases use this BF16
sum boundary in the ROCm fallback. The 1017 header admitted
all 120 shared Q8_0 tensors. The host recorder checks one and seven
rows, early failure and cross-stage alias rejection. The HIP pointwise
stage compiled for gfx1151 in wave32 with zero private segment.
An FFN can submit the complete table or a sequence of compact cache
windows. Each window only borrows the routes it uses. Gate/up uses
compact activation scratch and derives the logical token and weight
offset from the window start. Q2_K down resumes the partially
completed token from a single row of 32 F32 lane sums per hidden
dimension. The wave reduction occurs once when a token completes.
If a window consumes carry for one token and saves it for another,
the tail executes after the first down launch on the same stream.
The host tests cover all contiguous windows and arena capacities for
seven rows and compare cancellation-sensitive lane sums to the unsplit
order. The device compile emits separate complete and window variants
in wave32 with zero private segment. The model operation must own the
ordered uploads and retire each loan before the next window.
[Pinned DS4 shared expert and batch path](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4.c#L43201).
[Pinned DS4 BF16 expansion fallback](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_deepseek41_cuda.cuh#L981).

The input stage gathers the original F16 embedding for a physical
token ID, widens to F32 and repeats it in all four channel-major
residual planes. The HIP gather preserves the AMD batch fallback
to token zero for an invalid ID. CPU session input must still validate
token IDs before dispatch. Preprojected visual spans can repeat their
F32 vectors through the same output layout. The provider and visual
encoder own the image schedule and projections.

Readout consumes the final FFN residual and its first four split
coefficients, either packed or at stride 24. It reuses the HC
collapse, then applies weighted RMS and the vocabulary head. The
collapse and RMS retain BF16 boundaries and the head leaves logits in
F32. The header check confirmed F16 embeddings (1,323,827,200 bytes),
F32 RMS weights (20,480 bytes) and the Q8_0 vocabulary matrix
(703,283,200 bytes). The recorder checks both readout strides and
early refusal. Both embedding variants and collapse compiled in wave32.
Original-weight execution, device numeric comparison and session
integration remain open.
[Pinned DS4 AMD token embedding](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_common.cuh#L84).
[Pinned DS4 final readout](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4.c#L42494).

The language model's startup loader packs the typed fixed weights
into one device arena with 256-byte boundaries. It binds by index
in the original GGUF directory. The plan excludes the three routed
expert tensors per layer, the two disk-backed Engram tables and
separately loaded vision encoder weights. The original 1017 directory
reports 924 fixed tensors. They occupy 10,060,841,408 encoded bytes
and require a 10,060,873,728-byte device arena. The startup path
reads from the pinned inode through a caller-owned staging buffer
of at most 16 MiB. Representation stays unchanged. HIP uses
synchronous upload so the same staging buffer can be reused. The
result is published after all transfers and a final inode check.
The provider combines these weights with the session layout and
the independently priced routed cache.
[AMD HIP transfer semantics](https://rocm.docs.amd.com/projects/HIP/en/docs-10.1.0/how-to/hip_runtime_api/asynchronous.html#synchronous-calls).

The session layout allocates one raw ring per layer and one compressed
latent/index pair per owner group. Ratio-two carry belongs to its
owner. A single operation arena retains two residual blocks, the
attention and FFN splits, and the selected IDs and block mask that
survive across layers. Its tail is reused by Engram, attention, routed
and shared FFN, and final readout. The layer binder resolves each
weight against the fixed device arena by GGUF index and validates
actual live views. Readout can bind only the final row for prefill.
The 1017 header dry run checked all 40 layers at the beginning and
end of prefill and at single-token decode across six context
configurations. The 1M/chunk2048/96-route plan uses 6,721,384,448 bytes
of KV per sequence and 2,552,567,808 bytes of scratch per operation.
These are layout extents. The host check allocated no device memory.

The C17 chunk driver now binds the layout for one text sequence. It
starts both asynchronous Engram tickets with the embedding submission,
then advances through attention and FFN preparation, ordered routed
windows and FFN expansion for all 40 layers. The two Engram tensors
are projected only at their designated layers. The HIP transport uses
one caller-owned stream, reads back the routed IDs and sends a wake
after recording each completion event. After the final row's logits
return, finish commits the physical KV position and Engram history
together. On partial failure the owner explicitly drains before
releasing live spans. A discarded chunk that may have written KV
invalidates the sequence. Host tests exercise every stage and split
window with a transport recorder and actual sparse-fixture Engram
readers.

The shared core owns metadata-only admission, cache sizing, ordered
windows and retirement for bench and server. It copies the declared
keys, bounds each window by cache capacity and provider scratch, and
holds the loan through the device's final consumer event. Tests use a
host transport with actual private file reads to exercise the contract.

The HIP device owner provides the core's allocation, encoded-copy and
consumer-event operations. Capacity uses the observed gfx1151 device
and host memory with the common host reserve. The plan includes a
single sequence, a route window of up to 96 entries, fixed weights,
scratch, pinned transfer buffers, the rocBLAS workspace and Engram
reader budgets. At 1M/chunk2048 the original header plans
19,932,542,464 bytes before core reservations and the expert cache,
including 101,682,432 bytes of pinned transfer storage. After the core
allocates the expert cache, admission
creates an upload stream and a compute stream, opens both readers
and loads the resident arena. An epoll descriptor combines GPU
notifications and the two row-reader descriptors. The actual core
cache allocations determine the expert plane extents passed to each
forward operation. Checked close retains a resource when its fence
or release fails. ASan, UBSan and LeakSanitizer exercised this host
lifecycle with simulated HIP and rocBLAS calls and private sparse
Engram fixture files. The host object also compiled against ROCm.

The public provider is selected with `LIE_DEEPSEEK41_RUNTIME=ON` in a
gfx1151 ROCm build. Both `synapse-lie-server` and `synapse-lie-bench`
link the same C17 model and sequence implementation. Use
`--ssd-streaming`, native RoPE and one active sequence with the
original Flash-1017 GGUF. The benchmark entry points use `--suite core`
or `--suite corpus-walk-core`. Provider build-info reports the
official Antirez pin and native HIP ownership.

The first original-weight check uses a text GGUF on the GPU host and a
single request through the core. With an admitted device, the following
commands show the two product entry points.

```sh
synapse-lie-bench --suite core --ssd-streaming --model "$model" \
  --tokens-file "$ids" --context 4096 --prefill-chunk 2048 --users 1 \
  --tg 128 --repetitions 1 --kv-cache-ram-mb 0 --output "$report"
synapse-lie-server --ssd-streaming --model "$model" --context 4096 \
  --prefill-chunk 2048 --max-active 1 --host 127.0.0.1
```

The JSON file passed to `--tokens-file` contains physical JoyAI token
IDs for this model. The server advertises the model as
`deepseek-v4.1-flash` by default.

The provider participates in the shared live session cache. A completed,
idle sequence can serve a request that extends its exact physical token
history in the same cache scope. The core keeps the KV ring, compressed
KV, Engram history and last logits on the device owner. Reattachment
resets request-local sampling, penalties, token bias and EOS state.
The host fixture verifies a one-token append, an exact hit with zero
prefill, and a different prompt that starts a fresh sequence.

Plain Chat and Responses requests use JoyAI BPE and the pinned DS4
server's system, grouped user, assistant, EOS and thinking frames.
Literal message text stays separate from vocabulary control sequences.
The sequence binds LIE's dense sampler and tracks committed history,
EOS, forced tokens and the RNG. Prefill or one accepted decode token
commits its sequence after numerical work and all weight loans retire.
The host fixture drove the public core with actual private sparse-file
I/O and the production HIP launch wrappers, substituting HIP and
rocBLAS device calls and supplying synthetic expert IDs and logits.
It reached all 40 layers on each prefill chunk and decode call and
crossed the raw KV ring on the second chunk. A separate check
verified the tokenizer and thinking prompt on only the original header.
Both Release executables now link against ROCm with embedded gfx1151
code. Their GPU-masked build-info reports the same provider and pin.
The real HIP build also runs the simulated owner fixture through CTest.
The November 25 .157 smoke used the original Flash-1017 text GGUF
directly from USB4. The shared core ran one four-ID prefill and two
AR decode calls with the 24-expert core cache. Both output IDs and the
completed expert reads were recorded. A separate original-model server
run passed loopback readiness, Chat Completions, Responses and graceful
shutdown. Both routes consumed seven prompt tokens and generated two.
Model metadata and mount identity matched after each release. The
November 26 PP2048/TG128 benchmark used this model on the same USB4
mount and matched the pinned DS4 ROCm build on all 2,048 physical prompt
IDs. LIE measured 8.83 tok/s prefill and 4.99 tok/s decode. DS4 measured
27.98 and 6.18 tok/s. Both selected first token 16 and the generated
text diverged at byte offset 21. A subsequent 256-token comparison
against DS4 `--quality` found the first difference at the sampled
layer-zero attention residual, after bit-identical embedding and
attention normalization. The stage comparison tracks the remaining
numerical differences after restoring the query B rounding boundary.
[Stage comparison](../PROGRESS.md#november-26--deepseek-v41-query-b-bf16-before-rope).
The follow-up captures show matching query B, raw KV and inverse RoPE
for the first sampled row of layer zero. The grouped attention output
A projection introduces a difference on that identical input.
The ordered-partial projection makes both Q8 outputs exact on that
row. The original-tensor qualifier verifies its single and paired
routes against the saved DS4 outputs.
[Ordered Q8 qualification](../PROGRESS.md#november-26--deepseek-v41-ordered-grouped-q8-projection).
[Attention boundary comparison](../PROGRESS.md#november-26--deepseek-v41-layer-zero-attention-projections).
[Smoke evidence and closure](../PROGRESS.md#november-25--deepseek-v41-original-http-and-qwen-q4-model-comparison).
[PP2048/TG128 comparison](../PROGRESS.md#november-26--deepseek-v41-original-pp2048tg128-on-usb4).
The standard DS4 ROCm trace uses tiled WMMA for five Q8 projections per
layer and a hotlist for routed experts. The LIE diagnostic pair ports
the Q8 WMMA tile math for those projections and measures 10.632 to
13.418 tok/s at PP2048. Both arms produce the same eight greedy IDs and
different logits. Follow-up work covers the routed expert schedule and
the prequantized Q8 paths for attention output A and B.
[Stage costs and diagnostic evidence](../PROGRESS.md#november-26--deepseek-v41-ds4-rocm-prefill-attribution).
The first provider supports one text sequence. Speculative generation,
vision, DSML tools, DRY and serialized KV reuse are outside this path.
[Pinned DS4 server renderer](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_server.c#L3384).

| Official 1017 Q2 descriptor | Value |
|---|---:|
| File size declared by the distribution | 365,713,686,528 bytes |
| GGUF header and directory | 5,832,704 bytes |
| Tensor descriptors | 1,046 |
| Experts per layer / per token | 384 / 6 |
| Layers | 40 |
| JoyAI vocabulary | 129,280 |
| Start of disk-only Engram region | 162,955,640,832 bytes |
| Encoded bytes in the two Engram tables | 202,758,032,400 bytes |

The inspector ran against a sparse test file containing a 12 MiB range
from the official distribution, with the full logical extent. The prefix
SHA256 was `1a1c5d88c3999db3ab3ddcb2dc6790e05036c0e231b4f933624866e09117bcaa`.
Nine DeepSeek and two shared expert cache tests passed with ASan, UBSan
and LeakSanitizer. The tests use sparse synthetic receipts, CPU arithmetic
oracles and a CPU cache transport. A later host comparison against
`ds4_engram.c` used the official header to verify 48,768 row indices.
An exhaustive codec comparison verified 64,210 valid code/scale pairs and
1,326 refusals. The original model payload was not used by these checks.

## Source references

On 2026-11-24, the official `antirez/ds4` repository advertised
`refs/heads/main` as its default branch and both `HEAD` and
`refs/heads/main` resolved to `b3f50180ec2c7324892be1f50bc83555ccb8d5e7`,
the same revision used for this intake.
[Official DS4 source at b3f50180](https://github.com/antirez/ds4/tree/b3f50180ec2c7324892be1f50bc83555ccb8d5e7).
Its `ds4.c` describes the Flash configuration and disk-only Engram
layout. The ROCm implementation includes the shared V4.1 device definitions
from `ds4_deepseek41_cuda.cuh`. Engram hashing and row expansion follow the
[official Engram implementation](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_engram.c)
under its [MIT license](../../third_party/ds4-spark-top5/LICENSE).
The GPU stage follows the
[`dsv41_engram_kernel`](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/ds4_deepseek41_cuda.cuh#L375)
and the `matmul_f16_f32_sharedx_warp_rows_w32_kernel` path in
[`rocm/ds4_rocm_common.cuh`](https://github.com/antirez/ds4/blob/b3f50180ec2c7324892be1f50bc83555ccb8d5e7/rocm/ds4_rocm_common.cuh#L166).
The IQ2 reference grid and earlier numerical oracles retain their original attribution to the local
[MIT reference snapshot](../../third_party/ds4-spark-top5/reference/SOURCES.json).
The [official Flash-1017 distribution](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/tree/9dcee51692e6540f697141fc98b097e3c96492a3)
pins the tested GGUF layout.
