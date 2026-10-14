# C17 Safetensors and affine4 staging

The [linear-layer loading path](CUDA-LINEAR-LAYER.md#weight-loading) now adds
metadata-only MoE binding for all routed/shared planes and router rows. The C
API reads one raw matrix at a time; packing preserves quantized expert bits.
Only the small shared gate is expanded by the separate CUDA affine4 loading
operator. Existing HC/GDN loaders supply the other layer-zero weights.

`lie_weights` is a shared, protocol-independent C17 library. It builds in the
headless core composition and has no JSON, Python, PyTorch, CUDA or HIP runtime
dependency. It is the first weight-input component for the Spark port, not a
model executor. The serving provider remains unchanged. The companion
`lie_qwen_mlx_config` library reads typed model facts in C17 using a private,
bounded configuration parser; it also has no protocol or GPU dependency.

## Whole-checkpoint index and model metadata

`lie_weight_index_open` pins the model directory and `model.safetensors.index.json`,
then opens every referenced shard with `openat`. It validates the complete
bidirectional tensor-to-shard mapping, duplicate decoded names, payload totals
when declared, and unchanged source identities before publishing the handle.
Unlisted/absent tensors, wrong shard assignment and physical file aliases are
refused. The index grammar accepts `weight_map` plus optional `metadata` with
an optional integer `total_size`; other index fields are not silently ignored.
Shard names are bounded ASCII basenames ending in `.safetensors`, with no
leading dot or path separator. Hugging Face shard symlinks remain supported.

Limits are 4 MiB index input, 256 shards, 65536 indexed tensors, and **16 MiB
aggregate shard headers including their eight-byte length prefixes**. The budget
is checked before each header read/allocation. The index owns all shard FDs,
names and metadata. Sorted name lookup and explicit range reads never re-open a
path. `lie_weight_index_affine4` resolves a matrix's weight/scale/bias triplet
across shards; the binding borrows the index and must retire before its close.
Directory rename and shard symlink replacement after open do not redirect reads.
Ordinary source mutation is checked through the retained shard FD on payload I/O.

`lie_weight_index_metadata` reads a regular JSON sidecar relative to the same
pinned directory, up to 1 MiB and the caller's buffer capacity. Missing files and
short/changed reads are errors. The companion
[Qwen MLX configuration reader](QWEN-MLX-CONFIG.md) consumes `config.json` and
`generation_config.json` without tensor payloads or runtime provider activation.

On `.158`, the native C reader (with ASan/UBSan and leak detection) accepts the
existing checkpoint's **22 shards / 3747 tensors / 113209155128 declared payload
bytes**. It reads 420813 index bytes and 527607 shard-header bytes (527431 JSON
bytes plus 176 length-prefix bytes), then 5361 config and 202 generation bytes.
The total is **953983 metadata bytes**, not 113 GB of weight reads. This establishes
bounded structural access to the actual checkpoint; it does not hash or validate
every weight value, establish numerical parity, or execute the model.

## Shard ownership and reads

`include/lie/weights.h` exposes opaque read-only shard handles. Opening a shard
reads its eight-byte length and bounded JSON header only. Tensor payload is
accessed explicitly through `lie_weight_read`; there is no whole-file mapping,
prefault, payload hash or automatic preload. Hugging Face cache symlinks work:
open pins an owned FD and subsequent reads never re-resolve that path.

The restricted parser accepts the fixed Safetensors tensor/metadata grammar,
validates UTF-8/Unicode escapes before duplicate-key checks, rejects duplicate
fields and tensor names, and checks dtype, rank, shape multiplication, offsets
and complete contiguous payload coverage. Current limits are 4 MiB per header,
16384 tensors per shard, rank 8 and 511 bytes per decoded name/metadata key.
Metadata values are validated and discarded within the header bound. Embedded
NUL, unsupported dtypes, extra tensor fields, non-integer dimensions, holes,
overlaps and unindexed trailing payload are refused. Empty tensors and scalars
are supported. Supported dtypes are the 13 byte-addressable types in the header;
this is not a claim to cover every Safetensors dtype/version. The implemented
format facts follow the [official specification](https://github.com/safetensors/safetensors#format);
the header must begin with `{` and the payload remains row-major little-endian.

All tensor extents are bounded by the opened regular file. Reads retry EINTR
and short reads and check device/inode/size/mtime/ctime before and after I/O.
These checks detect ordinary mutation, not hostile same-stat writes, provenance
or whole-checkpoint integrity. No valid buffer is published after a failed read;
the caller must discard the destination, which may have been partly written.
Invalid range/capacity is rejected before writing. Names/metadata remain valid
until close; calls using a handle must finish before exclusive close. Independent
`pread` calls on a live handle can run concurrently without shared seek state.

## Affine4/group32 and device input layout

An opaque affine binding validates three tensors, including when they reside
in different shards: `U32[N,K/8]` packed words and `BF16[N,K/32]` scales/biases.
It borrows the shard handles and reads no payload at bind. A row-range read
copies exactly the requested rows of all three tensors into caller-owned
contiguous staging. It checks all three source identities again at completion.
The loader preserves every quantized nibble and BF16 bit; no new quantization,
floating-point conversion or CPU model forward is performed.

The additive `lie_affine4_bind_plane`/`lie_weight_index_affine4_plane` APIs
select one rank-three expert matrix explicitly. They also accept rank-two
plane zero; ordinary rank-two bindings still reject rank-three input.
`lie_expert4_pack` provides the distinct interleaved group32 layout used by
[grouped MoE CUDA operators](CUDA-EXPERTS.md), without dense-fragment padding.
These operators now have selected original-weight GPU coverage; nine matrices
from layer-zero experts 0/511/shared require 9216000 raw payload bytes per arm.

`lie_affine4_plan` gives explicit capacities/offsets before allocation. Packed
fragment output matches TensorFold's group32 `qmm.py` layout:

- Words: `[ceil(N/128)*2][K/32][8][32]` little-endian U32.
- Scales and biases: `[K/32][ceil(N/128)*128]` little-endian BF16 bits.
- N is padded to 128; all padded words/scales/biases are zero.
- Nibble slot order within a lane is `0,8,16,24,1,9,17,25`, plus twice its
  four-lane subgroup index. Input and output may be unaligned but must not overlap.

This concrete byte layout is the input contract for the
[qualified raw-pointer CUDA qmm port](CUDA-QMM.md). Its caller owns device
allocation, upload stream and completion lifetime; the model-level owner is
still pending. No unused device vtable or provider capability is advertised. The selected
host packing algorithm is linear preprocessing, not a throughput measurement.
It retains TensorFold's MIT notice in `third_party/TensorFold-LICENSE`.

## Reactive integration and remaining work

The library performs **blocking bounded reads** and creates no threads. The
shared C17 I/O owner now invokes `lie_affine4_gather_with_io` through an optional
`lie_io_batch` dispatcher. Up to 64 disjoint read/scatter items share the existing
1 MiB scratch window. Each group drains before scratch reuse; all file identity
checks and failure invalidation remain in place. The serial API delegates with
NULL dispatch and retains the same output bytes, coalescing and statistics.

The shared CUDA session submits sparse reads before GPU stages and retains
files, staging and result loans through device consumption. This belongs in the
engine core, outside HTTP. The weight library must not execute blocking reads
on an inference/device owner during overlapped work. See the [I/O contract](IO.md)
for cancellation, fixed worker bounds and shutdown. Next-chunk read-ahead and
measured whole-model performance remain separate gates.

Gufo on Strix Halo already reads PLE rows on demand and overlaps the current
chunk's reads with GPU work before the PLE layer. TensorFold's recipe adds
next-chunk read-ahead. The [source comparison](TENSORFOLD-EXTRACTION.md#ple-io-overlap-the-first-prefill-target)
records that distinction; neither behavior is KV-cache persistence.

The host catalogue now binds the complete configured one-layer MLX affine4
MTP module by default, with metadata-only geometry checks and bounded FC/norm
readers. The CUDA loading owner composes the existing packers and final MTP
group; main group IDs/plans stay unchanged. HOST byte/lifetime/sanitizer controls
and client compilation pass. The original default reduced draft-head selection
and I64 mapping now have their own [HOST-qualified loading contract](CUDA-DRAFT-HEAD.md).
Numerical MTP remains open. [Earlier MTPW loading scope](benchmarks/2026-10-06/mtp-weights/verification.json).

Index/config parsing and aggregate metadata/file bounds are now implemented.
Pending: tokenizer and complete dense/expert graph mapping, broader original-weight
operator parity, async PLE row gathering/dedup/coalescing, the remaining model
graph and MTP/vision execution. Metadata checks do not establish complete
weight-content identity.
The new library has no effect on executor ABI 2, state ABI 1, RAM-cache defaults,
HTTP metrics or existing HIP behavior. The concurrent main-thread SSD increment
is not rewritten or imported into this isolated fork.

## Validation scope

`weights-synthetic` uses private temporary files in its build working directory,
synthetic payloads and a `pread` fault wrapper. It covers malformed metadata,
duplicate decoded keys, UTF-8, extent/overflow checks, metadata-only open, pinned
symlinks, exact row access across three shards, short reads/EINTR/EOF, mutation
during reads (including an earlier shard changed during the final shard read),
buffer capacities/overlap, a literal fragment golden vector and 24 ragged/aligned
shape permutations with independent inverse nibble/BF16-bit checks.

`weight-index-synthetic` adds cross-shard binding, complete membership, duplicate
decoded keys, path rejection, alias rejection, pinned directory/symlinks, index
and earlier-shard mutation, sidecar reads, aggregate header-budget refusal before
oversized I/O, and FD cleanup across failures. `qwen-mlx-config-cpu` checks typed
geometry and strict/duplicate JSON behavior with unchanged output on failure.

The latest Debug and ASan/UBSan CTest pass **8/8 on x86 and ARM64**, with leak
detection. The new expert fixture covers 30 packing geometries and scalar CUDA
contract checks; explicit plane reads also extend `weights-synthetic`.
The [MoE receipt](benchmarks/2026-10-02/dgx-experts/verification.json) separates
those CPU fixtures from GPU comparisons. The earlier
[tracked index/config receipt](benchmarks/2026-10-02/dgx-index/verification.json)
records both fixtures and the separate native metadata-only checkpoint probe.
Earlier Debug and ASan/UBSan checks were local CPU fixtures under the fork's explicit
exception and thermal guard, with at most two build jobs. Actual command exits
and telemetry remain in `evidence/dgx-weights-*`; the tracked verification
receipt is linked from `PROGRESS.md`. These are not ARM execution, numerical
inference, CUDA performance or original-checkpoint tensor-payload evidence.

## Stacked projections and Qwen DeltaNet binding

`lie_affine4_stack_plan/read` stages up to 64 same-width matrix views in supplied
row order into one raw words/scales/biases layout. It allocates no read-time
storage, performs no floating-point conversion and rechecks every contributing
shard after all reads. Failure invalidates the entire destination. The views and
their index/shards remain borrowed through completion of blocking reads.

`lie_qwen_gdn_weights` owns five validated matrix views for a selected linear
layer, stacks QKV/Z/b/a, and returns input/output fragment geometry and aligned
parameter offsets. BF16 A_log/dt_bias expand exactly to F32; convolution and norm
remain BF16. This loading component has no CUDA/HTTP dependency and is not a
model executor. [The original-weight DeltaNet branch](CUDA-GDN-BLOCK.md) records
native use of these APIs and precise payload versus staging sizes.

## Qwen HC binding and normalization convention

`lie_qwen_hc_weights` binds an explicit HC stem against typed hidden/stream/low
geometry, owns down/injection/up views and borrows the index. It uses the same
byte-preserving stack/fragment staging; final mixers omit injection. Finite BF16
normalization weights expand to little-endian F32, with an explicit scale/delta
convention. Invalid capacity is refused before reads, and any failed read
invalidates the entire output. No CUDA or HTTP dependency is introduced.

`lie_qwen_norm_detect` scans all configured attention HC normalization vectors,
up to 16 MiB of read-only payload, with bounded stack storage. Its conservative
F32-reduction intervals must unambiguously satisfy the pinned scale/delta
thresholds; missing/nonfinite/uncertain inputs fail without changing the output.
Calibration and scale conversion belong to loading, not model forward. See
[the precise contract and original-weight result](CUDA-HC.md#original-weight-binding-and-native-result--2026-10-02).
