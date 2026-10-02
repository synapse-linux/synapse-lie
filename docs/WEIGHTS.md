# C17 Safetensors and affine4 staging

`lie_weights` is a shared, protocol-independent C17 library. It builds in the
headless core composition and has no JSON, Python, PyTorch, CUDA or HIP runtime
dependency. It is the first weight-input component for the Spark port, not a
model executor. The serving provider remains unchanged.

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

`lie_affine4_plan` gives explicit capacities/offsets before allocation. Packed
fragment output matches TensorFold's group32 `qmm.py` layout:

- Words: `[ceil(N/128)*2][K/32][8][32]` little-endian U32.
- Scales and biases: `[K/32][ceil(N/128)*128]` little-endian BF16 bits.
- N is padded to 128; all padded words/scales/biases are zero.
- Nibble slot order within a lane is `0,8,16,24,1,9,17,25`, plus twice its
  four-lane subgroup index. Input and output may be unaligned but must not overlap.

This concrete byte layout is the input contract for the future raw-pointer CUDA
qmm port. Device allocation, upload stream, event/lifetime completion and the
numerical launch boundary remain to be implemented and GPU-qualified. No unused
device vtable or provider capability is advertised by this slice. The selected
host packing algorithm is linear preprocessing, not a throughput measurement.
It retains TensorFold's MIT notice in `third_party/TensorFold-LICENSE`.

## Reactive integration and remaining work

The library performs **blocking bounded reads**; it creates no threads and adds
no scheduler. Future PLE I/O workers will call it under the shared core's bounded
admission, retain files and staging through completion, and return completions
to the device owner. It must not be called from the HTTP loop or inserted as
blocking I/O on the inference owner during overlapped work. Cancellation must
retire in-flight reads before freeing their buffers. This slice does not claim
that overlap, cancellation or a GPU path is implemented.

Gufo on Strix Halo already reads PLE rows on demand and overlaps the current
chunk's reads with GPU work before the PLE layer. TensorFold's recipe adds
next-chunk read-ahead. The [source comparison](TENSORFOLD-EXTRACTION.md#ple-io-overlap-the-first-prefill-target)
records that distinction; neither behavior is KV-cache persistence.

Pending: checkpoint index/config/tokenizer binding and aggregate metadata/file
budgets, dense/expert model mapping, async PLE row gathering/dedup/coalescing,
CUDA qmm and its PP/TG arithmetic checks, remaining model graph and MTP/vision.
Reading one validated shard does not establish complete-checkpoint identity.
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

Debug and ASan/UBSan checks are local CPU fixtures under the fork's explicit
exception and thermal guard, with at most two build jobs. Actual command exits
and telemetry remain in `evidence/dgx-weights-*`; the tracked verification
receipt is linked from `PROGRESS.md`. These are not ARM execution, numerical
inference, CUDA performance or original-checkpoint tensor-payload evidence.
