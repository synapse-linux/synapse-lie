<!-- SPDX-License-Identifier: MIT -->
# Original NVIDIA top-k in an independent C17 numerical component

The current source also admits whole main cohorts/F64 values and original
nucleus1024 inplace medium result sort. The generator now retains35 original
definitions. Debug11/sanitizer11,2088 typed layouts and208 original sort plans
pass, with CUDA/vendor/math still open. [Current boundary](CUDA-TOPK-F64.md).
The following record is for the retained F32-only checkpoint327e5171 and its
original seven-suite/1088-case qualification, not a requalification of it.

`cuda_topk.h` ABI1 plans and submits original contiguous-F32 `sorted=false`
selection. The C17 core owns geometry, scratch budgets, stream/loan validation,
operation ordering and failure stopping. Selected CUDA source retains original
PyTorch numerical definitions; no Tensor/Torch runtime is linked or delegated.
This component has no HTTP, Qwen weight, scheduler-client or accepted State
dependency. The [prepared collective packet producer](CUDA-DRAFT-PACKET.md)
now selects it in C17 source, with HOST wiring qualification. Actual CUDA math
remains open; standalone evidence below retains its original source identity.

## Original branches and numerical source

The exact source base is `pytorch/pytorch` at
`9186a08b2c12b534aa935ca92e3f94834939c06a`. Untouched source bytes, BSD3 notice
and raw URL/size/SHA inventory remain in `third_party/pytorch-9186a08b2c-candidates/`.
`extract-pytorch-topk.py --check` regenerates the private numerical header and
27 recorded definitions byte for byte. Numerical method bodies are unchanged;
seven CUDA declarations gain an immutable U32 guard and uniform early return.
Typed tensor-layout facades and enclosing namespaces remain private. Original
important device assertions stay enabled under `NDEBUG`.

For supported cohorts of 1..16 rows, NVIDIA selects multiblock at 20,000 columns
and above. Both 79,591 reduced-head and 248,320 full-head widths select it.
Smaller widths retain original single-block radix selection, unique-pattern
early termination and binary-prefix scans. The original float-bit conversion
distinguishes signed zeros and groups NaNs; output is unsorted. No physical-ID
tie sort or alternate top-k implementation replaces those choices. Both
largest and smallest selection are supported, while `_picks` uses largest.

The multiblock C17 owner preserves fill, the two original asynchronous scratch
clears, four radix passes at bits 24/16/8/0, per-pass histogram/cumsum/within-k,
ping-pong desired/rank state, kth counts, two CUB inclusive sums by row key and
final gather. There are 17 numerical submissions, including two CUB operations
whose internal kernel count belongs to the SDK. Original register-based
items-per-thread selection remains 4..64, with 256 threads per block; the unused
rank pointer kernel argument is deliberately retained. Single-block thread
rounding and original grid splitting/collapsed TensorInfo dimensions remain.

## Admission and ownership

Rows, vocabulary, positive k, direction and explicit actual SM/register/block
attributes determine the HOST-only shape plan. The component supports original
32-bit contiguous-F32 byte indexing and refuses larger shapes explicitly.
Plans account for kth values, both rank and desired arrays, I16 digit counts,
U32 cumsum/within/kth arrays and aligned offsets. No device attributes are
implicitly assumed from a particular DGX machine.

The two CUB scans use original SDK-version iterator choices, I64 item-count
type, unsigned inclusive sum and `cuda::std::equal_to`. Their temporary-size
query occurs **at admission**, before inference. An immutable prepared plan binds
block count, blocks per row, temporary bytes and compiled CUB version. Version
refusal precedes submission. The caller must retain query/execution's same CUDA
device and SDK. A zero-byte SDK requirement retains a nonnull one-byte loan,
because CUB uses a null pointer to request a query. Single-block execution needs
no CUB query or scratch.

Used input, output values/I64 indices, scratch, CUB temporary and guard ranges
are checked for alignment, size, pointer extent and pairwise overlap before
submission. Guard prevents logits/result access; CUB can still operate on
private scratch. No allocation, readback, completion object, thread, RNG,
explicit synchronization or accepted State publication is added. Success is
enqueued, with caller-owned loans held through event/drain retirement even
after a partial failure.

## Qualification and remaining work

Seven focused Debug and ASan/UBSan/LeakSanitizer suites pass: top-k, row
reductions, generic draft policy and collective AR/MTP forward/absorb/draft.
The actual C17 top-k owner exercises single and multi paths, bit/mask/ping
progression, two scratch resets, all 17 multiblock numerical failure boundaries,
reset failures and SDK-plan refusal over inert endpoints. It executes no
numerical selection or neural CPU arithmetic.

All 1,088 geometries/layouts match unchanged original multiblock selector,
items-per-thread function, grid helper and protected-dimension collapse over
declared HOST device fixtures. The single-block block-dimension expression is
extracted literally from the original launch. Fixture attribute pairs are not
fresh hardware measurements. Numerical-definition regeneration matches all 27
source bodies. [Source, artifacts, actual exits and scope](benchmarks/2026-10-06/topk/verification.json).

No CUDA SDK compilation, actual CUB storage query, GPU top-k arithmetic/tie
comparison, installed NVIDIA-vendor equivalence or performance run is qualified.
The complete original candidate producer still needs BF16 row selection/F32
conversion, these top-k and max/logsumexp components, original packet packing,
one D2H frontier and collective draft selection. Speculative acceptance,
copy-index/single-engine branches, warm/cut/prefix/pressure and integrated
State/logit/sampling/performance acceptance remain required.
