<!-- SPDX-License-Identifier: MIT -->
# Original raw-logprob numerical path — unqualified source

This block follows87aacbe8 on feature/dgx-spark. It adds the concrete numerical
operations needed by original TensorFold17c73e18 cuda/logprobs.py: raw FP32 LSE
artifact admission/launch, BF16 gathers, selected source rows and the complete
integer-key expression. The9de49759 checkpoint did **not connect a complete
capture owner to
inference**, nor implement its three completed HOST frontiers before commit.
No compilation, test, sanitizer, installed SDK build, GPU/model or performance
run occurs. Functional source precedes the owner's grouped verification pass.

First-party contracts/ownership/dispatch are C17/MIT. Selected unchanged CUDA
numerical methods retain PyTorch9186a08b2c provenance and BSD3 notices. A new
independently fetched official source capsule preserves ten exact upstream
files, URLs, lengths, SHA256 and LICENSE. Existing frozen vendor files remain
unchanged. No project source comes from DS4, CachyOS or another worktree.

## Raw LSE without a guessed reduction

Original _parts/_finish use FP32,1024-column parts, four warps and the original
next-power-of-two finish tree. Main-sampler PyTorch LSE is not this algorithm.
The build-only build-original-logprob-lse.py imports the unchanged frozen
logprobs.py and compiles those exact functions through the installed reference
Triton warmup. It retains TTIR/TTGIR/LLVM/PTX/cubin when exposed, metadata,
compiler-source identities and a generated immutable C descriptor. It launches
no kernel/model, performs no dependency installation/download/hash/conversion
and refuses overwriting artifacts. It has **not been executed** in this block.

The build requires the recorded Torch source pin, an explicitly supplied
reference Triton version, NVIDIA32-thread warps, four warps/one CTA, and zero
additional scratch/cooperative/PDL requirements. Pointer-only PTX signatures
are inspected; unqualified signatures/options refuse. Artifacts remain in a
persistent source-worktree directory. No compiled bundle/fallback is supplied
by default. LIE_CUDA_LOGPROB_LSE_BUNDLE_C selects an admitted generated C file.

The C17 lie_cuda_logprob_lse owner pins the EXISTING allocator queue and loads
the two original CUDA modules during admission. Enqueue launches parts THEN
finish separately, with original grids and128 threads, exact artifact dynamic
shared bytes and zero scratch pointers. No Python/Triton/ATen runtime enters
inference. No hot allocation/JIT/query, completion/event/worker or HOST wait is
added. Input/temporary/output loans are private,16-byte aligned and bounded by
the built32-bit pointer-range specialization. Rows retain the original
max(1,128MiB//(48*vocab)) limit. Source must already pass producer validation.

Close drains only its borrowed queue before unload/unpin and retains resources
on failure. Descriptor identity is an admission contract, not proof of binary
or numerical equality. Installed compiler/lowering, actual reference-pointer
specialization, module loading/attributes and original-vs-C launches still
require SDK/device qualification. The official Triton
[warmup implementation](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/jit.py)
and [NVIDIA launcher](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py)
were consulted for build/API design; those main-branch reads do not qualify the
installed .158 stack. The installed Triton version remains to be recorded.

## Original PyTorch operations and evaluation order

BF16 last-dimension gather instantiates the existing unchanged opaque
scatter/gather numerical body at2 bytes; I64 indices and original128x8 launch
remain. Gather happens BEFORE its separate BF16-to-F32 cast and LSE subtraction.
Existing I64 gather has the same public ABI and typed entry family.

cuda_logprob_rows retains first-dimension contiguous BF16 index_select,
SmallIndex for <=16 rows, original TensorInfo collapse/reduce metadata,
128-thread maximum and SM*8 grid cap. SM count is startup admission metadata.
This covers the Qwen128MiB capture width. The original larger-index branch
uses gather; >16 selected rows currently REFUSE this component and need that
original fast-path binding for broader vocabulary shapes. It must not be
replaced with a scalar copy loop or differently sized chunks.

cuda_logprob_pointwise exposes one original operation per call. The complete
cuda_logprob_keys C17 program submits fourteen separate operations:

1. BF16->F32, then I32-view->I64 conversion.
2. F32==0, CUDA scalar zero fill, opaque WHERE to canonicalize signed zero.
3. I64<0, bitwise NOT, XOR0x80000000, opaque WHERE, subtract0x80000000.
4. Original I64 arange, shift32,0xffffffff-token_ids, column-broadcast OR.

The scalar-zero fill is part of the original scalar WHERE overload:
[pinned TensorCompare.cpp](https://github.com/pytorch/pytorch/blob/9186a08b2c12b534aa935ca92e3f94834939c06a/aten/src/ATen/native/TensorCompare.cpp),
and retained TensorFactories.cpp creates the CUDA scalar via fill_. There is
no numerical I32 cast of values.view(I32), fused key worklet, F64 key conversion
or alternate ordering. Existing typed original I64 sorted top-k consumes keys.

Original CUDALoops result/alignment vector dispatch, cast128x4, broadcast128x2,
opaque WHERE, scalar wrappers, bitwise arithmetic and arange64x1 are retained
without a Torch runtime. The private dtype facade extends to I32/BOOL and four
operands; numerical loader/storer bodies remain unchanged. Source generators
record exact selected-text hashes and the uniform execution guards.

The whole key program validates shapes/spans/guards and lifetime aliasing before
its first submission. Source and original named values/bits/ordered/token_ids/
keys remain protected through capture; temporary roles may reuse memory only
after the last original same-queue consumer. Logical role extents are not an
allocator byte total or GPU completion proof. Partial submission retains every
loan until checked retirement. These components allocate/read back/publish no
collector or model state and add no worker/event/queue/wait.

## Remaining integration and acceptance

The later [concrete capture source](CUDA-LOGPROB-CAPTURE.md) now advances the
owner/frontier/commit integration described below. The9de49759 receipt keeps its
original source-only component scope; it is not retroactively qualified.

Complete capture still requires a concrete bounded owner, original chunk order,
accepted DEVICE row indices, LSE/gather/key/typed top-k wiring, and the separate
chosen->top-score->top-ID HOST frontiers on the existing reusable completion.
Collector.add must finish for EVERY selected Stream BEFORE State commit,
grammar advance or emission. Optional callback return is not that guarantee.
Then finish concrete grammar/window/configuration branches, perform one grouped
coherent rebuild/control/lifetime/parser/metric/ASan/UBSan pass, qualify installed
SDK/original-weight State/logit/token/native-fit/fault/pressure, compare matched
repeated original/native startup/warmup/performance, and Terminal Bench last.

Only official source downloads/materialization/identity/format/archive operations
occur here. The failed first worklet materialization remains with actual exit1;
its corrected rerun does not erase it. Source-read path errors/output truncation
are recorded without inventing individual command exit codes. Evidence:
evidence/logprob-gpu-path-dev-r1; [receipt](benchmarks/2026-10-07/logprob-gpu-numerical-source/verification.json).
