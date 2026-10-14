<!-- SPDX-License-Identifier: MIT -->
# Original sampling elementwise operations under C17 control

`cuda_pointwise.h` ABI1 supplies twelve operations needed by the original
main nucleus/shares producer: BF16/F32/F64/I64 conversions, F64 scalar division
and multiplication, row-broadcast subtraction, exp, floor, I64 scalar addition
and F64/I64 fill. This is a standalone shared-core component. Main sampling
production and request/output selection have not yet selected it.

Official PyTorch source is pinned at
`9186a08b2c12b534aa935ca92e3f94834939c06a`. Twenty-two untouched official
source files extend the recorded URL/bytes/SHA inventory, including original
NVIDIA CUDALoops, BinaryDivTrue/BinaryMul, Copy, Fill, floor, ufunc add, dynamic
casts, actual header-only BFloat16 and the original ufunc code generators.
`extract-pytorch-pointwise.py` mechanically retains63 definitions from18 source
files. Three execution kernels gain a uniform immutable U32 guard. Numerical
source and translated control retain MIT AND BSD-3-Clause and the original BSD3
notice. Private type facades admit the selected BF16/F32/F64/I64 sampling domain;
this does not reproduce every PyTorch dtype or add an ATen runtime.

The C17 contract preserves separate original dispatch paths:

- Dynamic conversions use128 threads and4 items with original
  LoadWithCast/StoreWithCast and TrivialOffsetCalculator.
- Contiguous F64/I64 operations use original vector width2,128 threads and8
  items when all actual pointers are16-byte aligned. Vector-width1 fallback
  uses128x4 with original loaders/storers without dynamic casts. The vector
  kernel's final partial block retains the original8-item tail policy.
- Row-broadcast subtraction retains original byte OffsetCalculator metadata,
  including singleton dimensions, and the128x2 legacy path when columns>1.

Original scalar division calculates the double reciprocal on the HOST and
uses GPU multiplication. It does not replace this with per-element division.
Subtraction retains `ufunc::add(self,other,alpha=-1)`; exp, multiplication,
floor and conversion remain separate operations. No fusion is introduced.

Planning admits positive rows<=65535 and original32-bit byte indexing. It
reads descriptors only and refuses atomically. Validation checks stream,
extent/address overflow, dtype alignment, disjoint consumed input/output/guard
regions and empty unused inputs before submission. All loans remain private
through caller completion or failed drain. Enqueue adds no allocation, SDK
query, readback, event, worker, wait or accepted State publication. Existing
numerical/public components remain unchanged; the new optional CUDA target
requires a coherent later SDK/provider/consumer build.

One focused Debug CTest and one ASan/UBSan/LeakSanitizer CTest pass; sanitizers
run outside ptrace. They check actual C17 launch/error frontiers, loan refusal,
alignment, indexing and reciprocal bits. A separate HOST syntax-only compile
instantiates the numerical templates over inert CUDA declarations, replacing
four launch expressions with ordinary calls in a preserved derived source.
That source is never linked or evaluated. Source regeneration/check passes.
Initial fixture compile2 and syntax-transform assertion1 are preserved; the
corrected commands exit0. NVIDIA branch anchoring and conditional-brace
extraction are corrected before any CUDA compilation. These checks confer no
CUDA SDK, arithmetic, vendor, model, integrated sampling or performance parity.
[Source-bound receipt](benchmarks/2026-10-07/pointwise/verification.json).

Next, compose original scaling/max/subtract/exp/multiply/floor/I64 mass and
padded shares/packet production, then select the main sampler and integrate
request output. Warm/cut/prefix/pressure branches remain before new GPU/evaluation
campaigns. Existing bench remains AR. No remote job, build, lease, GPU/model
action or reference restart occurs at this checkpoint.
