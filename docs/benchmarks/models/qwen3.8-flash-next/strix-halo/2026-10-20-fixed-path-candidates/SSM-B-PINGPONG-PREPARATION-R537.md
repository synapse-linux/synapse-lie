<!-- SPDX-License-Identifier: MIT -->
# Original SSM B-panel lifetime — R537 preparation

Status: implemented private candidate, exact selected control/static/CPU checks
pass. No GPU numerical, actual graph/module launch, timing, model or default
qualification. Selected R509 and MTP pause remain.

## Paid family and one hypothesis

The retained R508 first2K trace attributes155.835859ms/12.750%of its classified
kernel sum to original-Q8_0 SSM input projection/convolution. R520/R509 binds
the same complete native numerical function; this is historical attribution,
not new throughput, DRAM traffic or a bandwidth ceiling. Actual shape is
M16384/K2560/N2048, BM256/BN128/BK2, eight wave32/256threads. Shared C17 ordinary
prefill selects `DenseF16SsmGemmOwned` and the original convolution boundary.

Native stages prefetch original encoded A and F16 B into registers while matrix
accumulators remain live. This distinct P01 candidate publishes the same next
B panel directly into the alternate LDS arena, then lets its temporary values
die before matrix work. It retains A lookahead, all loads and rounded operand
bits, the per-output low/high K16 accumulation order, native convolution,
history/tail writes and both original loop barriers. It adds no persistent
weight layout, precision conversion or CPU model forward.

The native terminal barrier retires current B readers before reuse; the native
entry barrier publishes the next B and current A. Stage0 is published before
the first entry barrier. The final stage has no out-of-range prefetch. The
shared C17/HIP slot function selects four K32 slots as two complete B panels.
The original final barrier also retires both arenas before epilogue reuse.
This is ordinary HIP global-load/LDS-store delivery, not asynchronous DMA.
Early global-load completion before LDS publication is an explicit risk.

## Charged storage and actual compiler result

| Property | Selected/control | Private candidate |
|---|---:|---:|
| VGPR / SGPR |220 /19|211 /18|
| Static LDS bytes |49152|65536|
| Scratch/spills |0|0|
| Full function packets |3877|3906|
| WMMA sites / block barriers |64 /2|64 /2|
| Wait-count / ALU-delay packets |272 /661|276 /676|
| Explicit kernel arguments / kernarg bytes |12 /160|8 /64|

The private borrowed entry uses the existing compact SSM ABI; all original
host entries and the full native ABI stay exact. It does not represent a
normal-client ABI change. Per CTA/K64stage the original encoded-A requests are
17408B and B requests/writes16384B; both remain unchanged. A stage occupies
32768B decoded LDS; B adds a second16384B arena. Additional LDS allocation,
extra waits/address work and possible changed residency are paid risks. No
occupancy, transaction, DRAM-ceiling or speed benefit follows from VGPR counts.

The installed ROCm7.2.4 CK_tile header documents a raw-buffer-to-LDS primitive.
A separate minimal compiler-only test of that exact LLVM intrinsic fails with
`Cannot select: intrinsic %llvm.amdgcn.raw.buffer.load.lds` for gfx1151. Actual
compiler exit1 and diagnostic are retained; it is not executed, linked into the
candidate, or treated as proof of a hardware limit. No CK dependency is added.

## Qualification completed and still required

Both C17 normal and ASan/UBSan/LSan tests pass:128 token tiles,20971520 unique
word stores/consumer reads and1696000 zero-tail words per mode. Four broken
lifetime/ownership/tail/source mappings are rejected. This integer model proves
neither GPU ordering nor numerical inference. Nine previous/native preprocessed
body modes are token-exact; five invalid/private/combined compile modes refuse.
All24native GPU function bodies/full metadata and all12native host entries
match the actual selected R509 object. Exactly one private function is added.
Source, full images, objects and complete-symbol ISA extents are retained.
An initial audit expected the historical11host entries; it failed before
publication, was corrected to the actual12-name census and all12are exact.
Maximum observed local build/test temperature83.5C under98C, nice10,max2jobs,
GPU masked; sanitizer execution occurs outside the sandbox.

Next reuse the original complete projection+boundary numerical/FP64/tail/
changed-input/graph/image qualifier with a distinct protocol and exact private
object, then a bounded balanced complete-operator comparison. Reject missing
numerics and wrong variant/ABI; do not infer a gain from code size or registers.
Only a useful qualified component proceeds to the shared model and matched
PP2048/chunk2048/TG128 corpus walks/ordinaryAR guards. R512full-token, R443B-owner,
R380direct-B and R492compact/register-scale results remain distinct negatives.
No unchanged retry, MTP resumption or broader P01/2300PP/37AR closure is claimed.
