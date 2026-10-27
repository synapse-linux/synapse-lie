<!-- SPDX-License-Identifier: MIT -->
# SSM K16 fragment lifetime — R441 static hypothesis not realized

The source change does not deliver its intended register reduction with the
current compiler. Both selected and private functions allocate220VGPR; all64
WMMA instructions, actual register operands and their order are identical.
The private function adds three ALU-delay packets and one wait-count packet.
No GPU run is planned for this instance. This is a compiler/resource verdict,
not a numerical qualification, measured slowdown or general algorithm veto.
Normal R420/R421 throughput and paused MTP remain unchanged.

## Actual current target and prior experiments

The exact selected R420/R421 trace, re-attributed in R432 and repriced after
R440, reaches the stacked SSM projection/convolution36times per2048-token
chunk. At8K it costs153.248406ms/11.654548% of kernel duration; at256K it costs
167.642416ms/9.925619%. Those are retained diagnostic profile costs, not a
new profile or unprofiled model throughput. The stage label is the full
`Q8-stored SSM input projection/convolution`, not a short `ssm` alias.

Weights are original Q8_0, input F16 and accumulation F32. Actual dimensions
are M16384/K2560/N2048,10240 convolution channels and four taps. The real
caller is `Executor::LinearAttention` -> `DenseF16SsmGemm` -> shared C17
`LIE_QWEN_F16_SSM` plan -> `DenseF16SsmGemmOwned`. It enqueues the projection
and native boundary convolution. Native BM256/BN128/BK2/WM8/WN1 stays.

Prior direct-B R380, register-A R248, token reuse R246, feature reuse R158/
R160, delayed input R156 and compact-A R360 retain their scoped negatives.
The new source changes neither global load ownership nor LDS layout. In
particular it does not repeat direct-B's additional global input requests,
register-A's lane exchanges, a wider tile, a smaller K stage or new packing.

## One source-lifetime hypothesis

Each K32 block contributes two ordered K16 products to each accumulator.
Instead of naming both halves of A/B at the same time, the private source
visits all low-half output fragments, then all high-half fragments. Every
accumulator still receives low then high before the next K block. Original
cooperative Q8 fetch/decode, input lookahead, shared writes/reads, barriers,
WMMA arithmetic, convolution/history/Z/guard/tail stores stay unchanged.
Compiler scheduling anchors separate the source fragment lifetimes without
adding GPU or CTA barriers. No new precision conversion or quantization.

For the full2048-token operator, repeated source weight/input payloads remain
713031680/671088640bytes. Compute LDS A writes/reads remain1342177280/
2684354560bytes and B writes/reads671088640/10737418240bytes. These are source
requests, not physical memory transactions or a bandwidth ceiling. The
candidate saves no global/LDS bytes and adds no mirror or allocation.

## Actual compiler result

| Static property | Selected native | Private |
|---|---:|---:|
| Instruction packets |3877|3881|
| VGPR / SGPR |220 / 19|220 / 19|
| LDS bytes |49152|49152|
| Private bytes / spills |0 / 0|0 / 0|
| WMMA instructions |64|64|
| CTA barrier instructions |2|2|
| Kernarg bytes |160|64|

The shorter private ABI contains only the SSM operands; it does not imply
less computation. All23 selected native GPU bodies and full metadata, plus
all11 public host entries, are exact in normal, direct-B and new modules.
The existing R378 direct-B numerical function and its full metadata also
remain exact after extracting its private enqueue/boundary sequence into a
shared entry include. Exactly one new numerical function is added privately.

The full64-instruction WMMA operand sequence hashes to
`6b1777563e41701c85d5394d9bad7ad810baafffabe99ad4709f91ae19f35311`
in both entries. Peak allocation and that sequence do not prove complete
live-range or dynamic timing equivalence. They do show that the hypothesized
allocation reduction is absent; no speed claim is made from source scopes.

## CPU entry checks and retained failures

Six focused normal/ASan/UBSan/LSan CTests pass. The actual shared private entry
is compiled with a host-only recorder for both new and existing direct-B
identities. Each mode checks eight row counts1024/1025/1055/1056/2047/2048/
2049/8192, both kernel grids, all15 raw arguments/queue,152 pre-enqueue
pointer/alignment/shape refusals and separate projection/boundary error
propagation. These are CPU descriptor/entry tests, not8192-row GPU evidence
or proof of buffer allocation extents. Original C17 projection policy tests
remain unchanged.

Initial host compilation fails on mixed-type multi-variable `auto`; its
source and exit1 are retained. The next link fails because the existing C17
policy test exports a test function rather than `main`; its build exit1 is
retained. A tiny C17 main now calls the unchanged policy test. Initial audit
exit1 passed an x86 host object to the AMDGPU-only extent reader; the corrected
bounded ELF host-symbol reader and unchanged GPU extent checks pass. These
are tool/test integration failures, not numerical kernel failures or GPU runs.

Local build/tests are GPU-masked,nice10/max two jobs. Final build peak84.25C,
earlier failed build peak87C, all below98C. No .157 stage/admission/job/FD/
lease/waiter/reservation, model read/hash/copy/conversion or GPU command occurs.
Standing owner waiver is leases=[]/owner-waived-five-fds; no waived-lock or
future-grant claim. Last actual release remains R440.

## Next evidence boundary

Do not run or promote this unchanged compiler instance. The next source
intake should price cooperative B-fetch ownership/coalescing from actual
addresses and compiled loads, preserving total bytes and native arithmetic.
Any distinct candidate must prove a real changed execution mechanism before
full original-operand GPU/graph/image and matched operator qualification.
Only an accepted operator benefit proceeds to shared model integration and
canonical PP2048/chunk2048/TG128 corpus-walk. Broader P01/P05/Q8,
original-F32/task quality, serving/concurrency and2300PP/37AR remain open.

[Structured source/CPU/ISA record](../../../../../development/validation/qwen-ssm-k16-fragment-preparation-2026-10-27.json).
[Prior direct-B result](SSM-REGISTER-B-COMPONENT.md).
