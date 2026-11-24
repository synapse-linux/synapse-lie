<!-- SPDX-License-Identifier: MIT -->
# Q2-down temporal raw-code reuse — R433 private preparation

The actual selected R420/R4218K trace prices the reached Q2-down kernel at
150.169ms/48 calls in the final2048-token prefill chunk. R432 reattributes that
exact artifact with complete phase closure, rather than carrying forward an
older profile. The operator has original Q2_K expert weights, M2560/logicalK640,
physicalK768, BM128/BN48/BK2 and eight wave32 groups. Ordinary AR is a separate
vector path. No decode, MTP, model file or normal selector changes here.

## One byte-reuse hypothesis

Each original fetch lane consumes a32-byte code group twice: BK2 stages0/2
select different two-bit planes of the same group; stages4/6 do the same for
the next group. The private shared-body specialization retains only those raw
bytes in registers, refreshes every four K32 blocks and then performs the
unchanged plane shift. Both original row-owning lanes remain independent.

This is temporal reuse, distinct from R168/R170's adjacent-lane DPP exchange,
R333's half-wave palette reconstruction, BK4 staging and wave-owned activation
delivery. Those negative results remain valid in their recorded scopes. No
cross-lane instruction, metadata/affine caching, activation reordering or extra
LDS/barrier is introduced by this axis.

Source requests per output row, including both fetch lanes:

|Requested original bytes|Native|Private|
|---|---:|---:|
|Encoded codes|640|320|
|d/dmin words|80|80|
|Scale/min bytes|40|40|
|Total|760|440|

Original physical row storage remains252bytes;212 unique original bytes are
needed for logicalK640. The320-byte request reduction is42.105% of these source
requests, not a physical DRAM saving or expected latency gain. Identical-address
lane loads and repeated stages can already coalesce or hit cache. Retained
coefficients, F32 affine/FMA/palette, existing F16 rounding, K16 WMMA order,
activation staging, live16-token fragments and output inverse/half stores stay
unchanged. No new quantization or precision conversion is added.

## Actual compiled implementation and common owner

`kernels/hip/qwen_flash/q2_code_reuse.hip` privately instantiates the common
`RoutedQ2HalfStorageKernel` body under a distinct numerical symbol. A compile-only
capability prevents normal inclusion. Existing C17 exact-down eligibility,
borrowed bindings and grid planning are reused; the actual entry passes the
original twelve arguments, stream and20-by-tiles/block256 geometry. Normal
bench/server still use the selected R420 products. No model caller selects
the candidate, and no actual GPU launch has been verified.

The final rebuild preserves all42 native GPU instruction extents and complete
argument/resource metadata. The candidate has exactly one numerical function;
its complete argument metadata matches the parent's. Full-function disassembly
coverage passes, with the original12 static WMMA instructions and8 static
barriers. The scalar conditional branch skips the two code-load instructions
on alternate stages while metadata and activation loads remain outside it.
Dynamic hardware traffic and occupancy have not been measured.

|Static resource|Native|Private|
|---|---:|---:|
|VGPR|96|104|
|SGPR|38|38|
|LDS bytes|18560|18560|
|Private bytes / spills|0 / 0|0 / 0|
|Kernarg bytes|96|96|
|Instruction packets|2641|2654|

The eight additional registers and branch are real costs. No performance
eligibility follows from fewer source requests or a successful compile.

## CPU qualification and preserved failures

Eight focused CTests pass in normal and ASan/UBSan/LeakSanitizer modes. Each
mode performs20,971,520 raw-code address/plane comparisons against an independent
per-element Q2_K address formula. All256 byte patterns,256 thread owners,
ten stages and logical/physical tail are covered. Host launch tags compile the
actual private entry and check twelve arguments, grid, stream, eighteen refusing
requests/bindings and propagation of the actual launch-error result. Existing
original-dispatch and common eligibility tests also pass. These are CPU contracts,
not a numerical GPU forward.

The initial sandbox run retained CTest exit8 because LeakSanitizer could not
start under ptrace. The unchanged tests pass outside that sandbox with all
sanitizers enabled. An initial Release-mode control rebuild differed in machine
code; it was not accepted. Matching the original debug-enabled numerical
compilation restores all42 exact instruction/metadata dictionaries. Initial
objects/images, the rejected audit and all actual exits remain preserved.
Final build/test/static driver exits0, peak78.375C under the98C local margin,
GPU visibility masked, nice10 and at most two build jobs.

## Remaining qualification

Before any model/default claim, bind the exact selected parent object and the
complete candidate image into a component fixture. Check full guarded output
arrays, independent encoded FP64 witnesses, sparse/skewed/empty experts,
tile/tail/unaligned cases, changed-input graphs with all twelve actual arguments,
input immutability and complete loaded code storage. Then measure complete
operator latency with matched conditioning and balanced repeated order, retaining
every slow sample. Only a qualified benefit proceeds to the common model caller
and PP2048/TG128 corpus-walk confirmation, separately from AR guards.

No GPU run, new throughput, original-weight/task quality, current API deployment
or new window is claimed. R420's selected R421 model rates and R431's last
verified release remain unchanged. Broader2300PP/37AR stay open; MTP optimization
remains paused. This closes private source/CPU/ISA preparation, not P03 or the
performance objective.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r433-q2-code-reuse-preparation`.
[Preparation receipt](../../../../../development/validation/qwen-q2-code-reuse-preparation-2026-10-27.json).
