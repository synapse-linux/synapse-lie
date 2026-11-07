<!-- SPDX-License-Identifier: MIT -->
# SSM prefill weight-cache policy: R878 preparation

A private source candidate and CPU checks are ready. The candidate changes only
the SLC cache-policy bit on the selected SSM projection's original Q8 loads.
There is **no full HIP-operator build, GPU qualification, timing or default
change**. R871 Mini remains the sole active model scope. The queued R874 normal
Q8 delivery retains priority after its verified retirement and collection.

[R879](SSM-WEIGHT-STREAM-QUALIFIER-R879.md) subsequently binds the complete
qualification source, unlinked native-policy control and full WGP intake.
Its CPU checks pass; the actual full HIP/GPU and performance gates below remain
open. No earlier source, qualification record or measured result is rewritten.

## Attribution and hypothesis

The closed R842 control, analyzed by [R844](CURRENT-FIXED-STAGES-AND-HC-REUSE-R844.md),
attributes 146.468 ms/36 calls to this prefill projection at 2K and 158.072 ms
at 256K. These are profiled costs per 2048-token chunk, not fresh throughput.
All 13 families and 128 chunks are classified; this is one substantial fixed
cost, not the whole prefill bottleneck. Its selected full function has 211 used
VGPR, 49152 LDS bytes, no scratch and 3551 static instruction packets.
Those facts do not establish physical occupancy or a bandwidth ceiling.

| Property | Native | Private candidate |
| --- | --- | --- |
| Reached shape | M16384/K2560/N2048 | same |
| Geometry | BM256/BN128/BK2, WM8/WN1, eight wave32 | same |
| Traversal | selected fixed grid4 | same |
| Weight resource and byte offsets | native raw-buffer descriptor | same |
| Per original Q8 block | scale16 + codes128 + codes128 bits | same |
| Raw-buffer `aux` | 0 | 2, SLC only; GLC/DLC remain zero |
| Numerical operations | original reconstruction, ordered K16 WMMA, F32 convolution | same source |

One complete operator's source requests remain 713031680 weight bytes and
671088640 input bytes. The unique original Q8 matrix is 44564480 bytes. No byte
reduction, persistent mirror or narrower value is introduced. The hypothesis
is that the alternative weight-cache policy can improve this operand stream's
interaction with input and output traffic. Reuse across token panels could
instead make it worse. No counter currently demonstrates either cause.

The [Clang 23 builtin reference](https://releases.llvm.org/23.1.0/tools/clang/docs/AMDGPUBuiltinReference.html)
defines the pre-GFX12 auxiliary cache bits. The
[AMD RDNA3.5 ISA cache-policy table](https://docs.amd.com/api/khub/documents/UVVZM22UN7tMUeiW_4ShTQ/content)
distinguishes their effects. This candidate selects only SLC, rather than
assuming that the AR hint's SLC/DLC combination transfers to prefill.
Documentation of a flag is not evidence that it improves this operator.

## Source, actual caller and previous negatives

The existing MIT numerical port derives from independently pinned Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`; existing notices remain intact.
`kernels/hip/qwen_flash/f16_projection_body.inc` and
`tools/qualification/ssm-grid4-fixed-probe.hip` supply the selected source.
The shared normal SSM model caller is unchanged. The new private qualifier's
real entry is `lie_qualify_ssm_weight_stream`, launching
`DenseF16SsmWeightStreamKernel<>` and its original boundary operation. The
dedicated object recipe is `tools/qualification/ssm_weight_stream/`.
It is not linked into bench, server or the active Mini artifact.

`ssm-weight-stream-compose.py` reuses the existing isolated-source mechanism;
it does not reuse CU execution mode. Three reversible load-callee edits leave
the selected body byte-exact when inverted. Parent body, owner and buffer
header hashes still match the immutable R874 package. The fixed body SHA is
`42f80424b6e5a522bd6a8d9bb8f466f669c4ef2d0a606f7a2ddd77708a11478f`.
The native body, resource factory, load addresses/widths, LDS layout, barriers,
WMMA order, input staging, convolution/history and two-launch entry remain.
The private descriptor continues to refuse non-2048 token counts: no tail
shape beyond its original envelope is silently admitted.

This is distinct from measured negatives: register A +8.5098%, direct register B
+122.414%, token reuse +9.9836%, planar weights +2.455%, compact Q8 LDS +6.617%,
K32 unroll1 +3.393%, K32 stage/BK1 +20.364% and CU mode +3.995% operator latency.
They retain their matched historical parents; their absolute timings are not
pooled as a trend. No unchanged negative is being run again under a new name.

## Executed CPU/compiler checks

The final local CPU method and thermal wrapper both exit0: 18 actual commands,
two actual host recorder executions, normal and ASan/UBSan/LSan requested.
Each recorder verifies eight valid binding/alignment arms, 456 pre-enqueue
refusals, 16 sticky error checks and all original explicit kernel arguments.
Seven malformed source/entry anchors refuse composition. The generator accepts
an identical reconfigure but refuses changed generated source without replacing
it. Four actual negative compilations reject aux1/4/6 and another GPU target.

Freestanding Clang23/gfx1151/WGP/wave32 compilation of the **load helpers only**
produces assembly and LLVM IR. Scale and code helper instruction streams match
after assembly-local function-label normalization, with only `slc` added to
`buffer_load_u16` and `buffer_load_b128`. Exact return widths, offsets and aux
values are checked in IR. The witness POD only represents four words; it is
not a replacement HIP SDK, a model executor or an occupancy measurement.
The complete operator may compile differently and still needs its own audit.

Original failures remain: attempt1/wrapper1 rejects an unsupported local Clang
option `-mwavefrontsize32`; the actual supported option is
`-mno-wavefrontsize64`. Attempt2/wrapper1 correctly refuses an outdated expected
mnemonic (`buffer_load_ushort`) before the reader is bound to the actual Clang23
spelling. Attempt3 and the final method pass, with their exact original sources,
statuses and compiler output retained. No missing or skipped check is called PASS.
CMake/CTest and the complete HIP object recipe have not been executed locally.

Qualification SHA256:
`fb5469d1fc1285c33bd7c78d3e7a52770e58f378d5467b19e7dd0d198497f51b`.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r878-ssm-weight-stream-preparation/`.

## Remaining acceptance work

- [x] Bind reached phase/shape and current matched source; exclude repeated negatives.
- [x] Implement the private load-policy candidate and reversible source composition.
- [x] Execute actual host/ASan/UBSan/LSan and helper compiler/refusal checks.
- [ ] After the active Mini and queued normal-Q8 delivery, freeze a separate
      complete WGP object build/intake against the actual released predecessor.
- [ ] Audit the entire new function/module, native control image, arguments,
      registers, LDS, scratch and actual selected/captured graph route.
- [ ] Compare complete raw/convolution/history outputs, finite stores, guards,
      changed-input replay and independent FP64 witnesses before timing.
- [ ] Measure the complete projection plus boundary in both orders, retaining
      warmups, every slow sample and full timed-output checks; then decide.
- [ ] Only a qualified measured benefit can lead to shared normal prefill
      integration and canonical PP2048/TG128/context/MTP regression checks.

No GPU reservation, admission, future grant or performance improvement is
created by this CPU preparation. Normal Q8's previously measured positive AR
delivery, and the overall PP/ordinary-AR objective, remain open.
