<!-- SPDX-License-Identifier: MIT -->
# SSM convolution vector-loop preparation — R811

The candidate changes only the compiler unrolling policy of the four-vector
convolution epilogue. R811 source/host checks,R812 actual HIP build,R813 complete
client link,and R814 GPU arrays/FP64/graphs/loaded images pass. **The completed
operator comparison shows no isolated gain:**4.596427to4.600020ms(+0.078174%),
with opposite order strata. All eight pairs are retained. The normal R757 build
remains selected;AR and MTP are unchanged.
[Actual GPU result and every timing pair](SSM-EPILOGUE-VECTOR-OPERATOR-R814.md).

## Actual GPU-masked HIP build — R812

Both private objects compile with the pinned gfx1151 compiler. The imported
selected native object is not recompiled. The unlinked exact-body sentinel
matches its complete projection and boundary instruction bytes,full metadata
apart from names,and descriptors apart from their validated entry relocations.
The candidate retains the full ABI,numerical/execution descriptor controls,
boundary function and zero scratch/spills. Independent review replays the
complete actual images and agrees exactly with the build audit.

| Projection resource | Selected native | Extraction sentinel | Candidate |
| --- | ---: | ---: | ---: |
| Function bytes | 19936 | 19936 | 10316 |
| Instruction packets | 3551 | 3551 | 1719 |
| Used VGPR / SGPR | 211 / 23 | 211 / 23 | 211 / 24 |
| LDS bytes | 49152 | 49152 | 49152 |
| Scratch / spills | 0 / 0 | 0 / 0 | 0 / 0 |
| Static exp / reciprocal packets | 128 / 128 | 128 / 128 | 32 / 32 |
| Static WMMA / CTA barriers | 64 / 2 | 64 / 2 | 64 / 2 |

The smaller static exponential count represents a retained four-iteration
loop,not fewer dynamic SiLU operations or reduced mathematical work. Hardware
instruction-cache behavior and net performance have not been measured.

Four actual CTests pass without skips:normal/sanitized complete C17/C++20
enqueue,source composition,and metadata/descriptor refusal controls. The
sanitizer case enables ASan/UBSan and leak detection. Build,independent review
and driver exit0. All734 collected artifact hashes and two external retirement
scans verify. Sampled remote CPU/GPU temperatures are62.125/39C;CPU limit100C.
Owner-waived leases/ports stay empty;no waived check is claimed. No GPU/model
forward,installation,tuning,cleanup,normal promotion or future grant occurs.

Plan SHA256 `0c9f2864d9548a46fcf536ca1180905f41fea7691ea914002ca195d6dd3941be`;
strong `53467cb6048d95cd42a5e5a72fb4a77dc8a0de9ff8c4bc5b7567dd063c27d620`;
release `a06856c94df5a26fa3403574421be5dea54d4275db6c1146c25af8a7e3c10def`,
at `2026-11-06T17:36:22.375370+00:00`. Evidence is in
`evidence/q2-ar-prefill-recovery-20261019/r812-ssm-epilogue-vector-build/analysis.json`.

The complete GPU qualifier source is also composed by reversible identity
edits over the retained SSM fixture. Full-array,FP64,conditioning,timing,store
coverage and graph-edge helper ASTs remain exact. The inherited checker tests
pass all four methods locally. R813 subsequently links the qualifier with the
exact R812 candidate and selected R757 native archives,compiling only two host
translation units. One new checker CTest,independent complete embedded-image
review,1021hashes and external retirement pass;no numerical object is rebuilt.
R814 then executes the saved client and independently replays all full arrays
on local CPU after release. All31hashes and both external retirement scans pass.

## Actual selected target

The existing R802 reconciliation of the closed R785 selected-control trace
attributes 149.622449 ms per physical2048-token chunk to this projection:
4608 calls across128 chunks,36 per chunk,10.089214% of the prefill kernel sum.
All57 names and their durations are classified; this is an existing profile,
not a new timing run. Attention remains the largest individual leaf at
164.469326 ms/chunk. R810's distinct Q2 ownership candidate was slower in both
tested routing distributions; its native fallback remains selected.

The actual SSM tensor/launch is M16384/K2560/N2048. Weights are original Q8_0
(34 bytes per K32 block),activations are F16,and the existing ordered WMMA
accumulates in F32. The fused four-tap convolution and SiLU keep their original
F32 arithmetic. The family name does not mean F16 storage for the weights.

The retained weight footprint is44,564,480bytes and the input footprint is
10,485,760bytes. Source tiling requests713,031,680weight bytes and
671,088,640input bytes per complete operator,including repeated tile requests.
These are logical requests,not measured DRAM traffic or a physical-bandwidth
ceiling. Hardware occupancy and instruction-cache behavior remain unmeasured.

The selected R757 model archive has SHA256
`05af46b251f86e4590f77205c4a3b2a376bd6493493755e248ef96d9595a39aa`.
Its actual `f16_projection.hip.o` member is exact to the retained qualified
control (`a96d86160d8928cb31452f97c82ccb9cedc9aeea592dd9638785e6ae255cfdee`).
The complete image SHA256 is
`a8bda5a3f7ec77233d2e521bdcebf86174dfe6d4e33bea667d57776154464242`.
It is also found as a complete image in the selected captured executable.
Actual local disassembly replays both complete projection/boundary functions
and their instruction-byte hashes against the retained independent audit.

| Native projection resource | Actual selected value |
| --- | ---: |
| Used VGPR / SGPR | 211 / 23 |
| LDS bytes | 49152 |
| Scratch / spills | 0 / 0 |
| Threads / wave | 256 / 32 |
| Kernarg bytes / explicit arguments | 160 / 12 |
| Function bytes / instruction packets | 19936 / 3551 |
| Static WMMA / CTA barrier packets | 64 / 2 |

Full metadata is reused from its validated reader only after complete image
byte equality. Local LLVM replays actual instruction coverage and descriptor
entry binding; no new YAML parser or dependency installation is used. The
canonical generated grid4 body is byte-identical to R757. All prior source
dependencies match except one exactly checked appended dense-Q8 CU route
enumerator; pre-existing enumerators,structs and SSM statements remain exact.
The retained preprocessed parent proves AddressMode2 and full-token-tile=false.

## One priced hypothesis

The original fully unrolled convolution emits128 static `v_exp_f32` packets
in this function. The private candidate preserves the original outer
accumulator-index unrolls and changes only the inner `v=0..3` output-vector
loop to `#pragma unroll 1`. Its index touches already-transposed scratch,
coefficient rows and independent four-channel outputs,not the live matrix
accumulator array. It should reduce repeated static epilogue code,at the cost
of extra loop/address/control instructions. Actual compiler behavior and net
latency must be measured; no reduced dynamic-math or register-count claim is
made from this pragma.

WMMA ordering,global prefetch,Q8 reconstruction,F16 operand conversion,
four-tap rounding,LDS sizes and both CTA barriers remain source-identical.
Tail/history handling and the separate boundary kernel are retained.
This differs from the already tested B-lookahead R693,CU mode R750,K32-stage
R773,full-token R512 and coefficient-cache R612 candidates. None is rerun here.

The private source is generated from canonical files by
`tools/qualification/ssm-epilogue-vector-compose.py`; it does not add a second
numerical implementation or a product selector. An unlinked extraction
sentinel has the same generated body without the one pragma change. The
masked build must prove exact sentinel function,descriptor and full metadata
before accepting the candidate's resource/ABI audit. The static checker rejects
spills,changed numerical controls,changed boundary code,unexpected modules and
an unchanged candidate function for which no performance experiment is justified.
MIT upstream provenance and existing notices remain in the source composition.

## Completed checks and retained failures

- [x] Actual selected archive member,complete image,function bytes and canonical
  generated-body binding; existing current phase attribution.
- [x] Exact one-edit reverse projection,complete two-launch entry and malformed
  source refusal tests:four test methods.
- [x] Actual C17 owner and C++20 enqueue program:8valid calls,456invalid-input
  refusals,16sticky enqueue-error checks,twelve explicit arguments.
- [x] Same real program under ASan/UBSan/LSan; leak detection enabled.
- [x] Three metadata/descriptor test methods,including438forbidden single-bit
  changes,full explicit/hidden arguments,and execution/type/resource refusals.
- [x] Actual HIP sentinel and candidate compilation,four actual CTests and
  native-code extraction neutrality with the pinned target compiler in R812.
- [x] Complete numerical checker adaptation by reversible identities;unchanged
  full-array/FP64/conditioning/timing/graph helpers and four local test methods.
- [x] Link the complete qualifier with the saved candidate and original native
  archives;verify actual embedded image roles and exclusion of the sentinel.
- [x] Complete GPU arrays,FP64 witnesses,changed-input graph replay and actual
  loaded images,using the existing numerical oracle unchanged;exact CPU replay.
- [x] Matched complete-operator timing:three favorable native-first pairs and
  three unfavorable candidate-first pairs;all samples retained,no promotion.
- Normal-core integration/model confirmation is not admitted for this mixed
  order result. It remains a gate for any later beneficial candidate;the
  experiment does not justify an unchanged model benchmark or a new selector.

R811 local tests and native disassembly stay below98C;the observed maximum is
57.375C. No CMake/Ninja/ROCm exists locally,so those original executions are
direct host checks,not CTest or HIP compilation. R811 itself performs no .157
admission,stage,model request or GPU work. The later R812 masked build and four
CTests are reported separately above;R814 is now the latest actual release.

The initial composition test failed two cases because its additional prefix
check replaced unrelated earlier pragmas with identical indentation. It now
compares the exact two sides of the single anchor. Two original intake failures
are retained:an unexplained header hash was refused before its exact enum-only
delta was identified; scanning host executable/debug bytes as if they were the
HIP section was refused at ELF validation. The corrected intake reads the actual
`.hip_fatbin` section without modifying the executable or historical evidence.
These are preparation/checker failures,not GPU numerical failures or timings.
An initial final-check also refused a publication temperature log still being
written by its outer wrapper. That initial inventory is retained separately;
publication logs are now checked only after the wrapper actually terminates.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r811-ssm-epilogue-vector-preparation/`:
`intake.json`,`verification.json`,actual normal/sanitized command records,
native ISA logs and all original failure/thermal records. Raw extracted
codeobjects/fatbin and CPU executables remain local,outside Git.
