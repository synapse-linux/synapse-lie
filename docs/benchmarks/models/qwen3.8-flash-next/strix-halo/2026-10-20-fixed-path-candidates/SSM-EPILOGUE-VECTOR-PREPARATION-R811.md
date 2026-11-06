<!-- SPDX-License-Identifier: MIT -->
# SSM convolution vector-loop preparation — R811

The next distinct candidate changes only the compiler unrolling policy of the
four-vector convolution epilogue. Source composition and real host checks pass.
**No HIP candidate has compiled or run, and no speed improvement is measured.**
The normal R757 build remains selected; AR and MTP are unchanged.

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
- [ ] Actual HIP sentinel and candidate compilation,actual CTest and native-code
  extraction neutrality with the pinned target compiler.
- [ ] Complete GPU arrays,FP64 witnesses,changed-input graph replay and actual
  loaded images,using the existing numerical oracle unchanged.
- [ ] Matched complete-operator timing; selective normal-core integration/model
  confirmation only if the supported phase/shape/route improves.

Local tests and native disassembly stay below98C;the observed maximum is
57.375C. No CMake/Ninja/ROCm exists locally,so these executions are real direct
host checks,not reported as CTest or HIP compilation. No .157 admission,stage,
model request or GPU work occurs. R810 remains the latest actual release.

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
