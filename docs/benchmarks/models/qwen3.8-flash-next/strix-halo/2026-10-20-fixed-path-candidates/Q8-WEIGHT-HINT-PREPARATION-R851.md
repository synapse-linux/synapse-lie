<!-- SPDX-License-Identifier: MIT -->
# Original Q8 weight-load hint preparation: R851

**Update,2026-11-07:** actual R858/R860 builds,15 CTests,complete machine/IR
and loaded-image audits and R861 GPU qualification now pass. Latency improves
0.226%/0.588% on the two reached shapes,12/12 pairs each. Model integration and
canonical model PP/TG remain open;R757/MTP unchanged. Historical preparation
observations below retain their original scope.
[Actual result,failures and remaining checklist](Q8-WEIGHT-HINT-OPERATOR-R861.md).

Private source and CPU checks are complete. The actual HIP numerical kernel,
GPU arrays, graph integration and performance are **not qualified**. Selected
R757 and the running R848 original Mini binary remain unchanged.

[R852 binds the operator qualifier to the selected CU control](Q8-WEIGHT-HINT-SELECTED-CONTROL-R852.md),
with source-bound normal/sanitizer dispatch checks and the complete CPU-tested
result reader. It does not close the actual HIP/device/performance gates below.
[R853 adds the complete-machine gate and original tensor/call pricing](Q8-WEIGHT-HINT-MACHINE-GATE-R853.md);
its actual candidate build and GPU gates remain pending.

R849 attributes 8.710 ms per saved ordinary-AR forward to the already selected
two-wave Q8 K2560 entry. Its M16384/M13312 shapes are a different path from
the generic-Q8 calls changed by R822 and separated in R850. Prior scale/layout,
row-owner and address-transport negatives remain retained; this preparation
does not repeat those candidates or turn the profile into a bandwidth limit.

The distinct hypothesis is to hint only the original Q8 weight code and scale
loads as non-temporal. Activation reads remain ordinary loads. Both code and
scale reads change because leaving scales on the ordinary policy still touches
the same original weight cache lines. Cache-policy hints may help or hurt this
workload; no cache-residency, physical-traffic or speed result is inferred.

| Item | Private source contract |
| --- | --- |
| Reference | `kernels/hip/qwen_flash/q8_k_cooperative_body.inc`, selected CU entry |
| Candidate | `tools/qualification/q8-weight-cache-hint-probe.hip` |
| Actual private entry | `lie_qualify_q8_weight_cache_hint` |
| Intended numerical shapes | Q8_0 K2560, M16384 or M13312, one ordinary-AR row |
| Weight representation | Original 34-byte Q8_0 blocks, original raw half scale bits |
| Input representation | Original 36-byte Q8_1 blocks |
| Source changes | Two reversible substitutions, code-load helper and scale-load helper |
| Intended workgroup | 64 threads / two wave32, selected CU execution mode |
| Mathematical body | Original rounded F32 products, ordered FMAs and butterfly |
| Synchronization | Original 2560-byte LDS and one barrier in the source |
| New mirror / precision conversion | None / none |
| Production caller or default | None changed; private qualification only |

The shared C17 validator retains original extents, two-byte weight alignment,
four-byte activation/output alignment, disjoint spans, shape and format checks.
The actual borrowed three-pointer enqueue is reused. This private shape gate
does not establish the model's semantic ordinary-AR/non-MTP role; any eventual
model integration must preserve that common-core eligibility separately.

The implementation uses Clang's documented
[non-temporal load builtin](https://clang.llvm.org/docs/LanguageExtensions.html#non-temporal-load-store-builtins).
Clang explicitly does not guarantee that every target emits a hardware hint.
[LLVM's GFX10/GFX11 cache-policy mapping](https://llvm.org/docs/AMDGPUUsage.html)
and the actual local gfx1151 sentinel show `slc dlc` on these weight loads.
These flags are not a measured cache bypass or an achieved-bandwidth result.

## Actual local results

The final local run uses Clang23.1.4 with GPU visibility masked. Eight actual
transport binaries cover C17/C++20, hint OFF/ON and normal/combined
ASan+UBSan with leak checking. Across them, 2,097,152 original scale-bit reads
and 16,777,216 code-word reads pass. Every one of the 65,536 half bit patterns
is checked at four legal two-byte alignments; guard bytes remain unchanged.
These are byte-transport checks, not CPU dot products or model inference.

Two more binaries compile the real C17 shape owner and C++20 private enqueue
through the existing host launch recorder. They verify both supported shapes,
four recorded accepted launches in total, 80 pre-enqueue refusals and original
sticky launch-error behavior. No GPU API executes in that recorder.

The exact composer restores the complete original numerical body byte for byte
and rejects seven missing, duplicated or already-edited source cases. Invalid
hint values 2/-1 are rejected by the actual compiler. The generated body SHA256
is `4bc0c57cfb9389b5436641b433d839f56a7f966f3038145dbf756ef0470092dc`.

Separate freestanding C17 **load sentinels**, compiled locally for gfx1151,
wave32 and CU mode, emit:

| Load | OFF | ON |
| --- | --- | --- |
| Original weight code word | `global_load_b32` | `global_load_b32 ... slc dlc` |
| Original raw scale bits | `global_load_u16` | `global_load_u16 ... slc dlc` |
| Activation word | `global_load_b32` | Exact same complete sentinel function |

These small functions are not the complete HIP numerical kernel. Local Clang23
is not the pinned remote ROCm compiler. The saved complete local IR/assembly
is hash-bound; no actual HIP resources, loaded GPU image, launch, graph,
numerical parity or throughput follows from this compile-only result.

The final check has 30 actual commands: 28 exit0 and two deliberate invalid
compile cases exit1. An independent saved-output review verifies the sources,
outputs, original failures, complete local sentinel-output hashes and thermal
record. Peak local temperature62.125C<98C. A standalone object-only HIP recipe
and six CPU CTests are prepared; **CMake/CTest and full HIP compilation have
not run** on this local machine, which lacks the required SDK/build tools.

## Preserved failures

The first three attempts retain compiler exit-6 from LLVM23 X86 instruction
selection in the combined producer/test function. Replacing a vector load with
the scalar alias, then disabling loop/SLP vectorization, did not fix it. All
original source snapshots and command exits remain local evidence. The final
test separates the real readers into another equally instrumented translation
unit, keeps O3, uses no LTO and disables no sanitizer. Both reader and producer
then compile and execute in all eight modes. This is an isolation workaround,
not a claimed upstream LLVM fix or proof of its root cause.

Attempt4 subsequently retains frontend exit1 for the unsupported local driver
spelling `-mwavefrontsize32`. The actual local help identifies
`-mno-wavefrontsize64`; corrected attempts5/6 pass. The independent review
preserves every earlier unexpected exit. None of these attempts ran on .157.

## Remaining gates, in order

- [x] Original-format, one-axis private source and exact reversible composition.
- [x] Actual C17/C++20 normal and sanitizer byte transport / shared entry checks.
- [x] Actual local load-only gfx1151 code generation and independent saved review.
- [x] Standalone object / CPU CTest recipe prepared, no model registration.
- [x] Actual pinned HIP compile and complete native-control extraction-neutrality
  check; reject unintended input, arithmetic, ABI, scheduling or resource changes.
- [x] Full-function code/descriptor audit: original CU mode, all loads, LDS,
  barriers, registers and scratch. The sentinels cannot satisfy this gate.
- [x] Complete GPU output arrays and numerical reference, changed-input graph
  replay, original operands and actual loaded-image custody.
- [x] Balanced full-operator timing for both original shapes, native selected CU
  control, fixed original values and all samples/order strata retained.
- [ ] Only if qualified, common-core ordinary-AR eligibility and a separate
  canonical model comparison. No retrospective selector or predicted speedup.

R848 Mini remains the sole .157 owner. The prepared HC-down R845/R846 work
still precedes a new Q8 GPU scope after Mini's actual closure; R847's unused
old predecessor plan must not be reused. No new remote scope or future grant.

Provenance: the unchanged original numerical body/materializer and MIT Gufo
attribution remain in their existing files. New source is first-party MIT;
only weight-load hints are composed into a private copy. No DS4/sibling code,
requantization, model modification or harness patch is introduced.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r851-q8-weight-cache-hint-preparation/`,
final `attempt6/verification.json`, `attempt6-thermal/result.json`, `review.json`
and original failed-attempt inputs/exits. No new performance gain is claimed.
