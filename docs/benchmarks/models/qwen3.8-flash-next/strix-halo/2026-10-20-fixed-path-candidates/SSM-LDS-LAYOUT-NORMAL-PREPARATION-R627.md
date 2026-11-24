<!-- SPDX-License-Identifier: MIT -->
# R627: canonical SSM LDS layout and shared normal clients

Subsequent [R628 actual normal-model qualification](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md)
completes automatic runtime acceptance and selects normal R627. This document
retains the preparation scope and its then-pending gate.

The accepted [R623 prefill layout](SSM-LDS-COLOUR-MODEL256K-R623.md) is now
implemented in the canonical source and built into shared bench/server clients.
**80 CPU/sanitizer tests pass. No R627 GPU/model run or new speed result is
claimed; R584 remains the selected measured normal build.**

## Implemented boundary

- One `ssm_lds_layout_kernel.inc` defines the numerical instance for normal
  delivery and qualification. It includes the existing `f16_projection_body.inc`;
  there is no separate persistent copy of its arithmetic.
- Four scoped address hooks select the already qualified K32-dependent LDS
  permutation. Reversing those hooks and their local macro scope recovers every
  byte of the preceding body. The new kernel's entire GPU function and metadata
  match the R623 numerical instance. All 25 previous numerical functions and
  metadata and all 35 other complete model GPU images remain exact.
- `lie_qwen_ssm_lds_layout_plan` reuses the shared C17 span/shape owner and
  records `LIE_QWEN_F16_CONV_LDS_COLOUR`. Exact2048-row M16384/K2560,
  channels10240/taps4, original Q8 span, vector alignment and checked disjoint
  borrowed spans are required. Existing buffer/native paths handle unsupported
  shapes, tails and alternate tiles. Selected enqueue failure never retries.
- Production CMake enables the layout only for the qualified optimized gfx1151
  buffer profile. Other targets, unoptimized builds and isolated comparisons
  retain their original selection. The normal object has neither private SSM
  environment string. A diagnostic build retains OFF/ON comparison separately.
- Bench, server and captured bench link the same numerical archive, common C17
  owner and GPU fatbin. The old private model-entry wrapper is absent. All12
  public host functions of the buffer-control build remain exact; only the SSM
  variant entry changes in the normal build. Public argument frames, other11
  host functions, GPU arithmetic, precision, geometry and barriers are preserved.

## Executed checks

| Check | Actual result |
|---|---|
| Normal, buffer-control, diagnostic and fallback host entry; unset/0/1/invalid/empty overrides; ASan/UBSan | 55/55 CTests pass, including offset/layout and build eligibility tests |
| Production CMake source block and generated owner commands | 10 configurations checked; four invalid combinations rejected; unrelated source definitions unchanged |
| Reversible address composition | Pass, including missing/duplicate/changed-anchor rejection |
| Shared numerical qualifier, normal and sanitizer | 5/5 CTests pass; all26 GPU functions/full metadata exact after sharing the canonical definition |
| Previous coefficient/layout C17 clients, normal and sanitizer | 20/20 CTests pass |
| Normal/control/diagnostic HIP compilation; C17 archives; bench/server/captured links; masked preflights | Every actual command exits0 |

Local GPU visibility is masked; nice10 and at most two build jobs are used.
Peak observed CPU temperature is82.375C under the98C local limit. No model,
remote stage, GPU admission, installation, tuning or foreign cleanup occurs.
Inherited CLI build-info is not a new source identity; source/object/archive/
image/executable hashes and actual linker maps establish this build's identity.

## Remaining qualification

Verify the normal automatic path on the original model against saved R584,
using one bounded C1 AR PP2048/chunk2048/TG128 2K–8K ABBA comparison and separate
loaded-module/dispatch profiles. Both normal arms must ignore private overrides;
the candidate must actually execute the coloured kernel. Reuse the accepted
R623 full256K curve instead of repeating it unchanged. Retain all order strata,
samples, numerical/ID checks and contrary profile evidence.

Normal runtime acceptance and promotion remain open; MTP remains paused.
No new Terminal Bench task or quality result is included.

[Preparation receipt](../../../../../development/validation/qwen-ssm-lds-layout-normal-preparation-r627-2026-10-30.json).
[Actual command exits and shared-client build proof](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r627-ssm-lds-layout-normal-preparation/build-receipt.json).
[Exact test/build/thermal logs](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r627-ssm-lds-layout-normal-preparation/retained-artifacts.raw.json)
retain each original byte in the named base64 entry, including `ctest.log` and
the three complete `LastTest.log` files.
[Compatibility command exits](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r627-ssm-lds-layout-normal-preparation/compatibility-commands.json).
