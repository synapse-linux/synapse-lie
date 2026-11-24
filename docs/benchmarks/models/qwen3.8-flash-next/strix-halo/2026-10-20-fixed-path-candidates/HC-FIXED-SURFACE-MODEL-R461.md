<!-- SPDX-License-Identifier: MIT -->
# R461 shared HC fixed-entry model preparation

The R456 numerically qualified HC fixed entry and R460 warmed complete-operator
benefit now have an actual shared model caller. This is CPU build/link/source
qualification, not an original-model GPU launch or throughput result.

One exact source-recipe edit changes only the enqueue inside HcMixPrepared.
The original C17 ordinary2048-row/type/staging gate, PrepareHalfInput/cache,
borrowed F32/half outputs, observer, error handling and two actual attention/FFN
session call sites remain unchanged. No new per-token environment lookup or
separate benchmark/server implementation: the private switch is cached on first
use in each process. Decode, MTP/speculation, other shapes/targets and the
normal build retain their native routes. An accepted enqueue error is never
retried through another kernel.

The private build option is LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC;
the per-process comparison is LIE_DIAG_HC_DOWN_FIXED_SURFACE=0/1. Both default
off; neither is a permanent product performance switch or GPU admission. One
CMake/source owner supplies the common model archive. Six unsupported or
conflicting configurations are rejected. The normal composed executor/header
are byte-identical to the actual selected R420 parent; reversing that one
recipe edit restores every byte of the candidate source.

The model archive changes only executor.cpp.o and adds the existing qualified
hc_down_fixed_surface.hip.o. The C17 archive changes only qwen_hc.c.o to supply
the previously qualified fixed-shape plan. Removing that single helper from
its canonical source reproduces the old selected source exactly. All35native
GPU images remain byte-identical; the36th is the actual R460-qualified private
image. Zero numerical GPU compiles or algorithm/format/precision changes.

Bench, server and captured bench link the same model/C17 archives and the same
complete HIP image set. Actual executor ELF relocations and linked disassembly
in all three binaries reach the native HC enqueue, private HC enqueue and C17
phase/shape eligibility. The shared variant parser is static-inline C17; guard
acquire/release and getenv are present for its per-process initialization.
These are static host call-chain witnesses; model device launches remain open.

Focused C17 contracts cover every row96..8192, exact2048eligibility, nulls,
span/alignment/alias/overflow errors and no plan mutation on refusal. Normal
and ASan/UBSan/LSan binaries and two actual CTests pass. Full pinned-source
composition and its six refused scopes pass without an optional-source skip.
CPU peak91C for source composition,69.125C for model build and44.375C for CTest,
all below98C with GPU visibility masked. Initial checker assumptions and their
corrections are retained; no numerical gate or sanitizer is weakened.

| Executable | SHA256 |
|---|---|
| bench | `46e780d55126b3d18ff3bf0a25776d656e6b589794c35233e0ae7f4ce73bc5de` |
| server | `6f6c5d8ba09409c93e3d732dc6a352fadaaa5d29445a0616e6e6249aca37eb79` |
| captured | `843abbefbb39923191f4a6e6a08f2b66e20883b9bfbcd2bda5c5452974389b8b` |

Remaining: freeze one canonical original-model PP2048/chunk2048/TG128 C1 AR
comparison through256K, retaining identical physical IDs/capacity/cache/process
policy, same-binary OFF/ON arms, warmups/ABBA and all samples. Separate diagnostic
traces must prove the reached HC variant, other dispatch geometry and actual
loaded modules; full unprofiled walks determine model PP and AR guards. Keep
MTP paused and R420 selected until net benefit is qualified. No HTTP, task-quality,
new throughput, GPU admission or future grant is claimed here.

[Build and call-chain receipt](../../../../../development/validation/qwen-hc-fixed-surface-model-preparation-2026-10-27.json).
