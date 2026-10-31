<!-- SPDX-License-Identifier: MIT -->
# R676: make both compared IQ2 modules resident

The actual host-only bridge now queries native wide128 and the exact R671/R673
candidate in both arms. It launches neither kernel,adds no allocation or wait,
and propagates failure from either query. The C17 selector/borrowed-buffer
owner,canonical executor,scope and all numerical objects are unchanged.
All38GPU images and the full HIP fatbin remain byte-identical to R674.
Only the host residency member changes in the private model archive.

All three clients actually relink and pass GPU-masked preflights. A CPU
interceptor invokes the real compiled bridge,checks two distinct kernel-symbol
addresses and both failing API positions,then checks recovery. It calls no
numerical kernel or real GPU API. The same executable linked to the actual old
single-module bridge aborts as expected;this is an executed negative control,
not a description of a hypothetical test. Existing three C17/sanitizer/recipe
checks are reused unchanged. An initial CPU-interceptor link omitted the actual
C17 core-owner archive;its exit1 is preserved and the corrected link/tests pass.
Successful clients were retained rather than relinked again. No numerical
object was recompiled;original weights and arithmetic are unchanged.

These are CPU/build results. R675's failure is preserved and the loaded-image
fix still needs a fresh actual-model PP2048/TG128 C1 AR qualification. No model
speedup or normal default is claimed. NormalR654 selected,MTPpaused.

[Original failed model attempt and closure](IQ2-HEADER-REUSE-MODEL8K-R675-FAILURE.md).

[R677 actual original-model follow-up](IQ2-HEADER-REUSE-MODEL8K-R677.md) closes the model-launch and2K..8K PP/TG test gate. All147hashes/replay/retirement pass;the small mean PP rise has opposite AB/BA signs,so normal admission is not established. Earlier checkpoint-time pending fields remain historical.
