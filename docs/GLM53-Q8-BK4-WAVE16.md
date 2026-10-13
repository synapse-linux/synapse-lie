<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 BK4 sixteen-wave prefill candidate

The selected GLM 16K trace spends 2.293 seconds in the two reached BK4
original-Q8_0/Q8_1 dense projection shapes. The current 128x128 tile uses
eight wave32 groups, with each wave owning two row subtiles and four token
subtiles. This opt-in candidate gives the same output tile
to sixteen waves in a four-row-wave by four-token-wave grid. Each wave owns
half as many output fragments; the overall output grid, original block
decoding, K-stage order and Q8_1 scales stay the same. This adapts Kyojin's
shape-specific wave ownership to the antirez GGUF representation, without
using its EXL3 weight format.

`LIE_GLM53_Q8_BK4_WAVE16=ON` selects the 512-thread tile only for the
existing exact BK4 prefill dispatch and its F16 KDA-output variant. One-token
AR decode retains its separate path. The option is OFF in the generic build
and in the named Kyojin candidate until an original-model comparison shows
a prefill gain. It cannot be combined with BK4 BN64 or the earlier eight-wave
WM2/WN4 experiment.

Both OFF/ON Release objects and complete `synapse-lie-bench` executables
compiled on `.155` with GPU visibility masked. Their SHA256 digests and
distinct build IDs are retained in the receipt.
The [gfx1151 codegen receipt](../config/glm53-q8-bk4-wave16-codegen-20261013-r1.json)
shows, for both F32 and F16 outputs, 203→162 VGPR per thread, unchanged
36,864-byte LDS per CTA, and zero reported spills/private bytes. Static WMMA
instructions per wave fall 64→32; there are twice as many waves, so this is
**not** a demonstrated reduction in total matrix work. The larger CTA may
reduce residency or increase scheduling cost. Compilation and these static
figures establish neither GPU launch feasibility nor performance or numerical
equivalence.
The extracted gfx1151 images have ten byte-identical common device functions;
only the two BK4 F32/F16 variants are replaced. Their declared maximum CTA
size changes from 256 to 512 threads.

Next: after the current Q2 `.157` window strongly closes, run a frozen original-Q2
16K C1/chunk2048/TG128/cache0/no-MTP ABBA pair with identical physical token
IDs. Compare PP and AR TG from canonical phase durations, preserve actual
command exits and independent hash review, and select the option for prefill
only if the pair improves PP. Treat output IDs as a diagnostic rather than a
performance veto. A positive 16K result still needs a separate 128K screen.
