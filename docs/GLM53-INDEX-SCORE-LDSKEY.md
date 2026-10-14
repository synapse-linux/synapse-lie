<!-- SPDX-License-Identifier: MIT -->
# GLM matrix index scorer: LDS key-tile screen

The saved original-model 256K trace assigns 86.098 GPU seconds to the
matrix DSA index scorer. Its existing 16-query × 16-key tile holds the
128-element F16 key fragments across the 32-head loop, with 247 VGPR per
lane and no private spill. An opt-in source experiment copied each tile
into 4 KiB of LDS once per CTA, then read it inside that loop. It retained
the original WMMA order, two-term packed F32 query, F32 head sum and output
format; it did not change C17 graph or state.

The candidate and existing scorer compiled together in a masked gfx1151
`Release` fixture. Static code-object inspection found:

| Scorer | VGPR/lane | LDS/CTA | Private bytes | Static instructions |
| --- | ---: | ---: | ---: | ---: |
| Existing register key | 247 | 0 | 0 | 661 |
| Experimental LDS key | **254** | 4,096 | 0 | 836 |

Thus this version **increases** register pressure and instruction count
while consuming LDS. It offers no credible occupancy mechanism for the
intended speedup, so no GPU component or original-model run was launched.
The static instruction count is not a dynamic count; the build alone says
nothing about elapsed time or numerical equality. The source was restored
to the measured scorer and the
[reapplicable patch](../experiments/glm53-index-score-ldskey.patch) passes
`git apply --check`.
The first local build exited 1 because the new static kernel had no fixture
reference under `-Werror`; the corrected fixture build and ISA inspection
exited 0. No .157 or .155 GPU was used for this screen.

This rules out only this straightforward key-to-LDS layout. The original
scorer also repeats packed query fragments across key tiles; a future
candidate needs to reduce that traffic **without** holding a second full
tile in the already 247-VGPR body, and should pass an ISA resource screen
before any GPU or model measurement.

[ISA resources and hashes](../evidence/glm53-index-score-ldskey-static-r1/isa.json),
[build exits](../evidence/glm53-index-score-ldskey-static-r1/build-receipt.json),
[query traffic audit](GLM53-INDEX-WMMA-BOUND.md),
[256K original-model profile](GLM53-256K-PROFILE.md).
