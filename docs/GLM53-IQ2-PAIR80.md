<!-- SPDX-License-Identifier: MIT -->
# GLM original-IQ2 paired 80-token tile

The saved original-format 16K/TG128 trace assigns 10.525 seconds of its
62.902-second prefill GPU kernel sum to 336 paired IQ2 gate/up calls. The
active 64-token tile makes one task for each expert bucket and each further
64 padded token rows. At the full 2,048-token/top-8 chunk, the C17 bound is
539 tasks per call; the original-model count probe observed a mean of 423.86
live tasks (366–458). The probe saved aggregate counts, not each expert's
assignment histogram, so it cannot give the actual task count for a new tile.

`LIE_GLM53_IQ2_PAIR80=ON` is a default-OFF, PREFILL-only experiment. The C17
planner uses an 80-token paired tile where it previously chose 64, computes
its exact worst-case capacity as 489 instead of 539, and passes the new tile
width to the existing GPU compactor. The HIP wrapper selects the matching
paired or separate IQ2 kernel. The 48-token Q2 down tile, encoded GGUF
weights, codebook/sign expansion, F16 WMMA and per-output K accumulation
order are unchanged. Decode-sized plans still select 16 or 48. Every padded
16-row token tile still gets its original WMMA work; fewer live tasks, if
the actual expert distribution permits, would avoid repeating weight decode
and stage barriers across those tasks. The task reduction and speed remain
unmeasured.

Offline gfx1151 compilation with GPU visibility masked gives:

| Paired IQ2 variant | VGPR/thread | LDS bytes | Private/spill bytes | Code bytes |
| --- | ---: | ---: | ---: | ---: |
| Active BN64 | 102 | 17,536 | 0 / 0 | 11,292 |
| BN80, original loader | 117 | 19,584 | 0 / 0 | 13,548 |
| BN96, static screen only | 125 | 21,632 | 0 / 0 | 15,484 |
| BN64, compact-prefetch import | 96 | 17,536 | 0 / 0 | 10,692 |
| BN80 plus compact-prefetch | 111 | 19,584 | 0 / 0 | 12,968 |

On gfx1151's 24-VGPR allocation granule, the original-loader BN64 and BN80
both occupy the 120-register class. BN96 reaches 144 and is not connected.
Composing BN80 with the separate compact-prefetch import moves from its
96-register BN64 class to 120, so that combination has an occupancy risk and
is not the first GPU comparison. BN80 also raises LDS and code size; a static
resource result is not a latency or model-quality result. The separate
projection fixture's BN80 body has 185 VGPR with no spill; the full-model
prefill uses the paired 117-VGPR body.

The connected default-OFF build, default-ON build and the focused C17
`glm53_mmq_routed_grid` and `glm53_compact_layout` tests exit 0. A build with
BN80 plus compact-prefetch also exits 0. The OFF build reproduces the exact
code bytes of all twelve original device functions in the fresh local control.
No GPU kernel, numerical fixture, original-model benchmark or remote build ran
in this screen. The new option must first pass the existing original-format
routed numerical fixture and exact-output comparison. Only then should a
same-host, same-ID 16K/TG128 component and complete PP/TG pair decide whether
fewer tasks beat the extra per-CTA work. The saved count probe cannot replace
that measurement.

[Static resource and command receipt](../evidence/glm53-iq2-pair80-local-r1/receipt.json),
[original-model count probe](GLM53-ROUTED-CAPACITY.md),
[same-binary 16K family timing](GLM53-PAIRED-STALLS.md),
[compact-prefetch import](GLM53-IQ2-COMPACT-PREFETCH.md).
