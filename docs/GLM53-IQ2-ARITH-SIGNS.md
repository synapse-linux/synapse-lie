<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 arithmetic sign masks

The selected original-antirez-Q2 16K profile spends 6.382 s per request in
paired IQ2_XXS gate/up prefill. Its compact loader reads a table mask for
each of four seven-bit sign codes in every weight group. The original IQ2
format defines the eighth sign by even parity. `LIE_GLM53_IQ2_ARITH_SIGNS`
generates the same eight byte sign bits from those seven bits using integer
arithmetic. The option is restricted to the selected paired BM128/BN128
prefill kernel; the original weight bytes and one-token decode path stay as
they are. It remains OFF in the named Kyojin composition until a matched
original-model result supports promotion.

An exhaustive CPU check compared all 128 generated masks, after the same
`0x80` bit selection used by the kernel, with the pinned GGUF sign table.
Two GPU-masked gfx1151 Release builds differ in this one option. The device
audit found exactly one changed kernel body and 16 unchanged other functions:

| Selected paired IQ2 kernel | Control | Arithmetic signs |
| --- | ---: | ---: |
| Static global loads | 44 | 40 |
| Static integer multiplies | 2 | 10 |
| Static bit-count instructions | 0 | 4 |
| WMMA instructions | 32 | 32 |
| VGPR / LDS bytes / private bytes | 143 / 42,240 / 0 | 143 / 42,240 / 0 |

The source follows Kyojin's arithmetic-decoder approach while preserving
LIE's original IQ2 representation. Fewer static loads alone do not establish
a runtime gain: the additional integer work may outweigh table-fetch latency.
Use the same physical 16K IDs, C1/chunk2048/TG128/cache0/no-MTP and the
existing `synapse-lie-bench` for an ABBA screen on `.157`. Evaluate PP and
ordinary AR TG separately; output IDs are diagnostic, not a performance veto.
The [build and proof receipt](../config/glm53-iq2-arith-signs-codegen-20261013-r1.json)
is CPU/GPU-masked evidence only.
