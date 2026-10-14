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
LIE's original IQ2 representation. The matched original-model 16K
C1/chunk2048/TG128/cache0/no-MTP ABBA screen completed four requests and
independent review with exit 0. All 47 collected artifact hashes verify.
Whole-request PP was **467.032→466.174 tok/s (−0.184%)**. The 2.582 tok/s
spread between controls exceeds the 0.858 tok/s arm difference. Ordinary
AR TG was **15.095→15.098 tok/s** on an unchanged one-token path; that
movement is not a decode improvement. All four 128-token output sequences
matched, as a diagnostic rather than a performance gate.

The fewer static loads did not produce a measurable PP win. The option
remains OFF in the selected profile. Dynamic decoder latency and weight
transactions are still open, but another table-load removal at this shape
has weak evidence of useful headroom. Strong closure SHA256 is
`cd586decfd1e00d8445f38faa4214fd5ccb7e66df5429924cd7f2e1432a540c3`;
five-FD release SHA256 is
`59f4882e455e4b37002592d10f4291ad4a4163dd830e6ca2a2d9aedf2ff6690f`.
The external check exited 0 with two empty owned-process scans, empty KFD,
free ports 8000/19880, unchanged model stat and all five original locks
reacquired/released. No GLM `.157` job or future grant remains.
[Build proof](../config/glm53-iq2-arith-signs-codegen-20261013-r1.json),
[matched result](../config/glm53-iq2-arith-signs-core16k-157-20261013-r1-results.json).
