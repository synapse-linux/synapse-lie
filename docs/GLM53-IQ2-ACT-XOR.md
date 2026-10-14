<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 activation LDS XOR layout

The current selected original-antirez-Q2 16K profile spends **6.382 s** of
instrumented GPU time in the paired IQ2_XXS gate/up prefill family. Its
BM128/BN128 `RoutedF16GEMMKernel` already has wave-private weight staging,
two activation banks and direct LDS fragment reads. The remaining layout
difference from Kyojin's pinned `mpw2` is the activation stage: LIE uses a
`BN+1` stride between each 16-byte K fragment, while Kyojin uses an
unpadded, XOR-swizzled fragment position.

`LIE_GLM53_IQ2_ACT_XOR` adapts this exact layout idea to the original
IQ2_XXS reader. For token row `t` and one of eight 16-byte stage fragments
`sub`, it stores and reads at
`(sub ^ ((t >> 1) & 3)) * BN + t`. This is a bijection for every token row;
the CPU address check covers 16- and 128-token tiles. The switch is confined
to paired IQ2 BM128/BN128 batched prefill. Stored GGUF weights, scales,
codebook, WMMA order, expert routing, Q2 down and one-token decode retain
their existing paths. The option defaults OFF, including in the named
Kyojin composition until an isolated performance screen demonstrates a gain.

The GPU-masked Release build changes the opcode/resource signature of **one
of 17** routed device symbols, the selected IQ2 BM128/BN128 specialization.
Two other IQ2 function bodies have relocation-byte changes with identical
opcode sequences and resources. The selected kernel changes from 143 to
146 VGPR and 42,240 to 41,984 LDS bytes, with no private segment or
reported spills; static global loads (44), LDS loads (102) and WMMA (32)
are unchanged. This cannot establish whether bank conflicts fall, or whether
the complete original-model request gets faster.

The matched `.157` original-weight ABBA screen used the same 16,384 physical
IDs, C1, chunk2048, TG128, cache0 and no MTP. Its four model commands and
independent review exited 0; all 47 collected hashes verify. Whole-request
prefill fell **468.093→453.039 tok/s (−3.216%)**. Both XOR samples were
slower than both controls. One-token AR TG was **14.479→14.475 tok/s** with
unchanged decode dispatch. All four 128-token output sequences matched;
quality was a diagnostic, not a veto. The XOR option stays **OFF**. The
swizzle's lower LDS allocation did not yield a complete-request gain; this
screen does not attribute the loss to bank conflicts or registers without
qualified dynamic counters.

Strong closure SHA256 is
`2806fc14c933661abbbb8549404afc0038c39410f8d08afae6556c0cf4730d89`;
five-FD release SHA256 is
`170fbf7fb832f08bc11c6718a48bc50f88ba98120a8c457ef96a5e6789121758`.
The independent external check exited 0 with two empty owned-process scans,
empty KFD, free ports 8000/19880, unchanged model stat and all five
original locks reacquired/released. No `.157` GLM job or future grant remains.

[Matched result](../config/glm53-iq2-act-xor-core16k-157-20261013-r1-results.json),
[static build receipt](../config/glm53-iq2-act-xor-codegen-20261013-r1.json),
[current selected-profile costs](GLM53-CURRENT-PROFILE-20261013.md),
[pinned Kyojin activation layout](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L726).
