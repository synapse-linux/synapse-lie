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

The next screen compares the exact selected 467.560 PP / 14.480 AR TG
control binary against this one-option candidate using the same 16,384
physical IDs, C1, chunk2048, TG128, cache0 and no MTP. The option can be
promoted for prefill only if matched whole-request PP improves. AR TG is an
unchanged-path guard; output IDs and numerical differences are recorded as
diagnostics rather than used as performance vetoes. A useful 16K signal
would still need its own 128K curve check.

[Static build receipt](../config/glm53-iq2-act-xor-codegen-20261013-r1.json),
[current selected-profile costs](GLM53-CURRENT-PROFILE-20261013.md),
[pinned Kyojin activation layout](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L726).
