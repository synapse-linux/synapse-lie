<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 uniform token-tile screen

Kyojin's `mpw2x` specializes the block-uniform number of live 16-token row
groups. LIE's selected paired original-IQ2 BM128/BN128 prefill kernel instead
checks the expert tail inside every K stage. The selected family costs
**6.382 GPU seconds per 16K request** in the current profile, so a change
there is worth an isolated full-request measurement.

The first source translation cloned a full and a partial WMMA chain. It
compiled, but increased selected-kernel VGPR **143→255** and static WMMA
instructions **32→60**. That form was discarded before model execution:
the duplicate instruction stream defeated the source mechanism it was meant
to transfer. Its failed configure attempt and successful GPU-masked build
logs remain under `evidence/glm53-iq2-full-tile-local-20261013/`.

The revised opt-in `LIE_GLM53_IQ2_UNIFORM_TILES` instead writes zero F16
activation fragments for short expert buckets and runs the same eight-tile
WMMA chain on every K stage. Emission still skips every padded output row.
The original IQ2_XXS weights, codebook, scales, expert routing, Q2 down and
one-token decode remain unchanged. This exchanges repeated block-uniform
tail checks for extra work on the last short bucket; whether it helps
depends on the actual bucket distribution. The switch defaults **OFF** and
the named Kyojin composition forces it OFF.

GPU-masked Release control/candidate binaries compile on localhost `.155`.
The selected paired-IQ2 kernel keeps 32 static WMMA instructions and
42,240 LDS bytes, with **143→189 VGPR** and no private scratch or spills.
Only that kernel's opcode/resource signature changes among 17 device
functions; two other IQ2 bodies differ only in relocation bytes. The new
control's selected device body is byte-identical to the earlier 467.560 PP
control. Focused `glm53_batch_graph` and `glm53_executor_contract` CTests
both pass. Static resource counts do not establish a throughput gain; a
matched original-Q2 request is needed before promotion.

[Build and ISA receipt](../config/glm53-iq2-uniform-tiles-codegen-20261013-r1.json),
[current kernel costs](GLM53-CURRENT-PROFILE-20261013.md),
[pinned Kyojin `mpw2x` source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L1024).
