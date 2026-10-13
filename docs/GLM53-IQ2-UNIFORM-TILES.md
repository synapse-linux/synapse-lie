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
both pass.

The matched `.157` original-weight 16K C1/chunk2048/TG128/cache-off/no-MTP
ABBA screen completed four requests and independent review with exit 0.
All 47 collected hashes verify. Prefill **fell 467.721→414.967 tok/s
(−11.279%)**; both candidate samples were slower than both controls.
Ordinary AR TG was **14.478→14.479 tok/s** with unchanged decode dispatch.
All four 128-token outputs matched as diagnostics. The option remains
**OFF**. The screen cannot separate the cost of padded WMMA work from the
larger register allocation without qualified dynamic counters, but it
decisively rejects this full-request configuration at 16K.

Strong closure SHA256 is
`5fe61c86ea3dc40a211ab9f9ff99a5d07d4731fe4a25a9e00b7775f5b5ab53a5`;
five-FD release SHA256 is
`4c4b0920fda1fb0ba353addef68d74ec5b8652c8f9be7bf085e2cfd457e4cfd7`.
The external check exited 0 with two empty owned-process scans, empty KFD,
free ports 8000/19880, unchanged model stat and five original locks
reacquired/released. No `.157` GLM job or future grant remains.

[Matched result](../config/glm53-iq2-uniform-tiles-core16k-157-20261013-r1-results.json),
[build and ISA receipt](../config/glm53-iq2-uniform-tiles-codegen-20261013-r1.json),
[current kernel costs](GLM53-CURRENT-PROFILE-20261013.md),
[pinned Kyojin `mpw2x` source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L1024).
