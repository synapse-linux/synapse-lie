<!-- SPDX-License-Identifier: MIT -->
# GLM prefill chunk and mHC transfer audit

This is a source audit of the independently pinned Kyojin tree at
`9b43d671640f`, not an original-model measurement. The 2026-10-10 follow-up
fetched the missing GLM caller and native MoE kernel from the same official
pin, verified their Git blob IDs, and corrects the original chunk conclusion.

Kyojin documents `EXL3_PREFILL_BIG_CHUNK=4096` as an outer prefill policy that
preserves tail checkpoints. The previously inspected `2..2048` eligibility
belongs to the legacy Qwen path in `block_sparse_mlp_routing.py`, not the GLM
WMMA path. `block_sparse_mlp.py` selects `exl3_moe_prefill_wmma` from 32 rows
without that maximum. Its workspace and native binding accept the complete
assignment count; requests above the 4096 alignment chunk use per-subchunk
expert padding. Thus the pinned GLM path can submit 4096 rows to the native
grouped kernel. The earlier inference from the legacy limit was incorrect.
The native default uses 128 token rows, two output tiles per wave and a
prefetched, double-buffered activation tile with one block barrier per K
iteration. These mechanisms can be adapted to original IQ2 bytes without
importing EXL3 quantization. [Source receipt and pipeline port](GLM53-IQ2-WAVE-PIPELINE.md).
In LIE, `session.c` allocates at most 2048 rows, `prefill.inc` splits the
suffix at that exact plan limit, and the batch, routed, MMQ, index, latent,
MHA and KDA planners reject larger rows. Changing only the API-side chunk
size would therefore leave the same two 2048-row layer graphs. The final
vocabulary projection is already guarded by `last` and runs once per
request, so this superficial change would not eliminate an intermediate
vocabulary projection. A native 4096-row import requires a separate bounded
plan for every operator and state checkpoint, including memory fit and causal
DSA/KDA correctness. It is not part of the current source import.

Kyojin's `EXL3_PF_HC_FUSE` joins a residual apply with the *next* mHC
mix/normalization at rows above 256 when its one-chunk condition holds.
Its implementation directly reads a contiguous F16/F32 mixer matrix inside
that fused kernel; Kyojin reports about 1.6% on its own 16K prefill. LIE's
original antirez graph instead writes the mHC expand result, applies an
F32 RMS kernel, runs a separate original BF16 projection, then performs the
20-pass split/collapse and a 4096-wide RMS. Copying Kyojin's fused kernel
would change the weight reader and reduction association. A LIE-specific
expand-plus-RMS fusion could be explored after the current gate, but it
would need a new numerical proof and could only remove work within the
3.061-second mHC/normalization family of the saved 62.902-second 16K kernel
trace. No GLM speed or bitwise-equivalence claim follows from Kyojin's number.

The current [canonical 16K comparison](GLM53-MATRIX-IQ2-REOPENED.md) uses
the saved DPP/cap256 parent and the new matrix/IQ2 candidates on `.155`.
The 4096-row and mHC-fusion ideas are outside those measured binaries.
Neither idea changes the canonical input IDs or 2048-token chunks.

Sources: [Kyojin prefill defaults](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/README.strix-halo.md),
[Kyojin GLM grouped dispatch](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/block_sparse_mlp.py#L1701),
[Kyojin native MoE kernel](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu),
[Kyojin fused mHC body](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/hc_mix.cu),
[LIE batch planner](../src/models/glm53/batch_layout.c),
[LIE prefill graph](../src/models/glm53/prefill.inc),
[LIE mHC body](../src/models/glm53/hc_batch.hip.inc).
