<!-- SPDX-License-Identifier: MIT -->
# Four-wave sparse PV trial for original GLM Q2

The selected original-format prefill PV has 64 heads per CTA, 16 waves and two
256-column output splits. This arrangement shares each gathered latent-value
fragment across all 64 heads; the earlier 64-head screen improved matched
16K prefill by 9.05% against its own older parent. The selected trace still
spends 3.943 s/request in sparse PV. Kyojin's pinned default two-pass sparse
PV uses 32 heads and four warps with a 16-key tile. Its EXL3 cache and output
format are different, so the geometry is a source idea, not a portable kernel.
[Pinned Kyojin sparse-attention source](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py).

`LIE_GLM53_PV_4WAVE_SPLIT4` adapts the four-wave CTA to LIE's original F16
latent and F32 scores/output while retaining 64-head value sharing. It divides
the 512 output columns into four 128-column CTAs. Each CTA loads only its own
latent columns; the packed-probability producer iterates over all four groups
of 16 heads because 128 threads cannot cover 64 heads in one pass. The
selected QK/statistics pass, key order and one-token decode dispatch stay
unchanged. This switch is opt-in, prefill-only and mutually exclusive with
the selected two-way output split.

The local `.155` GPU-masked Release pair compiles. The
[gfx1151 code-object audit](../config/glm53-pv-4wave-codegen-20261013-r1.json)
binds both binaries and shows PV LDS **30,720→18,432 bytes/CTA**, VGPR
**93→151/thread**, and zero spills/private segment in both arms. QK and
query-narrowing device function hashes are identical. These register and
static-code numbers do not establish occupancy or speed. The candidate is
ready for an isolated original-Q2 16K `synapse-lie-bench` ABBA comparison on
`.157` after the current Q2 window closes. The output token IDs and
numerical difference will be recorded as diagnostics, not used as a
performance veto; PP and ordinary AR TG are judged separately.

The retained **467.560 PP / 14.480 AR TG** 16K control remains the historical
milestone. A fresh matched control is required to attribute this new option;
it does not redefine that milestone. Long-context selection is pending.
