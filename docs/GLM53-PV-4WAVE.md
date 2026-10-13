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
static-code numbers do not establish occupancy or speed. The `.157`
original-Q2 physical-16K C1/chunk2048/TG128/cache-off/no-MTP
`synapse-lie-bench` ABBA completed two requests per arm. The independent
review reports **468.030→481.909 PP tok/s (+2.965%)**: the candidate's
482.207 and 481.611 tok/s both exceed the controls' 469.201 and 466.864.
Ordinary AR TG is **15.104→15.108 tok/s**, consistent with unchanged decode
dispatch. All four 128-token output-ID sequences match as a diagnostic, not
an exhaustive quality claim. All 47 collection hashes match locally. Strong
closure SHA256 is `b40a533abfd1b266ef7b3df44b2fba5a44de8330c89b4eb08c96df0f45669a57`;
five-FD release SHA256 is `6ae51534c317cf50accecdffcd4fda5ac6991dd95942b3f707ff42e1d325b9af`.
The external check reacquired/released all five locks and found no owned
processes, KFD clients or listeners on ports 8000/19880. The explicit
`KyojinCandidate.cmake` profile now selects the four-wave variant for
prefill and turns the two-split variant off; the generic default remains OFF.
[Matched result](../config/glm53-pv-4wave-core16k-157-20261013-r1-results.json).

The retained **467.560 PP / 14.480 AR TG** 16K control remains the historical
milestone. The fresh matched control for this option is 468.030 PP tok/s;
it does not redefine that milestone. Composed and long-context selection are
pending.
