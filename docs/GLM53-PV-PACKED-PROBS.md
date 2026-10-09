<!-- SPDX-License-Identifier: MIT -->
# GLM sparse-PV paired probability stores

`LIE_GLM53_PV_PACKED_PROBS` is a default-OFF source import in the original
antirez GLM5.3-Flash sparse PREFILL path. The existing two-pass QK/PV graph
matches the pinned Kyojin matrix-tile structure. This first-party HIP variant
groups two adjacent score columns in one lane and writes their two F16
probabilities with one aligned 32-bit LDS store. It keeps the original QK
scores, F32 maximum and denominator, exponential inputs, F16 rounding mode,
WMMA fragment layout and accumulation order. The separate experimental
`LIE_GLM53_PV_SUM_IN_PV` mode is mutually exclusive.

The old mapping evaluates 512 `(head,key)` pairs across two 256-thread
iterations. The new mapping evaluates exactly the same 512 pairs in one
iteration, two adjacent keys per lane. Every paired LDS address is aligned
to four bytes because the probability row has 24 halves and the first key is
even. This is a mapping and storage proof, not numerical or model evidence.
The opt-in change adds no allocation, persistent state, model conversion,
public ABI, C17 graph, scheduling or decode change.

An offline gfx1151 control/candidate build succeeded with GPU visibility
masked and no model opened. The QK device body is byte-identical. The PV
body shrinks from 12,192 to 12,060 bytes; its static LDS store instructions
change from five `ds_store_b16` plus four `ds_store_b16_d16_hi` to four of each
plus one `ds_store_b32`. PV remains at 136 VGPR, 26,112 LDS bytes and zero
private bytes. This removes one static half-store and changes the score
gather layout; it does **not** establish a throughput or quality gain.

No GPU numerical fixture or integration test was run at the initial
source-import stage. The later grouped `lossless-imports` binary includes this
change and the compact-IQ2 import. Its `.155` original-model witness matches
all 129 F32 frontiers and 128 output IDs byte for byte; one same-window `.157`
16K C1 sample improves complete prefill 269.832→272.096 tokens/s (+0.839%)
for **both imports together**. There is no standalone packed-store arm or
`.157` per-kernel trace, so this is not an isolated store improvement. The
separate `lossless-head64` arm changes only `latent_pv` beyond these imports
and reaches 284.971 tokens/s (+4.732% versus `lossless-imports`) in the same
ordered window. Both options remain default OFF pending broader quality and
long-context qualification. The saved Kyojin source pin and two-pass PV
transfer boundary are in [the source review](GLM53-KYOJIN-AUDIT.md).

[Local commands, code objects and static audit](../evidence/glm53-pv-packed-probs-local-r1/static-audit.json),
[source import manifest](../config/glm53-pv-packed-probs-import.json),
[grouped-result reconciliation](../evidence/glm53-lossless-import-outcome-reconciliation-r1.json).
