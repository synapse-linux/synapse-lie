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

Per the current source-import phase, no GPU numerical fixture or integration
test was run. At the final grouped gate, compare the existing sparse-PV
operator fixture and full-F32 original-weight witness, then one paired
canonical 16K PP/TG run on fixed physical IDs. A slower or numerically
divergent result leaves the option OFF. The saved Kyojin source pin and its
two-pass PV transfer boundary are in [the source review](GLM53-KYOJIN-AUDIT.md).

[Local commands, code objects and static audit](../evidence/glm53-pv-packed-probs-local-r1/static-audit.json),
[source import manifest](../config/glm53-pv-packed-probs-import.json).
