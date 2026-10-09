<!-- SPDX-License-Identifier: MIT -->
# GLM sparse PV reciprocal trial

Kyojin's [pinned second DSA pass](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L462)
normalizes a head's accumulated values by one final denominator. LIE's
original-format sparse-PV HIP kernel performed a full F32
division for each of four output fragments owned by a lane. This bounded
PREFILL-only trial computed one reciprocal per head and multiplied the four
fragments by it. The invalid-denominator branch still writes zero. Weight
format, selected keys, KDA state, decode and reactive scheduling were not
changed. Since multiplication by a rounded reciprocal is not identical to
F32 division, this is a numerical change.

The gfx1151 code object changes only `latent_pv`; query packing and QK are
byte-identical. The PV static body falls from 2212 to 1254 instructions,
including 64 to 16 full-division sequences. VGPR rises 136→137, LDS remains
26,112 bytes and neither version spills. These static counts motivated a
device test; they are not a throughput measurement.
[Exact code-object report](../evidence/glm53-pv-reciprocal-source-r1/static-analysis.json).

The existing .155 synthetic fixture passes four sparse cases, including the
128K operator frontier and a coupled 2048-token sparse state/selection case.
Its 150,136,532 checks include 600 independent FP64 samples with zero
threshold exceedances. State and selection are exact; the maximum difference
from the retained paired implementation is 5.6792e-6. This fixture does not
compare complete original-model logits or prove quality neutrality.

## Original antirez model, physical 16K/TG128

One new-only original-weight run uses exactly the saved physical IDs, eight
2048-token chunks, context capacity32768, C1 greedy TG128, cache0, no warmup
and the same installed ROCm profiler. The two vector-QK controls and the
immediate routed-capacity parent were not rebuilt or rerun.

| Measure | Saved vector r1 | Saved vector r2 | Capacity parent | Reciprocal candidate |
|---|---:|---:|---:|---:|
| Prefill seconds | 64.193 | 68.676 | 67.483 | 77.264 |
| Prefill tokens/s | 255.230 | 238.569 | 242.789 | 212.051 |
| Sparse PV sum, 2464 calls, seconds | 8.107 | 8.749 | 8.184 | 13.529 |
| Sparse PV median/call, ms | 3.223 | 3.277 | 3.254 | 3.246 |
| Largest PV call, seconds | 0.004 | 0.536 | 0.005 | 5.385 |
| Prefill GPU idle gap, seconds | 0.279 | 4.369 | 0.152 | 5.419 |
| Decode seconds, unchanged code | 17.710 | 29.683 | 15.079 | 21.952 |

Six of seven sparse chunks take 1.147–1.180s of PV work in the candidate,
similar to the parent's 1.148–1.198s. The 10K chunk instead takes 6.562s,
dominated by one 5.385s call. The trace does not establish why that call or
the separate idle gap occurred, nor does it show a steady per-call PV gain
despite the smaller static body. The first generated-ID difference from the
parent is at zero-based index19; both runs generate128 tokens and finish by
length. This rules out quality-neutral promotion. The slower whole request
cannot be cleanly attributed to the reciprocal because of the isolated PV
stall and unrelated scheduling variation.

**Decision:** reject the active candidate. The reapplicable
[patch](../experiments/glm53-pv-reciprocal.patch), exact tested executable at
`run/glm53-pv-reciprocal-r1/candidate/synapse-lie-bench` (SHA256
`42c814a2cfe54bdaa958d9c2efbea6ac1e3849cad619af5da3d0bbb1c8223061`),
source archive and raw trace remain local. The active source and rebuilt
benchmark equal the routed-capacity parent byte for byte (binary SHA256
`a302c3f54ec1795a5535c96d7dcc32f44955d25c6f9ad8c936870fe8af5ab1f1`).
A later PV optimization needs a measured steady-state reduction without
changing the original division order, or an independent model-quality gate
for any numerical alternative.

Both .155 scopes exit child/runner0 and pass independent strong closure at
00:52:28 and 00:55:26 UTC on 2026-10-09. The model's six stat fields remain
unchanged, all owned processes retire, KFD is empty and the original lease
is free. CPU peaks are78.75 and95.125°C, under the98°C CPU guard. Start/final
peer notices were attempted but MCP transport failed; delivery is not claimed.
No .157 GPU, foreign service/process action or cleanup occurred.

- [Synthetic plan](../config/glm53-pv-reciprocal-functional-155-r1-plan.json), [output](../evidence/glm53-pv-reciprocal-functional-155-r1/command.stdout) and [closure](../evidence/glm53-pv-reciprocal-functional-155-r1/strong-closure.json)
- [Model plan](../config/glm53-pv-reciprocal-model16k-155-r1-plan.json), [attribution](../config/glm53-pv-reciprocal-model16k-attribution.json) and [closure](../evidence/glm53-pv-reciprocal-model16k-155-r1/strong-closure.json)
