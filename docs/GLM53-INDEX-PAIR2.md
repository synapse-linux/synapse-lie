<!-- SPDX-License-Identifier: MIT -->
# Parallel paired-query Flash index trial

The original F32 index scorer accounts for about five seconds of the saved
original16K/TG128 GLM prefill trace. Kyojin's matrix indexer reuses pooled
keys across queries. A previous four-query scalar tile was 8.62% slower and
raised register use from 18 to 54 because it serialized the queries inside a
CTA. This trial instead assigned two independent eight-wave groups to two
queries in a 512-thread CTA. They shared one F16 pooled key, while preserving
the original F32 products, reduction tree, head order and score output.

The direct paired .155 GPU fixture compiled for gfx1151 and ran identical
synthetic inputs through both production kernel bodies. Five HIP event pairs
were taken per shape; all live F32 scores were compared bit for bit:

| Position / queries / pools | Original median | Pair2 median | Unequal live scores |
|---|---:|---:|---:|
| 2044 / 9 / 513 | 0.076184 ms | 0.088167 ms | 0 / 2,562 |
| 14336 / 2048 / 4096 | 101.676498 ms | 121.004410 ms | 0 / 7,863,808 |

The 16K-shaped scorer is **19.01% slower**. This rejects the candidate before
an original-model run; it is not a whole-request or quality result. Halving
CTA count and key loads did not overcome the larger CTA's scheduling cost.
The high-impact index direction remains the previously measured WMMA score
path, whose selective exact refinement needs a justified bound at the top-512
boundary. No reactive, decode or quantization path changed.

The GPU child and runner exited 0. Independent closure at 2026-10-09
06:01:18 UTC verified retired owned processes/group, artifact hashes, empty
KFD and the original lease free. CPU peak was 74.25°C, below the 98°C guard.
Four start and four final peer notices were attempted; the MCP endpoint
failed, so delivery is not claimed. No .157 or original model was used.

The active source was restored to the prior scalar scorer. The tested patch
and source archive remain [here](../experiments/glm53-index-pair2.patch) and
under `evidence/glm53-index-pair2-source-r1/`. The [frozen GPU plan](../config/glm53-index-pair2-paired-155-r1-plan.json),
[raw paired result](../evidence/glm53-index-pair2-paired-155-r1/command.stdout)
and [independent closure](../evidence/glm53-index-pair2-paired-155-r1/strong-closure.json)
preserve the actual run.
