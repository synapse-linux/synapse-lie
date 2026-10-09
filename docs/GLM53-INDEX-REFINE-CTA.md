<!-- SPDX-License-Identifier: MIT -->
# Exact eight-wave index refinement trial

The input-scaled WMMA index path recomputes about 16% of live 16K-shaped
scores in original F32 arithmetic. Its retained refinement kernel assigns
one 32-lane wave to each pool row and traverses all 32 index heads in series.
This trial tested whether the original scorer's eight-wave head tree would
reduce that work. Each candidate score received a 256-thread CTA; the
approximate score and the same input-scaled threshold still controlled which
rows were recomputed. The products, reduction tree, head order and final
score were unchanged. No DECODE or reactive path was changed.

The .155 fixture ran both refinement kernels from the **same snapshot of
approximate WMMA scores** with the same threshold. Each timing excludes the
device-to-device reset and uses five paired HIP event measurements. All live
F32 score bytes matched between the two kernels:

| Position / queries | Existing wave median | Eight-wave CTA median | Unequal live F32 scores |
|---|---:|---:|---:|
| 2044 / 9 | 0.053060 ms | 0.046969 ms | 0 / 2,562 |
| 14336 / 2048 | 29.079037 ms | 36.608151 ms | 0 / 7,863,808 |

The 16K-shaped component is **25.89% slower**. Distributing each score's
heads across more waves does not compensate for launching up to eight times
as many CTAs and skipping most of them at this sparsity. The smaller 2K
boundary improves, but that point is not the target for this optimization.
The candidate is rejected without another original-model run. Its patch and
tested binary remain archived; active source is restored to the prior
default-OFF index-bound checkpoint.

The .155 GPU child and runner exit 0; independent closure at 2026-10-09
06:21:30 UTC verifies retired owned processes/group, artifact hashes, empty
KFD and the original lease free. CPU peak was 73.25°C, under the 98°C guard.
Four start and four final peer messages were attempted, but MCP transport
failed; delivery is not claimed. No original GGUF, .157, foreign process or
service was touched.

- [Machine-readable decision](../config/glm53-index-refine-cta-trial.json),
  [reapplicable patch](../experiments/glm53-index-refine-cta.patch),
  [source archive](../evidence/glm53-index-refine-cta-source-r1/source.tar.gz)
- [Frozen plan](../config/glm53-index-refine-cta-paired-155-r1-plan.json),
  [raw paired output](../evidence/glm53-index-refine-cta-paired-155-r1/command.stdout),
  [independent closure](../evidence/glm53-index-refine-cta-paired-155-r1/strong-closure.json)
