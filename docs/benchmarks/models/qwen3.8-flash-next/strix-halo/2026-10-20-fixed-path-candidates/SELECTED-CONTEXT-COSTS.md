<!-- SPDX-License-Identifier: MIT -->
# Selected R406 context costs — R417

CPU-only re-attribution of the three closed, hash-verified R407 candidate
profiles. These contain the selected normal R406 binary. The independent
R415/R416 HC candidate is excluded. No new model or GPU job is started.

All 243,189 dispatches, 140 prefill chunks and three diagnostic decode
steps are classified. All frozen launch/count and phase interval totals
reproduce exactly. Fourteen malformed-input controls and an independent
interval/phase-boundary oracle pass under the 98 C local CPU guard.

## One 2048-token chunk at each context

The following rows come from one continuous 256K diagnostic prefill.
They are not unprofiled corpus-walk throughput samples or repetitions.
Queries and their selected masks change with the physical context.

| Context | HC ms | Q8 SSM ms | Routed/preparation ms | WMMA ms | Indexer score+mark ms | All kernels ms |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 310.233 | 154.826 | 378.706 | 44.282 | 0.000 | 1227.026 |
| 8192 | 310.097 | 154.440 | 380.109 | 127.860 | 15.193 | 1328.950 |
| 16384 | 312.260 | 158.031 | 374.413 | 163.548 | 20.857 | 1372.615 |
| 32768 | 310.214 | 158.396 | 375.679 | 185.995 | 31.171 | 1405.520 |
| 65536 | 315.157 | 164.998 | 388.127 | 209.418 | 57.471 | 1491.259 |
| 131072 | 315.789 | 165.505 | 389.012 | 232.163 | 113.106 | 1573.773 |
| 196608 | 317.338 | 165.941 | 390.528 | 232.908 | 168.747 | 1633.874 |
| 262144 | 315.551 | 165.926 | 391.989 | 232.814 | 232.948 | 1697.866 |

From 128K to 256K, score+mark increases from 113.106 to 232.948 ms. This is
96.575% of the observed kernel-sum increase in this diagnostic.
WMMA changes from 232.163 to 232.814 ms. The longer-context slope therefore
belongs primarily to indexer work in this saved run; this is not proof
of the same causal percentage in every unprofiled request.

The final 256K chunk has 48 carry-score calls taking 152.738 ms and 48 native
mark calls taking 80.211 ms. Both remain the selected qualified functions.
R407 already enabled the two-query float-carry scorer at 8K..256K;
this is remaining work in that path, not a generic fallback after 8K.

## Complete signed interval reconciliation

| From/to context | Kernel delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Residual ns |
|---|---:|---:|---:|---:|---:|
| 8192 / 262144 | +368.915734 | +0.000000 | -1.740479 | +367.175255 | 0 |
| 131072 / 262144 | +124.092365 | +0.000000 | -8.135039 | +115.957326 | 0 |

Every signed family term, including decreases, is retained in the receipt.
Kernel delta minus overlap delta plus gap delta equals span delta.
Initial GPU work remains separate: 79.725/79.684/80.139 ms in the three
profiles. Inter-chunk gaps are retained separately from chunk interiors.

## Ordinary decode remains separate

| Profile context | Q8 dense ms/share | HC ms/share | Routed ms/share | All kernels ms | Span ms |
|---:|---:|---:|---:|---:|---:|
| 8192 | 14.157 / 41.17% | 7.060 / 20.53% | 4.777 / 13.89% | 34.389 | 43.481 |
| 16384 | 14.163 / 41.05% | 7.057 / 20.45% | 4.822 / 13.98% | 34.500 | 53.767 |
| 262144 | 14.224 / 37.95% | 7.084 / 18.90% | 4.795 / 12.79% | 37.477 | 56.821 |

Three independent once-per-layer counts establish exactly one decode step
per trace. These instrumented cold steps do not establish steady-state
TG128 host scheduling overhead or an AR speedup. Q8 dense remains the
largest decode family; a prefill indexer change must not enter decode.

## Indexer storage and source-work budget

Each reached call has 512 F32 queries with 4 heads of 128 values, pooled
F16 keys, F32 scores and exact integer masks. The shared score scratch
occupies 134,348,800 bytes. Each panel uses a 4,198,400-byte mask view
within the full 16,793,600-byte chunk mask. The model geometry has
48 layers and an attention interval of 4. Its 12 sparse layers issue
four panels each, matching all 48 observed scorer calls per 2048-token chunk.
The budget below enumerates each causal row, including the different
complete-key counts inside each pair. It is source logical work, not
physical DRAM traffic or a claim that every request misses cache.

| Context | Live key bytes/layer | Score-write bytes/chunk | FMA terms/chunk | Pair key-request bytes | Proposed four-query key-request bytes |
|---:|---:|---:|---:|---:|---:|
| 8192 | 524288 | 176136192 | 22545432576 | 5637144576 | 2819358720 |
| 131072 | 8388608 | 3196035072 | 409092489216 | 102273908736 | 51137740800 |
| 262144 | 16777216 | 6417260544 | 821409349632 | 205353123840 | 102677348352 |

## Next existing P07 boundary

Audit wider adjacent-query key reuse over the same F32 scorer before
changing selection. The current scorer retains 128 exactly widened F16
key values and reuses them across two sequential queries. Four queries
could halve repeated key-load requests and score CTAs for full 512-row
panels; the F32 query values, ordered FMA/reduction tree, causal checks
and exact native rank/mark must stay unchanged. Score writes and useful
FMAs do not disappear. Longer code/lifetimes and fewer CTAs can regress
execution, so this is a hypothesis, not an accepted kernel or speed claim.

Keep one shared arithmetic body, distinct private entries, native and
current two-query controls, full score/mask comparisons, odd/tail/empty
and tie cases, changed-input graphs, complete score+mark timings and
actual model launch evidence. Do not change the still-running R416
source pins, its binaries or frozen qualification inputs.

No new quantization or F32 narrowing is proposed. No physical DRAM
traffic or bandwidth ceiling is measured, and no family or 2300 PP / 37 AR
completion is claimed. MTP remains paused. Current selected R406 rates
remain the separately qualified R407 throughput result.

[All classified stages](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r417-selected-context-costs/STAGES.csv)
[All symbols and geometries](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r417-selected-context-costs/KERNELS.csv)
[All phase totals](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r417-selected-context-costs/PHASES.csv)
