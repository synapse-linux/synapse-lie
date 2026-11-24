<!-- SPDX-License-Identifier: MIT -->
# R647 current full-profile cost intake

This is attribution of the two completed original-model 256K diagnostic
profiles. Means span all128prefill chunks, not an isolated256K frontier.
Unprofiled warmups/ABBA and final closure remain a separate acceptance gate.
No new model request, GPU work, numerical object or default change.

| Family | Native ms/chunk2048 | Native share | Panel ms/chunk2048 |
|---|---:|---:|---:|
| routed experts and preparation | 373.650568 | 25.095065% | 385.987420 |
| attention and indexer | 313.210650 | 21.035808% | 324.764961 |
| dense Q8/F16 matrix projection | 307.212265 | 20.632945% | 318.501687 |
| HC projection and mixing | 306.498223 | 20.584989% | 307.965478 |
| GDN and PLE recurrent state | 121.675599 | 8.171959% | 124.733941 |
| Q8 and small dense projection | 49.899049 | 3.351313% | 52.207695 |
| normalization | 5.233555 | 0.351495% | 5.236256 |
| Q8 activation quantization | 5.070308 | 0.340531% | 5.057216 |
| expert router | 3.129190 | 0.210162% | 3.198075 |
| activation and casts | 1.354954 | 0.091001% | 1.361136 |
| expert counts and combine | 0.811546 | 0.054505% | 0.815438 |
| runtime buffer operations | 0.620241 | 0.041657% | 0.455888 |
| embedding | 0.574279 | 0.038570% | 0.571946 |

## Largest reached native kernels

| Kernel | ms/chunk2048 | Share | Calls/chunk |
|---|---:|---:|---:|
| WmmaCausalAttentionKernel | 166.180005 | 11.160957% | 9.000000 |
| DenseF16SsmLdsColourKernel | 152.456616 | 10.239269% | 36.000000 |
| RoutedQ2HalfStorageKernel | 143.606657 | 9.644889% | 48.000000 |
| RoutedIq2DirectCommitKernel | 133.234535 | 8.948278% | 46.500000 |
| HcDownFixedSurfaceKernel | 88.099523 | 5.916927% | 96.000000 |
| GdnRowSplitKernel | 82.217115 | 5.521854% | 36.000000 |
| RoutedIq2FixedBoundsKernel | 77.980678 | 5.237327% | 48.000000 |
| HcMoeHalfIssueFenceKernel | 72.711727 | 4.883454% | 46.000000 |
| DenseF16GEMMKernel | 70.490637 | 4.734282% | 36.000000 |
| IndexerQueryFloatCarry4Score | 70.064482 | 4.705661% | 46.875000 |
| HcQ8NormViewRegisterEvenProducer | 54.867407 | 3.684997% | 48.000000 |
| AttentionFixedShapeKernel | 48.371501 | 3.248720% | 12.000000 |

## Scope of this experiment and next selection

The HC panel experiment changes 5.761353% of the native prefill kernel sum,
not the entire HC family or the 74.904935% outside routed work.
The latter is a time share, not a byte/weight count or a bandwidth estimate.
A small HC-up win can be retained, but this axis alone leaves the larger
attention/indexer, dense projection and routed-expert costs untouched.
The largest individual reached entries are late attention, SSM dense
projection and routed Q2/IQ2 work; the next variant needs actual tensor
prices, selected ISA/caller evidence and its own numerics/phase envelope.
This cost table alone admits no new variant and supplies no hardware ceiling.

Both traces classify all57reached names with zero unclassified nanoseconds.
Two HC private names are normalized to their exact native operator roles;
the selected SSM LDS-colour name is normalized through the pinned existing
family reader. Kernel/union/overlap/gap totals close each device span.
The candidate profile also slows unrelated families; no causal hardware
or model-throughput explanation is inferred from this single ordered pair.

Both collected profile proofs are crosschecked against the completed case
input hashes; final workload/closure evidence is retained separately.

[Frozen scope](HC-UP-PANEL-MODEL256K-R647-PLAN.md).
[Diagnostic comparison](HC-UP-PANEL-MODEL256K-R647-DIAGNOSTIC.md).
