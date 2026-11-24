<!-- SPDX-License-Identifier: MIT -->
# R652 current short-profile attribution

This reads only the two completed R652original-model diagnostic profiles,
bound to their final strong artifact inventory and exact CPU replay. No new
GPU request,numerical implementation or default change. Rates of the separate
unprofiled comparison remain in the main R652report.

Means cover four2048-token chunks in the8Kdiagnostic;they are not isolated8K
frontier latency. The native and fixed4 SSM roles use the same validated
family reader. Actual selected HC names are normalized to their same operator
roles;no unclassified kernel time is dropped. All signed interval sums close.

| Family | Control ms/chunk | Share | Fixed4 ms/chunk |
|---|---:|---:|---:|
| routed experts and preparation | 376.348146 | 29.568904% | 376.188985 |
| HC projection and mixing | 302.074425 | 23.733369% | 301.723290 |
| dense Q8/F16 matrix projection | 298.929271 | 23.486261% | 296.235775 |
| GDN and PLE recurrent state | 122.660550 | 9.637188% | 122.682262 |
| attention and indexer | 108.342810 | 8.512273% | 108.467418 |
| Q8 and small dense projection | 47.926271 | 3.765469% | 47.851776 |
| Q8 activation quantization | 5.223170 | 0.410374% | 5.229512 |
| normalization | 5.038066 | 0.395830% | 5.100586 |
| expert router | 2.998200 | 0.235562% | 3.016520 |
| activation and casts | 1.363284 | 0.107110% | 1.373304 |
| expert counts and combine | 0.800049 | 0.062858% | 0.802701 |
| runtime buffer operations | 0.597284 | 0.046927% | 0.433897 |
| embedding | 0.482037 | 0.037873% | 0.480507 |

| Reached kernel | Control ms/chunk | Share | Calls/chunk |
|---|---:|---:|---:|
| RoutedQ2HalfStorageKernel | 149.484070 | 11.744657% | 48.00 |
| DenseF16SsmLdsColourKernel | 148.259396 | 11.648437% | 36.00 |
| RoutedIq2FeatureWideKernel | 129.375384 | 10.164759% | 48.00 |
| HcDownFixedSurfaceKernel | 87.509515 | 6.875444% | 96.00 |
| WmmaCausalAttentionKernel | 83.317584 | 6.546092% | 9.00 |
| GdnRowSplitKernel | 83.213907 | 6.537946% | 36.00 |
| RoutedIq2FixedBoundsKernel | 82.716394 | 6.498858% | 48.00 |
| HcMoeHalfIssueFenceKernel | 72.336268 | 5.683313% | 46.00 |
| DenseF16GEMMKernel | 69.360486 | 5.449511% | 36.00 |
| HcQ8NormViewRegisterEvenProducer | 54.776881 | 4.303707% | 48.00 |
| AttentionFixedShapeKernel | 46.611216 | 3.662148% | 12.00 |
| HcQ8NormViewPanelMix | 42.358267 | 3.328002% | 48.00 |

The fixed4 test changes only the SSM projection's traversal/compiler scheduling;
the unchanged boundary convolution is separately classified under recurrent
state. It does not optimize the entire dense/HC/attention/routed family. These
profiles cannot establish DRAM bandwidth,occupancy or a hardware cause,or
substitute for the unprofiled +0.396871%PPresult. All unrelated signed timing
differences remain in the exact saved profile ledger. The running R653full256K
comparison is a separate gate;no long-context speed is inferred here.

[Actual model result](SSM-GRID4-FIXED-MODEL8K-R652.md).
[Prior full256K family intake](HC-UP-PANEL-MODEL256K-R647-STAGES.md).
