<!-- SPDX-License-Identifier: MIT -->
# R656: current selected-build stage attribution

CPU-only analysis of the closed R655 traces; no new GPU request or rate test.
The selected normal binary is R654, qualified by R655. All raw trace rows,
phase counts and signed interval totals reproduce the frozen saved review.
Both profiles cover four 2048-token prefill chunks; the single diagnostic
decode step is excluded. All 55 names per arm classify into 13 families,
with zero dropped duration. These instrumented sums are not PP/TG rates.

| Family | Selected ms/chunk2048 | Share | Calls/chunk |
|---|---:|---:|---:|
| routed experts and preparation | 377.220610 | 29.5805% | 288.00 |
| HC projection and mixing | 303.960792 | 23.8357% | 292.00 |
| dense Q8/F16 matrix projection | 298.254306 | 23.3882% | 218.00 |
| GDN and PLE recurrent state | 122.864717 | 9.6347% | 257.00 |
| attention and indexer | 108.637159 | 8.5190% | 117.00 |
| Q8 and small dense projection | 48.029097 | 3.7663% | 82.00 |
| Q8 activation quantization | 5.239127 | 0.4108% | 25.00 |
| normalization | 4.978622 | 0.3904% | 15.00 |
| expert router | 2.999072 | 0.2352% | 48.00 |
| activation and casts | 1.352805 | 0.1061% | 4.00 |
| expert counts and combine | 0.803479 | 0.0630% | 49.00 |
| embedding | 0.453159 | 0.0355% | 1.00 |
| runtime buffer operations | 0.441718 | 0.0346% | 242.00 |

| Reached kernel | ms/chunk | Share | Calls/chunk |
|---|---:|---:|---:|
| RoutedQ2HalfStorageKernel | 149.885254 | 11.7535% | 48.00 |
| DenseF16SsmGrid4FixedKernel | 146.399295 | 11.4802% | 36.00 |
| RoutedIq2FeatureWideKernel | 129.880876 | 10.1849% | 48.00 |
| HcDownFixedSurfaceKernel | 89.261235 | 6.9996% | 96.00 |
| GdnRowSplitKernel | 84.197903 | 6.6025% | 36.00 |
| WmmaCausalAttentionKernel | 83.564649 | 6.5529% | 9.00 |
| RoutedIq2FixedBoundsKernel | 82.654042 | 6.4815% | 48.00 |
| HcMoeHalfIssueFenceKernel | 72.257892 | 5.6662% | 46.00 |
| DenseF16GEMMKernel | 69.976948 | 5.4874% | 36.00 |
| HcQ8NormViewRegisterEvenProducer | 54.899649 | 4.3051% | 48.00 |
| AttentionFixedShapeKernel | 46.738641 | 3.6651% | 12.00 |
| HcQ8NormViewPanelMix | 42.417442 | 3.3262% | 48.00 |

## Next distinct original-Q2 axis

The largest reached single kernel is the original Q2 down projection, with
20 feature blocks, BN48/BK2, M2560/K640 and 48 calls per chunk. Its unique
function is rebound to the current normal model archive and statically
embedded image: 96 used/reserved VGPR, 18,560 static / 18,944 allocated LDS
bytes, zero scratch, 12 user arguments and a 96-byte kernarg frame. Complete
function ISA coverage passes. This is not a runtime Q2 module capture,
achieved occupancy or measured bandwidth claim.

The original source row stores ceil(640/256)*84 = 252 bytes, including its
quantized tail. A 128-feature source panel spans 32,256 bytes; a complete
expert spans 645,120 bytes. The 48-row F16 activation extent is 61,440 bytes.
These exact source extents price the working-set tradeoff, not DRAM traffic.

The distinct hypothesis permutes the existing feature/descriptor grid in
groups of at most four descriptors. It preserves every original coordinate,
descriptor payload, Q2 reconstruction, F32 accumulation, inverse product and
F16 storage rounding; no new mirror, packing or model conversion. It trades
the temporal reuse of one descriptor's activation rows for nearer reuse of
an expert's weight panel. Neither fewer loads nor a speedup is assumed.

The separately retained historical 48-layer route census contains 28,956
descriptors and 15,859 distinct expert occurrences within groups of four:
13,097 repeated-expert opportunities (45.230695%). This is not the current
R655 route sequence, a cache-hit rate or eliminated physical traffic.
The mapping must remain correct for arbitrary descriptor order, including
groups crossing expert boundaries and last groups of one, two or three.

Prior temporal-code, BN32, fixed-surface and global32 negatives remain valid
in their recorded scopes. This proposal changes none of those mechanisms.
Numerical/graph/module checks and complete operator timing are required
before any model comparison or normal admission. R654 stays selected; MTP
optimization remains paused, and the larger PP/ordinary-AR goals stay open.

[All families](SELECTED-KERNEL-COSTS-R656-FAMILIES.csv).
[All 110 reached kernel rows](SELECTED-KERNEL-COSTS-R656-KERNELS.csv).
[Source and audit receipt](../../../../../development/validation/qwen-selected-kernel-intake-r656-2026-10-31.json).
[Actual latest model rates](SSM-GRID4-NORMAL8K-R655.md).
