<!-- SPDX-License-Identifier: MIT -->
# R641: native profile cost attribution during the active comparison

CPU-only reuse of the two completed original-model diagnostic profiles.
The native OFF arm reaches 57 names; all are classified into 13 families.
Every kernel nanosecond is accounted for. The frozen per-case reviews pass
and their four proof/exit hashes exactly match the earlier diagnostic ledger.
Final strong-inventory collection and exact CPU replay remain pending while
the same unprofiled ABBA scope continues. No new GPU command was launched.

Values below average all 128 PP2048 chunks from 2K through 256K; they are
not an isolated 256K latency, unprofiled throughput, or normal-build delivery
measurement. Both profiles retain the additional diagnostic image in memory.
No achieved-bandwidth, occupancy or causal verdict is derived from this table.

| Native stage family | Mean ms / 2048 chunk | Kernel-time share | Calls / chunk |
|---|---:|---:|---:|
| routed experts and preparation | 373.695218 | 25.108705% | 288.000000 |
| attention and indexer | 313.393853 | 21.057037% | 143.156250 |
| dense Q8/F16 matrix projection | 306.552647 | 20.597374% | 218.000000 |
| HC projection and mixing | 306.427268 | 20.588950% | 292.000000 |
| GDN and PLE recurrent state | 121.525503 | 8.165339% | 257.000000 |
| Q8 and small dense projection | 50.083123 | 3.365102% | 84.906250 |
| normalization | 5.242827 | 0.352267% | 17.906250 |
| Q8 activation quantization | 5.065190 | 0.340332% | 25.000000 |
| expert router | 3.147125 | 0.211456% | 48.000000 |
| activation and casts | 1.349543 | 0.090676% | 4.000000 |
| expert counts and combine | 0.808601 | 0.054330% | 49.000000 |
| embedding | 0.573282 | 0.038519% | 1.000000 |
| runtime buffer operations | 0.445204 | 0.029913% | 242.000000 |

## Largest individual kernels

| Kernel | Mean ms / 2048 chunk | Kernel-time share |
|---|---:|---:|
| WmmaCausalAttentionKernel | 166.298474 | 11.173650% |
| DenseF16SsmLdsColourKernel | 151.902795 | 10.206399% |
| RoutedQ2HalfStorageKernel | 143.664773 | 9.652884% |
| RoutedIq2DirectCommitKernel | 133.163937 | 8.947329% |
| HcDownFixedSurfaceKernel | 87.631621 | 5.887998% |
| GdnRowSplitKernel | 82.258524 | 5.526977% |
| RoutedIq2FixedBoundsKernel | 77.978399 | 5.239394% |
| HcMoeHalfIssueFenceKernel | 72.715081 | 4.885750% |
| DenseF16GEMMKernel | 70.430060 | 4.732219% |
| IndexerQueryFloatCarry4Score | 70.098899 | 4.709968% |

[All 57 kernel rows with full symbols](ATTENTION-WAVE-MODEL256K-R641-STAGES.csv).
[Hash-bound input and complete two-arm attribution](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r641-attention-wave-model256k/long-profile-costs.json).

The existing attention candidate covers only the late-V attention calls,
11.173650% of native prefill kernel time in this diagnostic. This share
limits how much a small component improvement can affect the whole model;
it does not predict an actual gain. The two completed measured walks
currently give first-pair PP -0.054863%, with the BA pair still pending.

After the final R641 decision, the next candidate must be tied to one of
the measured expensive operators, its actual source-format/shape/phase
caller and priced bytes/instructions. This table admits no new kernel or
GPU window. It changes no weights, precision, algorithm or selected default.

[Active scope and provisional measured pair](ATTENTION-WAVE-MODEL256K-R641-PLAN.md).
[Complete signed profile comparison](ATTENTION-WAVE-MODEL256K-R641-DIAGNOSTIC.md).
