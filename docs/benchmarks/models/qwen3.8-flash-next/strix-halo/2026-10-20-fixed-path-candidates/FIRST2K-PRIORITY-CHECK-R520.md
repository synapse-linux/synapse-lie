<!-- SPDX-License-Identifier: MIT -->
# First2K cost priority while normal indexer delivery runs — R520

CPU-only re-read of the already-qualified R508 HC-candidate diagnostic. Select
only case=profile-candidate-262144,phase=prefill_chunk,frontier=2048. Do not
sum cumulative256K,other chunks or its one cold decode step into this row.
This is retained diagnostic attribution,not a new R520 timing or throughput
comparison. The numerical lineage is recorded by the normal HC delivery
decision;it does not make the historical profile a fresh normal measurement.

| Family | Calls | Kernel ms | First2K kernel share |
|---|---:|---:|---:|
| routed experts and preparation | 288 | 378.228494 | 30.944% |
| HC projection and mixing | 292 | 305.265933 | 24.975% |
| Q8-stored SSM input projection/convolution | 36 | 155.835859 | 12.750% |
| GDN PLE recurrent state | 257 | 123.767526 | 10.126% |
| Q8-stored generic dense projections | 86 | 85.666701 | 7.009% |
| Q8-stored attention projections | 12 | 46.782612 | 3.827% |
| Attention WMMA | 12 | 44.078081 | 3.606% |
| Q8 dense projection | 72 | 43.176377 | 3.532% |
| F16-stored dense projections | 84 | 19.804996 | 1.620% |
| Q8 activation quantization | 25 | 5.545424 | 0.454% |
| normalization | 6 | 4.595848 | 0.376% |
| Q8 vocabulary projection | 1 | 3.075765 | 0.252% |
| expert router | 48 | 2.990281 | 0.245% |
| activation and casts | 4 | 1.355808 | 0.111% |
| expert combine and counts | 49 | 0.800662 | 0.066% |
| embedding | 1 | 0.576546 | 0.047% |
| runtime buffer operations | 242 | 0.571145 | 0.047% |
| Attention key/value pooling | 12 | 0.087755 | 0.007% |
| Attention row storage and RoPE | 12 | 0.077878 | 0.006% |

All19families close to 1222.283691ms/1539dispatches;unclassified0.
These are kernel sums,not wall-clock phase latency or tok/s. No physical
DRAM ceiling,bytes/s or occupancy is inferred. Q8-stored weights decoded
to existing F16 operands remain Q8-stored;the non-routed share is not all F32.

The original shared C17 selector admits register-carry scoring only at
8K..256K. The two already-completed actual R520 profile case proofs also
observe zero native/four/eight score or mark calls at the first2K chunk.
Their final collection/replay is still pending. Therefore query-reuse and
grid-extent tuning cannot explain an isolated first2K prefill improvement.
Retain any later raw2K timing delta without attributing it to those kernels.

Finish the current normal indexer delivery gate. The next existing P01/P05
source/ISA selection should target the paid first2K routed/HC/SSM families,
using their retained negative experiments and arithmetic contracts before
a new axis. Long-context indexer/grid work remains separately useful;it
does not close the approximately2300PP first2K objective. Sustained AR must
use its own retained TG128 attribution,not this cold diagnostic step.

The frozen R508 plan contains an inherited source_policy sentence naming
the older attention comparison. Do not use that narrative as source identity.
Keep the frozen plan unchanged;the qualification,exact binary/image and
HC normal-delivery lineage receipts are the implementation evidence.

No kernel,precision,default,benchmark method or active R520 scope changed.
