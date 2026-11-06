<!-- SPDX-License-Identifier: MIT -->
# Q2 feature64 GPU operator R810

All33full output pairs,1056encodedFP64witnesses,changed-input graphs,exact loaded images and saved CPU replay pass.
Negative latency delta means faster. These are complete synthetic consumer timings,not model PP/TG.

| Distribution | Native ms | BM64 ms | Latency delta % | Faster pairs / 6 | AB delta % | BA delta % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| balanced_512_experts_20480_rows | 2.927596 | 2.997253 | +2.379329 | 0 | +3.102409 | +1.661683 |
| skewed_512_experts_15476_rows | 2.938072 | 3.015013 | +2.618753 | 0 | +1.619595 | +3.617077 |

All16samples remain in timing-rounds.csv,including the two warmups per distribution.
Decisions in analysis.json retain supported positives,however small,without a global default change.
A model gate and an actual shared C17 phase/shape/distribution selector remain required before promotion.
