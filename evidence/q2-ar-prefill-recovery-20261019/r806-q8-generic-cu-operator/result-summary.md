<!-- SPDX-License-Identifier: MIT -->
# Generic Q8 CU operator R806

GPU arrays/graphs/loaded native and CU images and independent CPU replay pass.
All 29 artifacts, 594 output records and 168 timing rows are retained.
Negative latency delta means faster. No model PP/TG or default promotion.

| M | K | Route | Native us | CU us | Latency delta % | Faster pairs / 12 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2560 | 6144 | eager | 76.102464 | 76.919322 | +1.073366 | 2 |
| 2560 | 6144 | graph | 76.360721 | 79.555292 | +4.183526 | 0 |
| 2560 | 640 | eager | 5.563781 | 5.563017 | -0.013729 | 7 |
| 2560 | 640 | graph | 6.647541 | 6.636148 | -0.171377 | 9 |
| 2560 | 2560 | eager | 11.102285 | 11.130203 | +0.251466 | 0 |
| 2560 | 2560 | graph | 12.352740 | 12.367950 | +0.123123 | 3 |
| 10240 | 2560 | eager | 122.457015 | 123.732536 | +1.041607 | 0 |
| 10240 | 2560 | graph | 123.805797 | 124.904272 | +0.887257 | 0 |
| 512 | 2560 | eager | 4.008681 | 4.010903 | +0.055435 | 4 |
| 512 | 2560 | graph | 5.189245 | 5.145180 | -0.849162 | 11 |
| 128 | 2560 | eager | 3.156101 | 3.154122 | -0.062683 | 9 |
| 128 | 2560 | graph | 4.238572 | 4.235446 | -0.073748 | 8 |

Four cells improve in both order strata and remain selective follow-ups.
This includes very small gains; they are retained without a size threshold.
Some gains are smaller than the parent sample spread: a current-model test
is required before promotion. Graph-only gains need an existing runtime
capture-context contract; no extra per-operation HIP status query is added.
The selected normal R757 path remains unchanged. Large-cell regressions
prevent global CU selection; they do not discard the selective positives.

Next measured-cost target: the already prepared Q2 feature64 prefill
qualifier, while preserving these Q8 selective integration/model gates.
