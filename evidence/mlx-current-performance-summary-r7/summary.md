# Performance comparison r7

Matched direct C1 comparison, one warmup and three measured trials, 256 output tokens. Rates are measured-trial medians with min–max.
Prefill rate is prompt tokens divided by time to first sampled token; decode rate uses the 255 intervals from token 1 to token 256. Per-trial values and output-ID hashes are in `rates.csv` and `summary.json`.

| Prompt tokens | Native prefill tok/s | TensorFold prefill tok/s | Ratio | Native decode tok/s | TensorFold decode tok/s | Ratio | Full output IDs |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 8,192 | 2597.1 [2590.7–2599.3] | 2284.4 [2145.1–2363.1] | 1.137× | 32.2 [32.0–32.3] | 35.6 [35.3–35.7] | 0.906× | yes (4/4) |
| 65,536 | 2384.3 [2383.0–2386.0] | 2551.7 [2512.4–2553.4] | 0.934× | 30.7 [30.6–30.7] | 33.0 [32.9–33.3] | 0.928× | yes (4/4) |
| 131,072 | 2159.3 [2157.7–2161.3] | 2309.3 [2306.8–2319.7] | 0.935× | 30.4 [30.3–30.5] | 32.2 [32.1–32.3] | 0.942× | yes (4/4) |

At 260095 prompt tokens (260351 including output), TensorFold was retired by the firmware thermal-margin guard before trial 0 completed. Peak GPU sample 81.0°C, hottest sensor 90.0°C, minimum firmware margin 5.0°C, fans 12/12. No 260K throughput claim is available.

The completed contexts produce identical full 256-token output IDs for all four paired warmup/measured trials. This does not establish performance parity at 260K, HTTP serving performance, multi-request scaling, MTP, or vision-input performance.
