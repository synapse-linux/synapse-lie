<!-- SPDX-License-Identifier: MIT -->

# Qwen Q2 and Q4 release benchmarks on Strix Halo

## C1 corpus-walk through 256K

The original Antirez Q2 and Q4 GGUFs ran on AMD Strix Halo (gfx1151), ROCm 7.2.4, through the shared core. The historical physical-token corpus and 2,048-token prefill step were held fixed through all 128 frontiers. Each frontier generated 128 tokens, greedy, ignoring EOS. Serving cache was disabled. The benchmark's temporary snapshot or untimed prefix replay advanced the context. PP measures the new 2,048 tokens. Checkpoint costs are separate in the CSV. The maximum prompt was 262,144 tokens, with YaRN2 and 262,273 allocated positions. There was one measured walk per model and mode. The Q4 arms shared the original weight layout. The separately timed short AR Plane128 profile uses its opt-in packed layout.

Rates in tokens per second.

| Context | Q2 AR PP / TG | Q2 MTP PP / TG | Q4 AR PP / TG | Q4 MTP PP / TG |
| --- | --- | --- | --- | --- |
| 2K | 1572.61 / 27.93 | 1635.12 / 32.09 | 828.06 / 22.52 | 889.83 / 31.26 |
| 4K | 1481.99 / 27.93 | 1460.09 / 31.48 | 821.80 / 21.03 | 868.10 / 32.34 |
| 8K | 1445.92 / 27.91 | 1596.02 / 32.94 | 903.84 / 25.78 | 885.76 / 29.40 |
| 16K | 1411.76 / 27.66 | 1555.05 / 34.34 | 863.40 / 26.21 | 840.19 / 28.14 |
| 32K | 1391.08 / 27.71 | 1519.02 / 36.07 | 855.37 / 26.09 | 821.58 / 31.97 |
| 64K | 1313.95 / 27.20 | 1439.62 / 37.52 | 838.50 / 25.84 | 807.01 / 35.90 |
| 128K | 1271.23 / 26.75 | 1390.34 / 44.51 | 798.52 / 25.27 | 764.75 / 38.40 |
| 192K | 1216.88 / 26.13 | 1366.91 / 42.42 | 759.88 / 24.38 | 775.05 / 37.28 |
| 256K | 1180.49 / 25.54 | 1314.00 / 41.44 | 771.08 / 24.21 | 764.87 / 38.16 |

At 256K the Q4 prefill measurements are 771.08 tok/s in AR and 764.87 in MTP. The native 16K-capacity concurrent benchmark at 8K records 1761.48 tok/s for Q4 AR at C1. The tests use different context allocations, RoPE profiles and prefill workloads.

## Concurrent independent users at 8K

Each independent user received the same 8,192-token prefix and a 128-token output budget. The means below are from two samples per cell, with greedy sampling, 2,048-token chunks and serving cache off. PP divides all new prompt tokens by shared executor prefill time. Aggregate TG divides all output tokens by shared decode time charged once per dispatch. Cohort wall TG includes prefill and scheduling. The diagnostic records differences against the initial output witness. The rows qualify throughput under this workload. Broader quality and batch equivalence remain separate.

| Model / mode | Users | PP | TG aggregate | Cohort wall TG | Drift events |
| --- | --- | --- | --- | --- | --- |
| Q2 AR | C1 | 1633.50 | 27.91 | 13.29 | 0 |
| Q2 AR | C2 | 1660.42 | 38.56 | 15.46 | 2 |
| Q2 AR | C4 | 1651.35 | 61.46 | 18.08 | 6 |
| Q2 AR | C6 | 1634.77 | 74.54 | 18.91 | 10 |
| Q2 AR | C8 | 1610.24 | 81.40 | 19.09 | 14 |
| Q2 MTP | C1 | 1669.01 | 32.37 | 14.39 | 0 |
| Q2 MTP | C2 | 1662.18 | 33.15 | 14.50 | 0 |
| Q2 MTP | C4 | 1650.55 | 33.10 | 14.43 | 0 |
| Q2 MTP | C6 | 1632.87 | 33.09 | 14.33 | 0 |
| Q2 MTP | C8 | 1624.60 | 33.04 | 14.28 | 0 |
| Q4 AR | C1 | 1761.48 | 26.34 | 13.42 | 0 |
| Q4 AR | C2 | 1750.49 | 35.21 | 15.34 | 2 |
| Q4 AR | C4 | 1737.05 | 56.09 | 18.20 | 4 |
| Q4 AR | C6 | 1728.24 | 68.78 | 19.28 | 10 |
| Q4 AR | C8 | 1709.76 | 77.01 | 19.70 | 14 |
| Q4 MTP | C1 | 1571.17 | 30.86 | 13.58 | 0 |
| Q4 MTP | C2 | 1744.97 | 31.09 | 14.46 | 0 |
| Q4 MTP | C4 | 1730.36 | 31.05 | 14.39 | 0 |
| Q4 MTP | C6 | 1727.81 | 31.07 | 14.37 | 0 |
| Q4 MTP | C8 | 1720.44 | 31.05 | 14.33 | 0 |

At C8 on these prompts, AR reaches 81.40 tok/s for Q2 and 77.01 for Q4. MTP delivers 33.04 and 31.05 tok/s respectively, close to its C1 rates. All MTP cohorts completed without a recorded output divergence. AR output divergences are preserved in the measurements.

[All 512 walk points](corpus-walk-256k.csv) · [All 40 cohorts](concurrent-8k.csv) · [Verified receipts](receipts.json).
