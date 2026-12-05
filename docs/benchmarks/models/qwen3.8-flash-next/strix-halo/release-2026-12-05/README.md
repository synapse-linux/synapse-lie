<!-- SPDX-License-Identifier: MIT -->
# Antirez Q2 and Q4 on Strix Halo

Original Antirez Q2 and Q4 use the same release binary and the same 262,144-token physical input. The C1 shared-core walk adds 2,048 tokens at each of 128 frontiers and generates 128 tokens per frontier. The 256K allocation uses 262,273 positions and YaRN2.

Live, RAM and disk serving KV are disabled. The benchmark restores a temporary prompt checkpoint or replays the prefix. Capture, restore and prefix replay are outside the incremental PP and TG intervals. The CSV includes those costs and every measured frontier.

These Q4 results use the original GGUF layout. The optional prebuilt lossless row backing has its own measurement scope.

Each cell reports prefill / decode in tokens per second.

| Context | Q2 AR | Q2 MTP | Q4 AR | Q4 MTP |
| --- | ---: | ---: | ---: | ---: |
| 2K | 1,391.54 / 30.31 | 1,513.68 / 35.57 | 881.06 / 28.11 | 456.01 / 30.05 |
| 4K | 1,213.77 / 30.23 | 1,299.73 / 33.98 | 817.48 / 27.49 | 743.29 / 29.72 |
| 6K | 1,197.15 / 30.31 | 1,294.84 / 35.24 | 822.30 / 28.36 | 760.91 / 30.69 |
| 8K | 1,214.80 / 29.88 | 1,301.24 / 33.76 | 822.30 / 28.12 | 773.76 / 28.06 |
| 16K | 1,198.03 / 30.08 | 1,275.20 / 34.32 | 810.88 / 28.13 | 741.93 / 31.26 |
| 32K | 1,154.33 / 29.62 | 1,223.65 / 33.36 | 781.67 / 27.86 | 706.14 / 30.99 |
| 64K | 1,086.80 / 29.66 | 1,312.29 / 43.50 | 839.39 / 28.01 | 737.77 / 32.30 |
| 128K | 1,217.18 / 28.76 | 1,256.69 / 37.11 | 810.11 / 27.15 | 734.77 / 38.67 |
| 256K | 1,035.80 / 29.79 | 1,183.04 / 42.31 | 727.35 / 28.17 | 725.07 / 38.21 |

**Q2.** AR and MTP matched all 16,384 generated IDs. Against November 29, exact outputs match at 53/128 AR and 53/128 MTP frontiers.

**Q4.** AR and MTP matched all 16,384 generated IDs. Against November 29, exact outputs match at 44/128 AR and 44/128 MTP frontiers.

**Q2 rates vs November 29.** AR PP -9.29%, TG +7.17%. MTP PP -10.34%, TG -0.33%.

**Q4 rates vs November 29.** MTP PP -7.31%, TG +0.69%. AR PP -0.42%, TG +7.84%.

## Concurrent C8 at 8K

Each C8 comparison starts with eight distinct 8,192-token inputs, PP2048, TG128, an allocated context of 16,384, greedy sampling, one draft at a time and serving KV off. PP and aggregate TG are harmonic means of two runs per mode in AR/MTP/MTP/AR order. The cohort executable shares the 1,370 device functions of the C1 client. Q4 reuses the existing lossless row backing in all four arms.

| Model | AR PP / TG | MTP PP / TG | Output agreement |
| --- | ---: | ---: | --- |
| Q2 | 1,083.65 / 88.38 | 1,153.84 / 79.99 | Exact (1,024 IDs per arm) |
| Q4 | 1,167.19 / 72.62 | 1,194.54 / 71.17 | Exact (1,024 IDs per arm) |

The current cohort results cover C8 at 8K. C1–C8 results at 8K from the November 29 build and the current C1 walks through 256K are reported under their own workload definitions.

[Measured samples and receipts](concurrent-8k.json).

[All 512 measurements](corpus-walk-256k.csv) · [Qualification receipts](qualification.json) · [November 29 reference](../release-2026-11-29/README.md)
