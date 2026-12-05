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

## Guarded MTP target profile

On the gfx1151 build with the optimized Qwen backend, set
`LIE_DIAG_QWEN_MTP_BATCH=target` and pass `--mtp`. The profile checks
the original layer and expert tensor layouts before using the batch
target. Unsupported MTP layouts retain the isolated target verifier.
Use `LIE_DIAG_QWEN_MTP_BATCH=1` for the predictor-only experiment.

The composed build used the original Q2 and Q4 weights, 8,192
physical tokens per session, PP2048, TG128 and cache off. Each row
has one serial sample and one batch sample.

| Model | Users | Serial PP | Batch PP | Serial TG | Batch TG | IDs matching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4 | 2 | 1753.10 | 1749.46 | 31.78 | 44.39 | 256 / 256 |
| Q2 | 8 | 1647.42 | 1617.90 | 33.53 | 85.44 | 1024 / 1024 |
| Q4 | 8 | 1625.78 | 1695.79 | 31.74 | 85.16 | 1024 / 1024 |

Q4 also matches draft and acceptance counts in both cases. Q2 matches
generated IDs with different acceptance counts. The prefill samples
vary with run order in the preceding Q4 experiment. These measurements
cover the matched greedy 8K workloads.

## Guarded AR target profile

Set `LIE_DIAG_QWEN_AR_BATCH=target` for the matched Q2/Q4 AR profile.
The benchmark control uses `LIE_DIAG_QWEN_AR_BATCH=serial` to run
isolated decode within the same multi-session workload. This uses the
same model, 8,192 physical input IDs, PP2048, TG128 and cache off.

| Model | Users | Serial PP | Batch PP | Serial TG | Batch TG | IDs matching |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q2 | 2 | 1662.06 | 1664.23 | 27.90 | 43.90 | 256 / 256 |
| Q2 | 4 | 1659.93 | 1655.76 | 27.89 | 66.28 | 512 / 512 |
| Q2 | 8 | 1646.81 | 1645.23 | 27.89 | 86.70 | 1024 / 1024 |
| Q4 | 2 | 1760.50 | 1703.66 | 26.39 | 37.86 | 256 / 256 |
| Q4 | 4 | 1744.97 | 1744.79 | 26.30 | 51.04 | 512 / 512 |
| Q4 | 8 | 1720.75 | 1676.32 | 26.28 | 61.13 | 1024 / 1024 |

Each row has one sample per arm. The Q4 prefill samples include lower
rates at C2 and C8. The two profiles remain opt-in for the measured
greedy workloads.

## Guarded default decode

The later gfx1151 provider enables the guarded path for concurrent text
sessions when their actual Q2 or Q4 shapes match. AR supports normal
sampling. MTP uses the existing per-request argmax verifier check and
keeps an isolated target for sampled requests. Use
`LIE_DIAG_QWEN_AR_BATCH=serial` or `LIE_DIAG_QWEN_MTP_BATCH=0` for the
serial control. `LIE_DIAG_QWEN_BATCH_WITNESS=1` reports reached guarded
dispatches without selecting a decode route.

At PP2048, TG128, 8K and C8 the default matched all 4,096 serial IDs.
Aggregate TG was 86.71 (Q2 AR), 85.48 (Q2 MTP), 61.25 (Q4 AR) and
85.29 (Q4 MTP) tok/s. The two sampled MTP C2 fallback comparisons
matched all 512 IDs. The 4K Q4 AR replay matched another 64 IDs.
The Q2 serial chunk-width difference at 4K was corrected separately.
With the prepared rows delivered in the same 2,048-token numerical
tiles, chunk 2048 and chunk 4096 match all 32 dense-logit hashes. The
final Q2 AR C8 ABBA at PP2048 matches every output and measures
1,643.33 and 1,643.43 prefill tok/s, compared with 1,649.95 and
1,641.51 for the controls. Both candidate decode rates are 86.7 tok/s.

[Current release measurements](../release-2026-12-05/README.md).

## Regression checks for later builds

Use the coordinated benchmark runners with the same original weights, physical
prompt, dispatch profile, GPU and driver. Keep a verified serial reference
for each model, mode and concurrency being compared. Run the candidate with
the same 8K physical IDs, PP2048, TG128 and cache off. Check all 128 IDs
per session across all repetitions.

```sh
python3 tools/qualification/qwen-regression.py mtp serial.jsonl candidate.jsonl
python3 tools/qualification/qwen-regression.py ar serial.jsonl candidate.jsonl
```

Use an execution witness from the candidate to verify actual predictor or
target batching when comparing an optimization against the serial reference.
Greedy output equality covers the recorded prompts and cohorts.

For other physical prompt lengths, pass `--prompt-tokens N`. Use
`--seed SEED` to compare explicitly seeded sampled results by repetition
and user. Use `--ram-restore` for two or more repetitions with RAM auto,
live-session retention off and SSD off. The checker requires a cold
request and a genuine RAM restore for every later request, with the
same restored token count in both arms.

For the C1 AR prefill check, retain two rounds in AB/BA order on the historical
corpus from 2K through 256K, PP2048/TG128 and cache off. Declare the tolerated
loss based on repeatability in matched control runs before measuring. The
checker compares both orders at every frontier and across the complete curve.
The example uses a 3 percent tolerance.

```sh
python3 tools/qualification/qwen-regression.py prefill \
  control-a.jsonl candidate-a.jsonl candidate-b.jsonl control-b.jsonl \
  --max-loss-percent 3
```

Exit 0 means pass. Exit 1 means a reproduced performance regression or a
divergent output token. Exit 2 reports an invalid comparison or a one-order
performance miss that needs a fresh matched run. The CPU CTest checks the
checker with fixtures. The GPU runners produce original-model evidence.
