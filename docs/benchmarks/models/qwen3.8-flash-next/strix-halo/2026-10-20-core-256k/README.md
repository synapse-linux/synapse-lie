<!-- SPDX-License-Identifier: MIT -->
# Qwen3.8 Flash Next Q2 — shared-core AR/MTP through 256K, October 20

[Strix Halo results](../README.md) · [All 128 frontiers (CSV)](results.csv) ·
[Exact commands and identities](run-metadata.json)

Measured on AMD Strix Halo `.157`, HIP `gfx1151`, using the original read-only
Qwen3.8-Flash-Next-Q2 GGUF. Both walks completed with exit0 and independent
review0. These are actual synchronized whole-owner phase timings.

## Conditions

| Setting | Value |
| --- | --- |
| Executable and path | `synapse-lie-bench --suite corpus-walk-core`, shared C17 core |
| Contract | `core-corpus-walk-v2` |
| Physical context frontiers | 2048..262144, step2048; 128 points per mode |
| New prefill per point | PP2048, chunk2048 |
| Generation per point | TG128, greedy, EOS ignored |
| Concurrency | C1 |
| Context allocation | 262273 = maximum prompt + TG +1 |
| RoPE | YaRN2 in both modes, including the short controls |
| Run order | AR, then embedded MTP (`--mtp`) |
| Serialized serving RAM prefix cache | 0 bytes |
| Disk prefix cache | Disabled |
| Temporary prompt state | Exact-size snapshot, `LIE_BENCH_FORCE_SNAPSHOT=1` |
| Prefix replay | None |
| Per-command warmups/repetitions | 0 /1 |
| Thermal guard | 100 C; no clock, fan or driver tuning |

Active GPU KV is enabled and scales with the admitted context. RAM-cache0
removes the optional serialized serving prefix cache; it does not disable
active KV or the benchmark's temporary prompt checkpoint. The explicit force
snapshot override replaces the default1GiB scratch limit for this measurement.
There is no fixed32GiB serving RAM reservation. Each non-final frontier saves
its pre-decode state; the next point restores it and measures only2048 new
physical tokens. The final point does not capture another snapshot.

Capture and restore are excluded from PP/TG, recorded separately and included
in wall time. PP/TG include complete owner-phase elapsed time, including
readiness and orchestration; they are not sums of GPU kernels. Historical v1
and direct benchmark records have not been rewritten.

The retained input is a fixed block-permuted/repeated8K physical-token stream,
with SHA256 recorded below. It is not a new natural256K document. Four8K
saved/new same-mode AR/MTP qualification walks precede the main curves and
warm the shared input working set; the curves are not cold runs. One walk per
mode does not provide repeated-order statistical attribution. These results
are not a task-quality evaluation.

## Results

PP and TG are tokens per second; K=1024 physical tokens. All128 points per
mode are in the CSV and full table below; no points were excluded.

| Context | AR PP tok/s | AR TG tok/s | MTP PP tok/s | MTP TG tok/s |
|---:|---:|---:|---:|---:|
| 2K | 1615.6 | 28.08 | 1576.5 | 41.12 |
| 4K | 1525.7 | 28.07 | 1489.0 | 39.13 |
| 6K | 1475.3 | 28.07 | 1468.3 | 35.56 |
| 8K | 1482.7 | 28.07 | 1451.4 | 36.32 |
| 16K | 1451.3 | 27.58 | 1417.2 | 37.84 |
| 32K | 756.8 | 27.71 | 784.8 | 39.76 |
| 64K | 843.0 | 27.57 | 882.0 | 44.83 |
| 96K | 893.1 | 27.28 | 892.0 | 40.03 |
| 128K | 835.4 | 27.01 | 809.5 | 59.46 |
| 160K | 836.9 | 26.05 | 824.7 | 64.50 |
| 192K | 846.2 | 26.46 | 820.5 | 59.94 |
| 224K | 780.8 | 26.14 | 759.1 | 62.43 |
| 256K | 1214.0 | 25.88 | 1196.2 | 59.91 |

- ar256k: wall time **973.834s**; checkpoint capture 20.765s, restore 6.834s; largest temporary payload 7.743GiB.
- mtp256k: wall time **690.452s**; checkpoint capture 22.724s, restore 7.483s; largest temporary payload 8.379GiB.

Both modes show a large PP drop from16K to18K and a rise from242K to244K.
These discontinuities are retained. This run does not identify their cause;
they must not be attributed to context length alone or promoted as a kernel
improvement. MTP also has point-to-point TG variation, retained in full.

## Qualification and provenance

- All6 original-weight commands and both GPU-masked preflights exited0.
- Saved/new same-mode output IDs agree at2/4/6/8K for both AR and MTP.
- AR and MTP agree on all128 generated IDs at each of the128 main frontiers.
  This is an output diagnostic, not a general model-quality assessment.
- Independent remote review passed; local CPU replay reproduces the review
  and CSV byte for byte. All68 collected artifact hashes verify.
- Saved numerical archives and the complete HIP fatbin are unchanged. Only
  the C17 host core/client checkpoint implementation was rebuilt for R88.
- External verification passed: two empty owned PID/start/group scans,
  KFD empty, model metadata unchanged and registry tail matching release.
  The standing owner FD waiver applied; no held/released-FD claim is made.
- No workload, waiter, reservation or future GPU grant remains.

Measured binary SHA256: `5c05ded88316ac4b8026673126612950053f094893e2fdf14817198c13235bcb`.

Physical input SHA256: `c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e`.

Frozen plan SHA256: `d49c5db5e7ec983f091f03214312f2aa8aaedeeb1e57ec443919ae3ee34b651e`.

Strong closure SHA256: `d017431cb2534b1fca1aa960c3689a44c02ac59466bbd6c0d6969a02e724eb83`.

Release SHA256: `d06a61a4b710bac17d3a517df00dad6d79ae7658ab4bda57a4a52442c7f5c86e`.

The measured binary comes from the dirty integration worktree. The exact
binary identity, build source hashes and raw records are retained locally in
`evidence/q2-ar-prefill-recovery-20261019/r88-core-checkpoint-256k-ar-mtp/`.
This documentation commit is not a clean-source release or deployment.

## Reproduction geometry

Use the exact physical-token file and fixed environment in
`run-metadata.json`, with the recorded binary and read-only original model.
The common CLI geometry is:

```sh
LIE_BENCH_FORCE_SNAPSHOT=1 synapse-lie-bench \
  --suite corpus-walk-core --model "$MODEL" --tokens-file "$TOKENS" \
  --ctx-alloc 262273 --ctx-start 2048 --ctx-max 262144 --step-incr 2048 \
  --prefill-chunk 2048 --rope-scaling yarn2 --gen-tokens 128 \
  --users 1 --warmups 0 --repetitions 1 --ignore-eos \
  --kv-cache-ram-mb 0 --restore auto --output ar.jsonl
```

The second walk adds `--mtp` and uses `--output mtp.jsonl`. Exact recorded
arguments, environment and preceding qualification commands are in the
metadata; the geometry snippet alone does not reproduce their warm state.

## Complete table

| Context | AR PP tok/s | AR TG tok/s | MTP PP tok/s | MTP TG tok/s |
|---:|---:|---:|---:|---:|
| 2K | 1615.6 | 28.08 | 1576.5 | 41.12 |
| 4K | 1525.7 | 28.07 | 1489.0 | 39.13 |
| 6K | 1475.3 | 28.07 | 1468.3 | 35.56 |
| 8K | 1482.7 | 28.07 | 1451.4 | 36.32 |
| 10K | 1472.3 | 27.38 | 1437.7 | 36.59 |
| 12K | 1463.4 | 27.57 | 1441.5 | 31.79 |
| 14K | 1458.5 | 27.77 | 1435.7 | 33.75 |
| 16K | 1451.3 | 27.58 | 1417.2 | 37.84 |
| 18K | 723.7 | 27.61 | 785.3 | 34.70 |
| 20K | 726.8 | 27.44 | 783.1 | 34.90 |
| 22K | 730.5 | 27.71 | 782.6 | 39.62 |
| 24K | 735.7 | 27.73 | 790.4 | 37.53 |
| 26K | 727.4 | 27.84 | 774.9 | 43.40 |
| 28K | 748.7 | 27.90 | 800.7 | 38.88 |
| 30K | 752.5 | 27.66 | 803.6 | 40.68 |
| 32K | 756.8 | 27.71 | 784.8 | 39.76 |
| 34K | 765.4 | 27.32 | 817.5 | 37.68 |
| 36K | 774.8 | 27.82 | 818.2 | 39.50 |
| 38K | 774.3 | 27.82 | 825.5 | 39.18 |
| 40K | 781.2 | 27.78 | 834.9 | 42.14 |
| 42K | 787.1 | 27.76 | 848.2 | 36.30 |
| 44K | 784.2 | 27.68 | 836.0 | 42.84 |
| 46K | 803.3 | 27.76 | 857.0 | 52.93 |
| 48K | 801.4 | 27.72 | 853.0 | 41.65 |
| 50K | 816.2 | 27.72 | 857.3 | 57.28 |
| 52K | 814.7 | 27.53 | 860.6 | 40.32 |
| 54K | 811.6 | 27.31 | 858.2 | 34.36 |
| 56K | 823.0 | 27.55 | 869.5 | 45.69 |
| 58K | 819.1 | 27.64 | 867.8 | 56.06 |
| 60K | 803.0 | 27.62 | 878.0 | 47.96 |
| 62K | 829.7 | 27.54 | 855.2 | 37.20 |
| 64K | 843.0 | 27.57 | 882.0 | 44.83 |
| 66K | 846.3 | 27.55 | 899.5 | 39.01 |
| 68K | 841.5 | 27.56 | 859.6 | 59.18 |
| 70K | 813.1 | 27.43 | 878.6 | 47.14 |
| 72K | 853.8 | 27.51 | 900.5 | 69.20 |
| 74K | 856.3 | 27.50 | 897.1 | 53.35 |
| 76K | 862.5 | 27.49 | 883.2 | 53.35 |
| 78K | 862.0 | 27.47 | 910.8 | 55.42 |
| 80K | 838.4 | 27.44 | 900.2 | 50.51 |
| 82K | 867.8 | 27.43 | 911.6 | 59.67 |
| 84K | 873.8 | 27.41 | 913.7 | 54.82 |
| 86K | 881.5 | 27.40 | 908.3 | 53.02 |
| 88K | 877.1 | 27.37 | 895.9 | 55.65 |
| 90K | 865.4 | 27.36 | 902.5 | 54.60 |
| 92K | 890.8 | 27.34 | 899.7 | 53.90 |
| 94K | 894.0 | 27.14 | 891.1 | 54.67 |
| 96K | 893.1 | 27.28 | 892.0 | 40.03 |
| 98K | 903.3 | 27.30 | 885.2 | 56.04 |
| 100K | 872.9 | 27.19 | 878.1 | 37.82 |
| 102K | 887.9 | 27.25 | 858.0 | 54.98 |
| 104K | 909.1 | 27.23 | 885.5 | 58.57 |
| 106K | 901.7 | 27.22 | 867.3 | 53.67 |
| 108K | 889.0 | 27.20 | 849.4 | 60.07 |
| 110K | 871.1 | 27.17 | 841.7 | 55.46 |
| 112K | 879.1 | 27.09 | 837.4 | 54.34 |
| 114K | 872.2 | 26.91 | 840.9 | 36.94 |
| 116K | 875.7 | 27.12 | 840.6 | 61.24 |
| 118K | 873.8 | 27.10 | 814.7 | 61.48 |
| 120K | 839.4 | 27.08 | 821.7 | 52.48 |
| 122K | 865.4 | 27.07 | 795.9 | 53.74 |
| 124K | 849.6 | 27.05 | 805.6 | 54.83 |
| 126K | 838.8 | 27.02 | 806.9 | 55.22 |
| 128K | 835.4 | 27.01 | 809.5 | 59.46 |
| 130K | 836.3 | 26.92 | 801.3 | 60.71 |
| 132K | 825.4 | 26.95 | 793.3 | 53.37 |
| 134K | 802.6 | 26.97 | 800.3 | 60.89 |
| 136K | 817.2 | 26.93 | 772.8 | 55.43 |
| 138K | 826.5 | 26.74 | 801.4 | 61.23 |
| 140K | 829.7 | 26.90 | 804.0 | 63.47 |
| 142K | 838.4 | 26.90 | 816.8 | 55.19 |
| 144K | 804.9 | 26.87 | 807.4 | 54.19 |
| 146K | 830.6 | 26.85 | 804.9 | 55.00 |
| 148K | 848.5 | 26.83 | 821.8 | 60.87 |
| 150K | 815.3 | 26.82 | 794.0 | 62.49 |
| 152K | 836.5 | 26.78 | 810.8 | 46.81 |
| 154K | 845.7 | 26.79 | 820.9 | 61.26 |
| 156K | 852.4 | 26.76 | 798.1 | 62.80 |
| 158K | 851.1 | 26.76 | 815.2 | 58.98 |
| 160K | 836.9 | 26.05 | 824.7 | 64.50 |
| 162K | 852.9 | 26.72 | 819.1 | 51.44 |
| 164K | 857.8 | 26.69 | 822.0 | 60.96 |
| 166K | 847.9 | 26.69 | 809.7 | 62.60 |
| 168K | 860.0 | 26.55 | 820.7 | 42.19 |
| 170K | 860.0 | 26.65 | 818.5 | 64.12 |
| 172K | 860.8 | 26.63 | 824.0 | 60.39 |
| 174K | 827.8 | 26.61 | 822.2 | 64.56 |
| 176K | 851.0 | 26.59 | 799.4 | 61.99 |
| 178K | 854.0 | 26.57 | 817.0 | 62.09 |
| 180K | 847.0 | 26.54 | 809.8 | 64.15 |
| 182K | 847.5 | 26.54 | 819.0 | 64.14 |
| 184K | 844.8 | 26.51 | 822.5 | 63.61 |
| 186K | 845.1 | 26.51 | 819.0 | 63.79 |
| 188K | 849.5 | 26.50 | 827.5 | 60.75 |
| 190K | 837.1 | 26.49 | 798.0 | 59.55 |
| 192K | 846.2 | 26.46 | 820.5 | 59.94 |
| 194K | 811.7 | 26.44 | 815.9 | 60.31 |
| 196K | 840.2 | 26.43 | 815.4 | 60.74 |
| 198K | 838.0 | 26.42 | 802.4 | 63.65 |
| 200K | 824.5 | 26.39 | 814.0 | 58.75 |
| 202K | 844.6 | 26.39 | 809.7 | 57.53 |
| 204K | 849.2 | 26.20 | 792.1 | 63.64 |
| 206K | 837.0 | 26.36 | 806.7 | 61.70 |
| 208K | 834.1 | 26.33 | 804.5 | 57.03 |
| 210K | 805.8 | 26.32 | 777.7 | 59.53 |
| 212K | 830.7 | 26.28 | 797.2 | 60.40 |
| 214K | 807.0 | 26.26 | 795.5 | 60.54 |
| 216K | 813.6 | 26.20 | 784.0 | 62.66 |
| 218K | 823.2 | 26.18 | 785.1 | 62.81 |
| 220K | 804.3 | 26.17 | 775.7 | 62.28 |
| 222K | 806.3 | 26.16 | 777.5 | 60.15 |
| 224K | 780.8 | 26.14 | 759.1 | 62.43 |
| 226K | 785.2 | 26.13 | 762.5 | 61.35 |
| 228K | 767.5 | 26.12 | 774.6 | 60.35 |
| 230K | 782.7 | 26.11 | 745.8 | 59.99 |
| 232K | 781.1 | 26.09 | 769.3 | 59.11 |
| 234K | 772.1 | 26.05 | 752.7 | 57.77 |
| 236K | 768.8 | 26.05 | 736.7 | 60.06 |
| 238K | 770.4 | 26.02 | 753.7 | 64.18 |
| 240K | 762.2 | 26.00 | 748.5 | 61.94 |
| 242K | 733.3 | 25.98 | 720.9 | 61.52 |
| 244K | 1252.4 | 25.97 | 1226.9 | 59.17 |
| 246K | 1240.0 | 25.96 | 1222.8 | 58.07 |
| 248K | 1235.5 | 25.93 | 1221.5 | 61.66 |
| 250K | 1234.4 | 25.90 | 1196.3 | 62.49 |
| 252K | 1233.0 | 25.88 | 1208.9 | 59.83 |
| 254K | 1232.8 | 25.89 | 1193.5 | 57.57 |
| 256K | 1214.0 | 25.88 | 1196.2 | 59.91 |
