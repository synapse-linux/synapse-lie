<!-- SPDX-License-Identifier: MIT -->

# Current-source prefill readiness attribution — 2026-10-21

The R131/R1326K delay is reproduced with the current cache-enabled C17 core. Four diagnostic corpus walks use manual1GiB/AUTO/AUTO/manual1GiB, the same original Qwen Q2 physical IDs and PP2048/chunk2048/TG128, C1 ordinary AR. All16 jobs preserve the retained128-token outputs. No task-quality assessment or throughput gain is claimed.

The host-link probes leave all production source and the complete selected HIP fatbin unchanged. The exact parent is reconstructed byte-for-byte before adding the probes. Every measured prefill interval is partitioned without discarded samples.

| Walk | Physical context | PP interval ms | Late row readiness ms | Actual20MiB copy ms | After-copy ms |
|---|---:|---:|---:|---:|---:|
| manual-a | 2048 | 1241.933 | 16.326 | 0.905 | 1193.046 |
| manual-a | 4096 | 1323.516 | 29.288 | 0.900 | 1273.213 |
| manual-a | 6144 | 1346.817 | 28.974 | 0.923 | 1296.723 |
| manual-a | 8192 | 1366.148 | 30.781 | 0.945 | 1314.280 |
| auto-a | 2048 | 1254.800 | 29.692 | 1.071 | 1198.064 |
| auto-a | 4096 | 1328.398 | 29.845 | 0.934 | 1277.069 |
| auto-a | 6144 | 1494.916 | 173.662 | 1.384 | 1299.543 |
| auto-a | 8192 | 1364.852 | 29.458 | 1.100 | 1312.926 |
| auto-b | 2048 | 1252.563 | 28.199 | 1.049 | 1197.811 |
| auto-b | 4096 | 1329.650 | 29.662 | 0.962 | 1278.776 |
| auto-b | 6144 | 1348.482 | 27.029 | 0.931 | 1300.078 |
| auto-b | 8192 | 1368.930 | 29.665 | 0.952 | 1317.351 |
| manual-b | 2048 | 1254.331 | 29.447 | 1.038 | 1197.862 |
| manual-b | 4096 | 1332.663 | 30.370 | 0.971 | 1280.748 |
| manual-b | 6144 | 1495.254 | 170.140 | 2.816 | 1301.785 |
| manual-b | 8192 | 1368.925 | 30.399 | 0.942 | 1317.300 |

At6K, the shortest/longest manual walks differ by148.437ms. Late row readiness accounts for141.167ms (95.10%); row-copy-finish as a whole accounts for143.112ms (96.41%). The actual copy grows by1.893ms and after-copy work by5.061ms. The full six-part delta closes to floating-point reporting precision; the original nanosecond partitions close exactly. The normal reader-active interval is45–53ms; the two6K tails reach188.704/192.100ms.

This localizes the additional observed time to preparing rows. It does not yet distinguish a slow read syscall from reader scheduling, decompression, cache contention or other host preparation. After-copy intervals contain host and device work; they are not isolated GPU durations. The unchanged GPU functions do not by themselves prove identical kernel timing.

## Actual selected C17 implementation

The77 current core/client C17 compiles have no explicit optimization flag. However, the link map proves that weight decoding, row reading/staging, n-gram planning and preparation are selected from `libgufo_core.a`, compiled `-O2`. Its five archive members exactly match the retained compiler objects. The standalone unoptimized sibling archives are not the selected PLE implementation. Rebuilding those siblings would not test the reached path. Neither the77 unoptimized core units nor an O0 PLE hypothesis explains this measurement.

The next controlled intervention compares the existing reader DIRECT_AUTO and BUFFERED modes. It preserves tensor bytes, CPU decoding, threads, lifetime rules and all GPU modules. No source/default is changed merely on this diagnostic.

## Qualification and receipts

Normal and ASan/UBSan CPU wrapper fixtures pass. The initial sanitizer run reached its normal checks but LeakSanitizer rejected sandbox ptrace; that failure is retained and the same executable passes with leak detection outside the tracing sandbox.15 deliberately corrupted review cases are rejected. The frozen model reviewer and byte-identical independent GPU-masked CPU replay pass. All45 collected hashes verify.

Plan `3b73d1510e4f9eb792912b61affb1d9d39ae9151a0898b27d1884b92b0ed6e98`; strong `c7814870a8ee9cb5bacafae24f1f65ead6d8666980cdd11f699cfd4d8d72126a`; release `8a7ccc8871c8d17fb627f80fc054f2dd6f72db00a07cf94b34b178b596abe15e`. Two external scans find the owned PID/start/groups absent and KFD empty; original model metadata and registry release match. Original-FD and GLM-off owner waivers apply; no held/released-five-FD claim. No remote build/install/tuning/model hash/mutation/foreign cleanup or future grant.

Raw local evidence: `evidence/q2-ar-prefill-recovery-20261019/r133-current-readiness/` (`phase-costs.csv`, `attribution.json`, `host-compiler-audit.json`, `current-parent.map`, build/fixture/plan/review/closure receipts).
