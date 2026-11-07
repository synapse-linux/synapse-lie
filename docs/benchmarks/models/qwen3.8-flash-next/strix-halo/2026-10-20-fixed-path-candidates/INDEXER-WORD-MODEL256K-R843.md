<!-- SPDX-License-Identifier: MIT -->
# Indexer word model: canonical unprofiled curve R843

Six original-Qwen Q2 C1 walks complete: two predeclared process warmups,
then control/candidate/candidate/control. All128 frontiers use exactly
2048 new physical tokens and chunk2048,with128 generated tokens. The
same R840 executable is used in both arms;only the private indexer-word
selector differs. Cache RAM0,live cache off,temporary snapshot/restore
auto,ctxalloc262273,Yarn2,noMTP and the complete fixed environment match.
No profiler is active. Core new-suffix PP and AR times are unchanged;
checkpoint capture/restore stay separately recorded outside those rates.

| Context | Control PP | Word PP | PP delta | PP faster pairs | Control AR | Word AR | AR delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1710.733 | 1710.276 | -0.0267% | 0/2 | 27.78260 | 27.77501 | -0.0273% |
| 4096 | 1604.454 | 1608.843 | +0.2735% | 1/2 | 27.75990 | 27.76537 | +0.0197% |
| 6144 | 1578.773 | 1580.326 | +0.0984% | 1/2 | 27.80028 | 27.79365 | -0.0238% |
| 8192 | 1576.545 | 1577.431 | +0.0562% | 1/2 | 27.80523 | 27.78597 | -0.0693% |
| 32768 | 1496.942 | 1497.090 | +0.0099% | 1/2 | 27.59926 | 27.58539 | -0.0503% |
| 65536 | 1456.594 | 1458.742 | +0.1474% | 1/2 | 27.28477 | 27.27182 | -0.0475% |
| 131072 | 1389.339 | 1390.320 | +0.0706% | 1/2 | 26.64579 | 26.62381 | -0.0825% |
| 262144 | 1289.771 | 1289.884 | +0.0087% | 1/2 | 25.45736 | 25.43729 | -0.0788% |

The eligible256K prefill point does not improve in both paired comparisons.

The kernel is qualified and selected only for the final512 queries ending
at256K. Other context cells and AR have unchanged dispatch and are guards,
not evidence for interpolating a gain or claiming an isolated AR effect.
All pair samples and counterexamples are retained. No minimum gain
threshold is imposed;mean changes alone do not replace the pair spread.

All768 original samples,including256 warmup frontiers,are retained in
[all-samples.csv](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r843-indexer-word-model256k/all-samples.csv).
Every one of the128 context comparisons and both paired PP deltas are in
[all-contexts.csv](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r843-indexer-word-model256k/all-contexts.csv).

Local saved-vector/job/point replay reproduces the independent remote
verdict. All12 loaded target-image snapshots and original storage checks
pass. Original model bytes and tensor formats are unchanged. This is not
a Terminal Bench quality claim. Full measured output-ID equality:
`True`(diagnostic,not a quality gate).

All 109 collected hashes and two external retirement scans pass.
Owned PID/start/groups and KFD are empty;model-stat,boot and registry match.
Observed temperature peaks(C):`{"amdgpu/temp1_input": 90.0, "k10temp/temp1_input": 84.75}`.
Strong SHA256:`202c77d74acec181caafdb163a25ba4ebb7adc84169ea9be5371379df8ca520e`.
Release SHA256:`270d5bd7966e34016ee7a9aadcbbc4f57ad4c0a9a4c046c4bd1c421e14c0a3a0` at`2026-11-07T02:45:06.447812+00:00`.
Normal R757 remains selected pending the context-specific admission decision;
MTP optimization remains paused. No build,tuning,install,conversion or
benchmark/harness modification was performed.
