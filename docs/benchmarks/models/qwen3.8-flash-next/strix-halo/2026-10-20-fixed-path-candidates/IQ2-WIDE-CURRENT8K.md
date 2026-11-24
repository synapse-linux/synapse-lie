<!-- SPDX-License-Identifier: MIT -->
# IQ2 BN128 shared-model screen — October24

R322 compares the current direct-original R310 model with the corrected private
R320 BN128 producer. Same C17 core/bench front-end, PP2048/chunk2048/TG128/C1 AR,
full capacity262273/YaRN2, physical2K..8K prefixes, RAM0/liveOFF/SSD0, no MTP.
Existing temporary prefix checkpoints stay outside PP/TG. Two separate2K/TG1
rocprof jobs gate actual launches first; their timings are diagnostic. Two full
fresh-process8K warmups precede four ABBA walks. All26 jobs and every slow/warm
sample remain. The compared executables differ; static audit retains all1,237
native bodies/ABI/resources and the repaired original-source cold owner.

|Context|Control PP|BN128 PP|PP delta|Control AR|BN128 AR|AR guard delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|1659.723|1663.133|+0.205%|27.779|27.716|-0.227%|
|4K|1560.581|1563.347|+0.177%|27.764|27.741|-0.083%|
|6K|1537.887|1536.810|-0.070%|27.771|27.762|-0.035%|
|8K|1517.174|1521.573|+0.290%|27.772|27.735|-0.134%|

**BN128 remains OFF by default: 2/8 matched depth/pair PP comparisons regress; retain all positive and negative envelopes without a posthoc cutoff.**

Rates aggregate the two equal-token measured requests per arm at each frontier.
They are short-screen observations, not confidence intervals or a causal AR
change: decode dispatch is unchanged. No normal default or context cutoff is
promoted by this screen;128K/256K, broader P02 work and task quality remain open.
[All24 unprofiled observations, including eight warmup frontiers](IQ2-WIDE-CURRENT8K.csv).

Actual traces replace48 native BN128 calls with48 new calls and keep every other
prefill/decode count and target grid unchanged. New entry is absent in decode.
Target diagnostic latency 137.431341 -> 133.603671 ms;
target delta -3.827670 ms, other kernels +3.717827 ms,
total kernel delta -0.109843 ms. Per-kernel ledger closes exactly;
this one trace pair does not isolate a throughput cause. Actual wide grid-Y
ranges128..157, versus512 in the uniform standalone fixture (40live rows per
expert). The reached geometry differs; live counts, cache residency, LDS
conflicts, occupancy and bandwidth cause are not measured here.
[Every matched target call and geometry](IQ2-WIDE-CURRENT8K-LAUNCHES.csv).
Both products share
the same qualified native arithmetic; R251 independently gates all complete
component arrays/FP64/graphs/refusals before this model window. All native128-ID
output vectors and exact physical prefixes agree. Loaded HSA images are captured
only after main and match complete frozen expected bytes. No hot observer.

All148 artifacts verify; exact CPU replay agrees with frozen remote review.
Original ngram is selected directly with zero copy/verification/scratch; complete
source extents/cache inventory and original metadata remain unchanged. Two owned
retirement/external scans find no processes/groups/KFD clients, ports are free
and registry release matches. Leases=[], owner-waived-five-fds; no acquired/
held/released/reacquired waived-lock claim. No remote build, model hash/mutation,
installation, tuning, global cache flush or future grant. No task-quality claim.

Plan `a86e46aafa9f4c4079ac9c14efe39e5e2768c7cee531a776a98a17a5a2c4a987`.
Strong `2a75b0390b25809b14c18f8b09aa50fc679a7d639f99ba598f3ccb586399c030`.
Release `6efec027175469ca54c710f37dba1c6fa67d3208773d568b21af6056a6db1a9b`.
