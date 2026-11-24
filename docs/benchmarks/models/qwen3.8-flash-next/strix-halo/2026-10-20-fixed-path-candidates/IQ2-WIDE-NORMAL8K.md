<!-- SPDX-License-Identifier: MIT -->
# IQ2 BN128 normal shared-model delivery — October25

R327 compares the current direct-original R310 model with the normal shared
R326 BN128 producer, enabled without candidate override. Same PP2048/chunk2048/TG128/C1 AR,
full capacity262273/YaRN2, physical2K..8K prefixes, RAM0/liveOFF/SSD0, no MTP.
Existing temporary prefix checkpoints stay outside PP/TG. Two separate2K/TG1
rocprof jobs gate actual launches first; their timings are diagnostic. Two full
fresh-process8K warmups precede four ABBA walks. All26 jobs and every slow/warm
sample remain. The compared executables differ; static audit retains all1,237
native bodies/ABI/resources and the repaired original-source cold owner.

|Context|Control PP|BN128 PP|PP delta|Control AR|BN128 AR|AR guard delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|1658.612|1667.425|+0.531%|27.760|27.764|+0.013%|
|4K|1559.789|1561.978|+0.140%|27.751|27.749|-0.006%|
|6K|1535.867|1538.060|+0.143%|27.772|27.785|+0.044%|
|8K|1519.227|1521.533|+0.152%|27.725|27.747|+0.081%|

**Automatic BN128 delivery verified; 7/8 adjacent PP pairs favorable. Retain every small gain and loss for assessment against R323 full256K qualification; do not infer a cutoff from this delivery screen.**

Rates aggregate the two equal-token measured requests per arm at each frontier.
They are short-screen observations, not confidence intervals or a causal AR
change: decode dispatch is unchanged. R323 already qualifies the identical wide
body through256K; this screen confirms automatic delivery, not a new context
threshold. Broader P02 work and task quality remain open.
[All24 unprofiled observations, including eight warmup frontiers](IQ2-WIDE-NORMAL8K.csv).

Actual traces replace48 native BN128 calls with48 new calls and keep every other
prefill/decode count and target grid unchanged. New entry is absent in decode.
Target diagnostic latency 137.352593 -> 133.734039 ms;
target delta -3.618554 ms, other kernels -1.094930 ms,
total kernel delta -4.713484 ms. Per-kernel ledger closes exactly;
this one trace pair does not isolate a throughput cause. Actual wide grid-Y
ranges128..157, versus512 in the uniform standalone fixture (40live rows per
expert). The reached geometry differs; live counts, cache residency, LDS
conflicts, occupancy and bandwidth cause are not measured here.
[Every matched target call and geometry](IQ2-WIDE-NORMAL8K-LAUNCHES.csv).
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

Plan `ecb4c87a3077bb4f495fc359b1849c2a68ed2014acbaaf0d6f4dc8836573fe69`.
Strong `684c456617fb6e23d25fd326df57e34bb350076d776ef4cf18bbed84fcdc3ad9`.
Release `a3b8d39be44bb66643bb92e0dcd5489b71dbd3e268958e53900f811f0fe702fa`.
