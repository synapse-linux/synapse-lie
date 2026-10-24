<!-- SPDX-License-Identifier: MIT -->
# IQ2 BN64 shared-model screen — October24

R321 compares the current direct-original R310 model with the corrected private
R320 BN64 producer. Same C17 core/bench front-end, PP2048/chunk2048/TG128/C1 AR,
full capacity262273/YaRN2, physical2K..8K prefixes, RAM0/liveOFF/SSD0, no MTP.
Existing temporary prefix checkpoints stay outside PP/TG. Two separate2K/TG1
rocprof jobs gate actual launches first; their timings are diagnostic. Two full
fresh-process8K warmups precede four ABBA walks. All26 jobs and every slow/warm
sample remain. The compared executables differ; static audit retains all1,237
native bodies/ABI/resources and the repaired original-source cold owner.

|Context|Control PP|BN64 PP|PP delta|Control AR|BN64 AR|AR guard delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|1658.232|1648.445|-0.590%|27.759|27.769|+0.036%|
|4K|1558.732|1548.539|-0.654%|27.747|27.744|-0.010%|
|6K|1536.634|1523.911|-0.828%|27.779|27.779|+0.001%|
|8K|1517.414|1506.773|-0.701%|27.782|27.737|-0.161%|

**BN64 remains OFF: 8/8 matched depth/pair PP comparisons regress; retain numerical/synthetic evidence and actual-model result.**

Rates aggregate the two equal-token measured requests per arm at each frontier.
They are short-screen observations, not confidence intervals or a causal AR
change: decode dispatch is unchanged. No normal default or context cutoff is
promoted by this screen;128K/256K, broader P02 work and task quality remain open.
[All24 unprofiled observations, including eight warmup frontiers](IQ2-NARROW-MODEL8K.csv).

Actual traces replace48 native BN64 calls with48 new calls and keep every other
prefill/decode count and target grid unchanged. New entry is absent in decode.
Target diagnostic latency 84.399255 -> 93.588980 ms;
target delta +9.189725 ms, other kernels -2.470177 ms,
total kernel delta +6.719548 ms. Per-kernel ledger closes exactly;
this one trace pair does not isolate a throughput cause. Actual narrow grid-Y
ranges84..354, versus512 in the uniform standalone fixture (40live rows per
expert). The reached geometry differs; live counts, cache residency, LDS
conflicts, occupancy and bandwidth cause are not measured here.
[Every matched target call and geometry](IQ2-NARROW-MODEL8K-LAUNCHES.csv).
Both products share
the same qualified native arithmetic; R319 independently gates all complete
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

Plan `42585dddcadb9cb428bca68417c30f15cf15ed9e2eab7f5d0183b42aebe8c701`.
Strong `f7f02ee7c1cb8c700296b98e1c6a4d99bedf88cf949dd11e3011092836494a27`.
Release `0905d9ee661a58510c7e9e243b445113542f4c38068090f14e62db62e3e4ccbd`.
