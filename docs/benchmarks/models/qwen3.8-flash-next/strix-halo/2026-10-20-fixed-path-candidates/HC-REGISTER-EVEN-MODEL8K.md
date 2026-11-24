<!-- SPDX-License-Identifier: MIT -->
# HC register-even shared-model comparison — October25

R329 compares the accepted normal IQ2-wide R326 model with the private
R328 HC register-even producer. IQ2 wide stays ON in both; same PP2048/chunk2048/TG128/C1 AR,
full capacity262273/YaRN2, physical2K..8K prefixes, RAM0/liveOFF/SSD0, no MTP.
Existing temporary prefix checkpoints stay outside PP/TG. Two separate2K/TG1
rocprof jobs gate actual launches first; their timings are diagnostic. Two full
fresh-process8K warmups precede four ABBA walks. All26 jobs and every slow/warm
sample remain. The compared executables differ; static audit retains all1,238
native bodies/ABI/resources and the repaired original-source cold owner.

|Context|Control PP|HC PP|PP delta|Control AR|HC AR|AR guard delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|1654.971|1665.092|+0.612%|27.813|27.783|-0.109%|
|4K|1559.378|1565.197|+0.373%|27.790|27.766|-0.085%|
|6K|1535.600|1540.732|+0.334%|27.828|27.794|-0.122%|
|8K|1517.596|1524.450|+0.452%|27.791|27.763|-0.102%|

**Private HC model delivery verified; 5/8 adjacent PP pairs favorable. Retain every small gain and loss for model admission assessment; do not infer a cutoff from this delivery screen.**

Rates aggregate the two equal-token measured requests per arm at each frontier.
They are short-screen observations, not confidence intervals or a causal AR
change: decode dispatch is unchanged. This is the first model comparison of
the R325-qualified HC body. No HC full256K or normal default is claimed here.
Broader P05 work and task quality remain open.
All four AR guard means are negative(-0.085..-0.122%), with five negative and
three positive adjacent AR pairs. Keep these observations. Unchanged GPU
dispatch does not establish zero host cost: the private CombinePrepared has
one additional scope argument and its CPU code, as well as ForwardBody, differs
from the normal control. The static audit does not establish a timing cause.
The candidate remains private OFF pending balanced confirmation of host-route,
delivery and order/platform effects; no arbitrary small-gain threshold is used.
[Host submission identity audit](../../../../../development/validation/qwen-hc-host-submission-audit-2026-10-25.json).
[All24 unprofiled observations, including eight warmup frontiers](HC-REGISTER-EVEN-MODEL8K.csv).

Actual traces replace46 selected HC calls with46 register-even calls and keep every other
prefill/decode count and target grid unchanged. New entry is absent in decode.
Target diagnostic latency 83.039686 -> 76.433652 ms;
target delta -6.606034 ms, other kernels +2.502800 ms,
total kernel delta -4.103234 ms. Per-kernel ledger closes exactly;
this one trace pair does not isolate a throughput cause. Both arms use the
same2048-row/256-thread HC grid; cache residency, LDS conflicts, occupancy
and physical traffic are not measured here.
[Every matched target call and geometry](HC-REGISTER-EVEN-MODEL8K-LAUNCHES.csv).
Both products share
the same qualified native arithmetic; R325 independently gates all complete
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

Plan `9477775276f01b955ce0649872f1418c9541e32713f52fc9aa744c1ab283ac9d`.
Strong `6ee7c221a4e86baa86e2d1823020afadf80317423d426c757d88c6e0af85b822`.
Release `6eceb3b98311a0239332586bb2b548b23b0c52278a64595f7e9632237616183e`.
