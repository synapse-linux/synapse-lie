<!-- SPDX-License-Identifier: MIT -->
# HC register-even shared-model comparison — October25

R335 compares the accepted normal IQ2-wide R326 model with the R334 normal
HC register-even default, with no HC environment override. IQ2 wide stays ON in both; PP2048/chunk2048/TG128/C1 AR,
full capacity262273/YaRN2, physical2K..8K prefixes, RAM0/liveOFF/SSD0, no MTP.
Existing temporary prefix checkpoints stay outside PP/TG. Two separate2K/TG1
rocprof jobs gate actual launches first; their timings are diagnostic. Two full
fresh-process8K warmups precede four ABBA walks. All26 jobs and every slow/warm
sample remain. The compared executables differ; static audit retains all1,238
native bodies/ABI/resources and the repaired original-source cold owner.

|Context|Control PP|HC PP|PP delta|Control AR|HC AR|AR guard delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|1662.733|1671.058|+0.501%|27.751|27.713|-0.137%|
|4K|1562.815|1570.474|+0.490%|27.786|27.725|-0.219%|
|6K|1538.372|1546.072|+0.500%|27.778|27.728|-0.177%|
|8K|1522.928|1528.118|+0.341%|27.778|27.740|-0.136%|

**Automatic normal HC model delivery verified; 8/8 adjacent PP pairs favorable. The exact ordinary-prefill default is retained within the full R332 envelope; no context cutoff is fitted to this short screen.**

Rates aggregate the two equal-token measured requests per arm at each frontier.
They are short-screen observations, not confidence intervals or a causal AR
change: decode dispatch is unchanged. This verifies the normal shared default
over the R325-qualified HC body. Separate R332 private measurements cover256K;
this short normal-delivery window does not repeat that full context curve.
The AR means are lower by0.136..0.219%; seven of eight measured AR pairs are
negative. This remains an open guard investigation, not a proven causal CPU
regression or proof of zero cost from unchanged dispatch. The candidate warmup
is faster at three of four depths; its one profiled AR kernel sum is also
slightly lower. R331/R332 retain mixed AR signs. These observations are kept
separate from the admitted prefill component and must not be averaged into an
AR benefit or used to drop the slower samples.
Broader P05 work and task quality remain open.
[All24 unprofiled observations, including eight warmup frontiers](HC-REGISTER-EVEN-NORMAL8K.csv).

Actual traces replace46 selected HC calls with46 register-even calls and keep every other
prefill/decode count and target grid unchanged. New entry is absent in decode.
Target diagnostic latency 82.997285 -> 76.585946 ms;
target delta -6.411339 ms, other kernels +0.811915 ms,
total kernel delta -5.599424 ms. Per-kernel ledger closes exactly;
this one trace pair does not isolate a throughput cause. Both arms use the
same2048-row/256-thread HC grid; cache residency, LDS conflicts, occupancy
and physical traffic are not measured here.
[Every matched target call and geometry](HC-REGISTER-EVEN-NORMAL8K-LAUNCHES.csv).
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

Plan `3f24ce06d2bdec54111f6827c9034d3e301ccc0bd7b5976258ca5b51a2ad2284`.
Strong `a891bde63c326b860e417d2c641f5297fcc0cf872a896634d7f5635c374c8823`.
Release `2566179506cd2f288ed9ed752a7d7355c94f2e8bdbb26c7f1cb7afc945586bcc`.
