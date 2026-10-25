<!-- SPDX-License-Identifier: MIT -->
# Paired-wave IQ2 BN64: balanced original-model comparison — October25

BN64 stays private/OFF. All24 same-private ON/OFF depth/block pairs regress
prefill, and all24 complete-candidate/selected-normal pairs regress as well.
This rejects the measured original-model instance, not a small-gain admission
threshold. The earlier standalone component means remain preserved in their
narrower synthetic envelope; broader P02 remains open.

R345 compares the unchanged selected R334 product (N), private OFF (P0),
and private ON (P1) from R344. P0/P1 use exactly the same private artifact;
only the internal BN64 paired-wave selector differs. Native BN128, HC,
row reader, normal precision, AR dispatch and all other numerical bodies
remain unchanged. No new normal default is admitted by this report.

Canonical C1 AR PP2048/chunk2048/TG128, capacity262273/YaRN2, RAM0/liveOFF/
SSD0 and the same exact physical2K/4K/6K/8K prefixes. The native temporary
checkpoint reuses the previous prefix; each frontier computes2048new tokens.
Cache transfer remains outside the phase rate and inside job latency.
Three fresh2K/TG1traces precede three declared8K process warmups and all six
permutations of the three arms. Each arm occupies each position twice.
All87frontiers remain:3diagnostic,12warm,72measured. No discarded jobs.

|Context|N PP|P0 PP|P1 PP|N AR|P0 AR|P1 AR|
|---|---:|---:|---:|---:|---:|---:|
|2K|1671.925|1671.090|1659.533|27.799|27.780|27.756|
|4K|1569.861|1571.439|1560.946|27.792|27.780|27.764|
|6K|1545.654|1545.427|1536.231|27.796|27.794|27.784|
|8K|1528.362|1527.961|1520.124|27.789|27.776|27.767|

Rates use total actual tokens divided by total phase time, not mean rates.

|Context|Contrast|PP change|AR change|PP positive/negative blocks|AR positive/negative blocks|
|---|---|---:|---:|---:|---:|
|2K|host: private-off/normal|-0.0500%|-0.0675%|3/3|0/6|
|2K|delivery: private-on/private-off|-0.6915%|-0.0878%|0/6|3/3|
|2K|total: private-on/normal|-0.7412%|-0.1552%|0/6|0/6|
|4K|host: private-off/normal|+0.1005%|-0.0464%|3/3|1/5|
|4K|delivery: private-on/private-off|-0.6677%|-0.0575%|0/6|3/3|
|4K|total: private-on/normal|-0.5679%|-0.1039%|0/6|2/4|
|6K|host: private-off/normal|-0.0147%|-0.0053%|3/3|3/3|
|6K|delivery: private-on/private-off|-0.5950%|-0.0359%|0/6|2/4|
|6K|total: private-on/normal|-0.6096%|-0.0412%|0/6|3/3|
|8K|host: private-off/normal|-0.0263%|-0.0445%|2/4|4/2|
|8K|delivery: private-on/private-off|-0.5129%|-0.0326%|0/6|3/3|
|8K|total: private-on/normal|-0.5390%|-0.0771%|0/6|2/4|

P0/N includes shared-host delivery and code-image composition; it does not
identify a CPU-only cost. P1/P0 is the same-artifact selection contrast.
P1/N is the complete candidate against the retained normal reference.
The three ratios close algebraically but do not remove observed variation.
[All84 unprofiled observations](IQ2-PAIRED-WAVE-MODEL8K-SAMPLES.csv), including
every warm/slow point; [all72 contrasts](IQ2-PAIRED-WAVE-MODEL8K-CONTRASTS.csv).

Fresh profiles confirm48native BN64 calls in N/P0 and48paired calls in P1,
exact per-layer geometry and every other prefill/decode call count unchanged.
All actual loaded whole images and every native physical-prefix/output128ID
check pass. Bench/server share the same numerical build; HTTP is not tested.

|Profile contrast|BN64 target delta ms|Other kernels delta ms|Total kernel delta ms|
|---|---:|---:|---:|
|host|+0.246157|+1.425009|+1.671166|
|delivery|+9.602557|-0.696352|+8.906205|
|total|+9.848714|+0.728657|+10.577371|

Each row closes exactly by integer nanoseconds. These are separate single
instrumented requests; closure does not prove that unprofiled model variation
has a sole cause. [Every kernel delta](IQ2-PAIRED-WAVE-MODEL8K-PROFILE-DELTAS.csv).

The same-artifact target sum is83.206592ms native versus92.809149ms paired:
9.602557ms slower, while other kernels sum0.696352ms faster. The net kernel
increase8.906205ms is therefore located in the changed BN64 operator. This
does not identify an instruction, cache or occupancy cause inside that operator.

The model's48 tail launches contain84..354 descriptors, mean209.375, against
512/438 descriptors in the two earlier standalone timing cohorts. All actual
grids are smaller. The real caller also executes the native BN128 wide span
before its BN64 tail; a standalone repeated tail is not that producer/cache
context. These are verified scope differences, not proof of a sole cause.
Grid size does not reveal the per-expert16/32/48/64 live-row distribution.
[All144 observed target launches](IQ2-PAIRED-WAVE-MODEL8K-LAUNCHES.csv).

Before another IQ2 specialization, retain the exact mixed-map/count envelope
and reproduce its wide-before-tail sequence. The selected
`Executor::RouteHints` already obtains `counts_host_` after its existing
`counts_ready_` event and passes it to `lie_qwen_route_prepare`. A separately
bounded diagnostic can record those existing CPU values without introducing
another GPU readback or synchronization. Such diagnostic timing is not PP/TG
evidence; do not infer the missing histogram from this trace.

The initial post-release collector exits1 because its frozen external checker
still names`0-profile-private-off-storage.json`, while the new first profile
is`0-profile-normal`. Its original checker, failed result and exit are retained.
All original owned retirement/KFD/boot/model/receipt checks had passed. A
separate read-only corrected checker now uses the shared
`tools/qualification/closed_case_storage.py` helper to enumerate all24 ordered
plan cases and require every saved storage snapshot to match both current and
frozen expected source state. Three CPU test groups reject16 faults, including
the obsolete name, missing/reordered evidence, changed state and symlinks.
The stronger external check passes; no original checker/reviewer/artifact is
rewritten and no model or benchmark is rerun.

All390 collected hashes, byte-identical independent frozen CPU replay
and two independent external owned PID/start/group/KFD/boot/model-stat/registry
checks pass. Original storage remains direct with zero new payload copy,
verification or scratch. No payload hash/mutation, remote build, installation,
tuning, global cache flush or foreign cleanup. Standing waived leases remain
[]/owner-waived-five-fds; no waived-lock claim or future grant. No new
128K/256K, active RAM-cache, concurrency, HTTP, MTP or task-quality result.
Broader P01/P02/P05 and the earlier ordinary-AR guard remain open.

Plan `d29abfba9dc93eb5f17d0cfea88dd89962377fbcabe941ce9db19d78bc1aec59`.
Strong `cc37ca8c17e42b807a8c8dbe2fe0220d492acd628f7c86eadabce4818f4286ee`.
Release `66ae0347ad49d9c97f9ca0aa8f33773cedb7ba8d26cbedaa706d136a2b44e8c4`.
