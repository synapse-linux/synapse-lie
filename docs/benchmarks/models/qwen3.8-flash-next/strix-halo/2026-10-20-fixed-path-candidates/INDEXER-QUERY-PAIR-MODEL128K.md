<!-- SPDX-License-Identifier: MIT -->
# Shared paired-query indexer: full128K evidence and remaining performance gate

The exact original-model scorer is faster in all13selected profile cells,
8K..32K: complete score+mark latency changes from-35.044%to-14.043%, summed
-21.563%. All624paired launches, native fallback elsewhere and native decode
counts pass. Actual HSA-loaded native/candidate ELF images match frozen bytes.
This preserves the positive implementation; normalR223 remains selected.

The unprofiled model measurements are heavily confounded by process/readiness
variation. Selected-cell PP means are2positive/11negative; AR0positive/13negative.
All four samples per depth and adjacent pairs are retained. Large changes also
occur where the paired scorer is never selected:2K+48.108%and4K+65.462%PP.
Those cannot be scorer gains. No minimum-gain threshold rejects the positive
GPU result, and no fitted context policy or normal promotion is inferred.

## Measurement contract and retained interruption

Unchanged `synapse-lie-bench --suite corpus-walk-core`, `core-corpus-walk-v2`:
physical2K..128K in2048steps, PP2048/chunk2048/TG128, C1ordinaryAR,noMTP,
ctx262273/YARN2,RAM0/liveOFF/SSD0, exact carried prefix snapshots. Same saved
diagnostic executable OFF/ON; two full warmups then four ABBA processes.
Inputs and every128-token output witness match at all64depths. This is the
diagnostic shared caller, not a direct comparison of the normal R223 binary.

R236 retains actual exit1: its frozen98C guard stops the candidate profile at
98.125C after49points. All six unprofiled walks and control profile exited0.
The original frozen whole-scope review did not run and is not reported passed.
All79hashes and independent external retirement/release verify. A separate
completed-walk projection retains every original input/output/cache/warmup
check, validates384unprofiled jobs, and leaves the original failed status intact.

R238 completes exactly two fresh full128K/TG1 profiles under the owner's100C
limit. No unprofiled sample is repeated or discarded. Its new128jobs, review,
launcher and identical independent local replay exit0;43new artifact hashes
verify. Thus512jobs support the joined qualification, while the older failed
profile and its partial results remain separate evidence. Observed R238 CPU/
GPU peaks are97.750/85.000C. No task-quality, MTP or concurrency qualification.

## Complete unprofiled model measurements

|Context|Control PP t/s|Candidate PP t/s|Change|Control AR t/s|Candidate AR t/s|Change|
|---|---:|---:|---:|---:|---:|---:|
|2K|832.010|1232.275|+48.108%|27.7802|27.5609|-0.789%|
|4K|779.698|1290.104|+65.462%|27.6583|27.5214|-0.495%|
|8K|763.050|1329.768|+74.270%|27.6250|27.3556|-0.975%|
|16K|1377.973|942.307|-31.616%|27.7170|27.6556|-0.222%|
|32K|1151.887|941.748|-18.243%|27.4133|27.2842|-0.471%|
|64K|824.149|1216.265|+47.578%|27.2484|27.2410|-0.027%|
|96K|817.565|1160.015|+41.887%|26.8918|26.8780|-0.051%|
|128K|874.723|861.618|-1.498%|26.5862|26.5965|+0.038%|

[All64depths, both samples and both adjacent pairs](INDEXER-QUERY-PAIR-MODEL128K.csv).
Different depths are different next corpus chunks, not64repetitions. The large
means are observations, not causal kernel speedups. Selected AR means range
-5.789%to-0.112%; these guard losses are retained and require a matched followup.
The short historical normal R223 rates must not be pooled with these processes.

## Separate launch and cost qualification

|Context|Pair selected|Control score+mark ms|Candidate ms|Target change|Total PP kernel delta ms|Other kernel drift ms|Control inter-kernel gap ms|Candidate gap ms|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|2K|no|0.000000|0.000000|n/a|+6.715983|+6.715983|18.501|1064.191|
|4K|no|21.567282|21.495242|-0.334%|+1.014660|+1.086700|17.889|831.907|
|8K|yes|24.334053|15.806351|-35.044%|-16.889302|-8.361600|30.049|838.527|
|16K|yes|29.664443|22.079467|-25.569%|-11.790061|-4.205085|37.979|636.385|
|32K|yes|39.384142|33.853533|-14.043%|+4.754139|+10.284748|72.285|502.033|
|64K|no|63.670367|64.156145|+0.763%|-2.981678|-3.467456|146.515|598.608|
|96K|no|89.862526|90.403190|+0.602%|+2.232803|+1.692139|132.195|695.714|
|128K|no|117.874485|117.405342|-0.398%|-0.457171|+0.011972|683.470|588.474|

At every depth, `target_delta + other_kernel_delta = total_kernel_delta`
exactly. Full symbol ledgers and all intervals are retained in the JSON and
[profile CSV](INDEXER-QUERY-PAIR-MODEL128K-PROFILE.csv). Normalized prefill counts and every decode
count match; each selected depth has48paired score calls and48native marks.
No pair launches in decode or outside8K..32K. The2K bypass has no score/mark.

The gap is prefill span minus the kernel-interval union. It reaches1064.191ms
in the candidate's2K native path versus18.501mscontrol, while kernel sums
differ by only6.716ms. These intervals are not explained by scorer compute;
they can contain untraced copies and host/data waits, so they are not declared
pure GPU idle or causally assigned to a syscall. Independent R236 first-point
preparation counters also differ substantially and explicitly overlap compute.
The separate profiles cannot be subtracted from unprofiled PP timings.

The actual captured ELF sizes are101728/91360bytes; complete image hashes,
function/ABI/resource preservation and parent numerical qualification remain
bound. Queries/scores stayF32, pooled keys stayoriginalF16, the per-head tree,
stable ranking/lowest-index ties, causal boundaries and native mark are unchanged.

## Closure and decision

R236 strong `9c8f62b4a929c30f672f5303cc1c2f50bad50b09f647b5bf116ff8fba71542d6`;
release `5aa98995ebe5f98cd04d57ba95f5bca59c774154ec783d3ec353add0ffacace4`.
R238 strong `878390ea658e05545a32857d354779ee78d44c755c42007ce17eaa20d877560c`;
release `5e4bc86bba83aae6f8db6afa8bb1e66696e7a68241f8f71b87b1cdf9b7f5d788`.
Independent external checks find owned PID/start/groups absent in two scans,
KFD empty, matching boot/model metadata/registry receipts. Ports are outside
both scopes; none are claimed verified free. Original-FD/GLM-off waivers apply,
without held/released-lock claims. No owned GPU job, waiter, reservation or
future grant remains. No model modification, remote build/install, tuning,
cache eviction or foreign cleanup occurred.

Keep the positive kernel and normal R223 fallback; do not promote this caller
until model/ordinary-AR guards and readiness variability are resolved. R237's
lower-register carry remains a distinct unmeasured private preparation.
All16proposal families and2300PP/37ordinaryAR objectives remain open.

[Portable result, original failure, all samples and exact ledgers](../../../../../development/validation/qwen-indexer-query-pair-model128k-2026-10-22.json).

![All samples and separate attribution](INDEXER-QUERY-PAIR-MODEL128K.svg)
