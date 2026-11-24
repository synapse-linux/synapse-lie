<!-- SPDX-License-Identifier: MIT -->
# Exact HC normalized view: original-model confirmation through128K

R222 completes512original-Qwen-Q2 jobs. Frozen review, identical saved-data CPU
replay, all83artifact hashes and independent external retirement pass.
The control is the retained unchanged R201 executable; the candidate is R220.
The comparison covers the new host handoff as well as the GPU operator.

## Benchmark contract

`synapse-lie-bench --suite corpus-walk-core`, contract `core-corpus-walk-v2`.
C1 ordinary AR, PP2048/chunk2048/TG128, physical2K..128K at2048-token steps,
ctx262273/YARN2, RAM0/liveOFF/SSD0 and unchanged exact prefix snapshots. Same
physical IDs and native128-token output witness at every depth. Two complete
process warmups are retained separately; four measured processes follow ABBA.
There are two samples per arm/cell, with equal-work/summed-time rates. No slow
sample is excluded. Each depth is the next corpus chunk; it is not64repetitions.

## Unprofiled measured performance

|Context|Original PP t/s|HC view PP t/s|Change|Original AR t/s|HC view AR t/s|Change|
|---|---:|---:|---:|---:|---:|---:|
|2K|1070.789|1329.149|+24.128%|27.6409|27.7799|+0.503%|
|4K|1023.766|1319.786|+28.915%|27.7760|27.7804|+0.016%|
|6K|1025.055|1295.842|+26.417%|27.7869|27.5075|-1.005%|
|8K|1005.649|1326.210|+31.876%|27.7645|27.7541|-0.037%|
|16K|1009.434|1352.536|+33.989%|27.7193|27.7076|-0.042%|
|32K|1000.345|1335.126|+33.467%|27.5701|27.5559|-0.051%|
|64K|1135.782|1141.151|+0.473%|27.2589|27.2725|+0.050%|
|96K|1207.851|1241.620|+2.796%|26.8607|26.9200|+0.221%|
|112K|1277.702|1260.350|-1.358%|26.7547|26.7769|+0.083%|
|128K|887.448|1186.868|+33.739%|26.6183|26.6294|+0.042%|

[All64cells, both samples and both adjacent pairs](HC-Q8-NORMALIZED-VIEW-128K.csv).

PP: 51 positive and 13 negative cell means; 40 cells have both adjacent pairs favorable, 4 have both unfavorable. Observed ranges are entirely above control in 1 cells and entirely below in 1. These ranges are not confidence intervals.

AR: 48 positive and 16 negative cell means; 33 cells have both adjacent pairs favorable, 3 have both unfavorable. Observed ranges are entirely above control in 25 cells and entirely below in 3. These ranges are not confidence intervals.

The2Kcontrol samples are1633.784and796.366t/s; the candidate samples are
1654.508and1110.725t/s. The first matched pair improves about1.27%, while
the much larger paired difference in the slower processes is not an isolated
kernel effect. The control itself changes by more than a factor of two.
The combined PP mean therefore must not be presented as a24%HC speedup.
Likewise, the entire-walk PP aggregate is not the causal gain of this change.
The separate GPU target below improves9.761%in aggregate; total PP kernels
improve1.380%. R221 previously measured the smaller1.165..1.490%whole-model
gain at2/4/6/8K. File-page history remains uncontrolled here; R215 measured
residency/readiness separately, but this window cannot assign its per-cell
stalls to a specific syscall or causally subtract those older observations.

The6Kcandidate AR samples are27.8051and27.2162t/s against27.7839and
27.7899control; the negative mean is retained. At8Kboth candidate samples
are slightly below the observed control range, giving-0.0374%. Unchanged
device dispatch does not establish zero host cost. The normal delivery gate
includes these short-depth AR guards; no silent no-regression claim is made.

The entire mixed-depth corpus walk has core aggregates of
PP 1098.701 to 1287.269 t/s and AR 27.2201 to 27.2292 t/s.
These divide all useful tokens by summed core phase time across the walk; the
per-depth table remains authoritative for variation and tails. Loading, prefix
snapshot/restore and total process wall time are not silently counted as GPU
compute; raw command/phase records retain those separate boundaries.

## Independent TG1 launch and cost attribution

Two additional complete walks profile64depths each. They establish actual
launch and kernel interval costs, independently of the TG128 throughput runs.
Every depth has48new producer/down/mixer triplets,144target calls; the new
entries never execute in decode. All other normalized prefill counts and the
full decode count maps match the native control at every depth. Complete
physical inputs and first-output witnesses also match. The independent report
checks both exact embedding geometries, beyond the frozen walk parser.

|Context|Original complete HC ms|HC view ms|Latency change|Target delta ms|Total PP kernel delta ms|Other kernel drift ms|
|---|---:|---:|---:|---:|---:|---:|
|2K|167.759313|152.921032|-8.845%|-14.838281|-7.819137|+7.019144|
|8K|168.770768|152.594113|-9.585%|-16.176655|-6.178188|+9.998467|
|16K|170.059375|152.953948|-10.059%|-17.105427|-3.488079|+13.617348|
|32K|171.330706|152.291357|-11.113%|-19.039349|-26.823835|-7.784486|
|64K|169.834611|152.552395|-10.176%|-17.282216|-18.909086|-1.626870|
|96K|169.813215|153.221295|-9.771%|-16.591920|-35.776767|-19.184847|
|128K|168.977389|151.940206|-10.083%|-17.037183|-30.330996|-13.293813|

The complete HC target is faster in 64/64profiled cells. At each depth,
target delta plus every other named kernel delta exactly equals the total
kernel-sum delta. The JSON retains all64named ledgers and the whole-walk
ledger; the [profile CSV](HC-Q8-NORMALIZED-VIEW-PROFILE-128K.csv) retains every
depth, interval gap and remaining drift. No causal subtraction from the
separate unprofiled runs, or physical SSD/DRAM bandwidth, is inferred.

## Numerical and ownership scope

This removes the normalized F32 global store at48reached boundaries and
reconstructs the same F32 multiply tree at the original up/mix consumer. Both
F32 rounding points are explicit. Original F16 down/SiLU input and native
F32/F16/Q8 publications are preserved. R218/R219 full-array, asymmetric, alias
and graph qualification remains bound to the exact loaded new numerical bodies.
There is no new precision conversion, changed weight file or reduction order.

The shared C17 one-use ticket binds all16spans and existing half-stage identity.
Producer failure is sticky; mismatch/error cannot fall back to the omitted F32
publication. The real shared normalized/mixed half arena retains its ordered
read-before-overwrite lifetime. Native decode/MTP/batch/trace/steering and other
shapes keep their original route. Original numerical body/ABI/resource module
multisets are unchanged; only the two qualified entries are added.

The original reference and diagnostic/normal host frames differ. Static initial
stack reservation grows256/528/80bytes across the three relevant host methods.
That is a footprint observation, not measured CPU latency or proof of an AR
regression. The actual original-reference AR guards above remain visible.

## Closure and delivery status

Strong closure SHA256 `0784a5c981fd9bbf455870d178d133046b487661302798a365b6c67af48c1b6d`;
release SHA256 `b7c1519d56dd6720a7eec9495adafeff1ba111e0e2fba2f9387c363b39e004f6`.
Independent external checks verify two empty owned PID/start/group scans, KFD,
ports, boot, exact plan/strong/release/registry identity and unchanged model
metadata. The original-five-FD waiver is explicit; no waived lock is claimed
held or released. No owned job, waiter, reservation or future grant remains.
Observed remote peaks: CPU98.000C, GPU86.000C.

All favorable measured results are retained without a minimum gain cutoff.
The normal R223 shared bench/server caller is prepared with the identical
entire qualified numerical module. Its fresh actual-model normal-mode launch
and delivery disposition remain separate gates; this report alone does not
promote a normal product or close P05, the16proposal families, task quality,
MTP,256K or C2–C8qualification. No context threshold is fitted to this corpus.

[Portable full result and raw spreads](../../../../../development/validation/qwen-hc-q8-normalized-view128k-2026-10-22.json)

![All measured cells and separate profile attribution](HC-Q8-NORMALIZED-VIEW-128K.svg)
