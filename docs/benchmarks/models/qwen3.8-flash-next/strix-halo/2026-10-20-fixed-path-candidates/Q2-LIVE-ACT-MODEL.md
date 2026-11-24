<!-- SPDX-License-Identifier: MIT -->
# Q2 live activation stores — original-model R176 comparison

The internal candidate executes correctly in the intended shared-core route,
but this comparison does not establish a stable full-envelope prefill benefit.
It remains diagnostic-only; the selected normal R165 build is unchanged.
The small positive6K cell is retained. No minimum percentage discards it,
and no selector tied to this benchmark checkpoint is introduced from four
prompt-dependent means. Other contexts, inputs and per-pair spread matter.

## Fixed comparison

Eight original Qwen Q2 C1 AR corpus walks use the same2048/4096/6144/8192
physical prefixes,PP2048/chunk2048/TG128,context capacity262273,cache RAM0,
live-session cache OFF,SSD0,exact core checkpoints and identical buffered rowIO.
The executable is `synapse-lie-bench --suite corpus-walk-core`; the existing
core-corpus-walk-v2 accounting and all flags are unchanged. No MTP in performance
arms. Four samples per arm follow control/candidate/candidate/control then
candidate/control/control/candidate. No sample is removed. Rates aggregate actual
tokens divided by summed phase time, not arithmetic means of rates.

Control is the selected normal R165 binary SHA
`a63415bf1d5167268c8765e973e1d39f7f278ed35263064a91a3a5971ab43777`. Candidate R175 SHA
`00d6c843cafc4c1dcf5e4113014205349a0cc917cf9611684dc3f1f5d452b3ba` differs only in shared-host Q2 diagnostic wiring
and the exact component-qualified live-store instance. All1234parent device
functions remain identical. The same changed archives/fatbin serve bench/server;
this is not an HTTP serving qualification. Only candidate commands set the
private `LIE_DIAG_Q2_LIVE_ACT=1` override. Normal compilation remains OFF.

|Physical context|Control PP t/s|Candidate PP t/s|PP change|Control AR t/s|Candidate AR t/s|Favorable PP pairs|
|---:|---:|---:|---:|---:|---:|---:|
|2048|1665.401|1662.342|-0.1837%|28.2578|28.2667|1/4|
|4096|1568.406|1566.525|-0.1199%|28.2534|28.2563|1/4|
|6144|1541.383|1541.826|+0.0288%|28.2708|28.2769|3/4|
|8192|1523.763|1522.766|-0.0654%|28.2565|28.2510|1/4|

AR dispatch is unchanged; its small differences are guard observations rather
than decode optimization gains. Adjacent PP pairs are:

|Context|A then B|B then A|B then A|A then B|
|---:|---:|---:|---:|---:|
|2048|-0.3621%|-0.2375%|-0.2209%|+0.0856%|
|4096|-0.3866%|-0.0088%|+0.0270%|-0.1116%|
|6144|-0.0300%|+0.0961%|+0.0007%|+0.0483%|
|8192|-0.0893%|-0.1122%|-0.0869%|+0.0265%|

The portable record retains every raw point,rate,time,order and observed range.
The candidate is negative in three aggregate context cells; the positive6K cell
has three favorable pairs out of four. These observations are preserved without
a significance claim or an inferred cache/clock cause. Kernel-only stage
measurements are not substituted for these unprofiled model rates.

## Actual selection, unchanged paths and numerical checks

All39 original-model jobs pass the frozen reviewer:32 unprofiled AR jobs,
four separate MTP functional jobs and three diagnostic2K/TG1 jobs. Physical IDs
and all same-input output IDs are exact, including128-token AR and cold/hot MTP
outputs. This verifies the retained numerical comparison, not task quality.
Both MTP arms show actual drafted/accepted tokens and an automatic RAM prefix
hit on the second request. No MTP timing or optimization claim is made.

The AR traces contain48native versus48candidate Q2-down launches,256threads,
20feature blocks and nonempty routed tile grids. No native/candidate mixing is
allowed within the chosen prefill arm. Every other prefill kernel count is
identical and both decode inventories are identical. No candidate occurs in
decode. The MTP trace contains48native Q2-down launches and zero candidate
launches, checked independently again after collection. MTP HC/Q8 exclusions
also remain intact. Actual loaded binary/module identity is bound by the staged
SHA,full static audit and exact selected kernel name/geometry in the trace.

## Profile closure, separate from throughput

One separately profiled2K/TG1 sample per AR arm gives Q2-down kernel sums
147.698566->147.390651ms (-0.2085%). This is a diagnostic observation only.
The complete prefill kernel ledger closes exactly:

|Contribution|Candidate minus control ms|
|---|---:|
|Q2-down target|-0.307915|
|All unchanged kernels together|-2.556288|
|Total kernel time|-2.864203|
|Inter-kernel gap|+0.548449|
|Phase span|-2.315754|
|Kernel-ledger residual|0|

Most of the profiled kernel-time difference is in unchanged kernels. This ledger
therefore supplies no causal explanation for unprofiled throughput and does not
turn the small target difference into an end-to-end speedup. No achieved memory
bandwidth,occupancy ceiling or clock cause is claimed.

## Retention and closure

The actual frozen-plan stage/executable roundtrip and15bad scope/stage inputs
pass CPU fixtures. The reviewer accepts a transformed positive protocol and
rejects17deliberately wrong records,including wrong physical IDs,outputs,PP/cache/
MTP accounting,chunk,missing selection,mixed fallback,wrong launch geometry,
duplicate/missing dispatch and MTP leakage. These fixtures are not GPU evidence.

All13 command groups,remote independent review,keeper and exact local reviewer
replay exit0. All126 collected artifact hashes verify. Local replay also confirms
native MTP Q2 selection. Two external owned PID/start/group scans are empty,
KFD is empty,model metadata unchanged and registry tail matches release.
Standing original-FD/GLM-off owner waivers apply; no held-five-FD claim. No
model hash/conversion/mutation,remote build/install/tuning,foreign cleanup,
benchmark/Harbor patch or future grant. No following window is frozen/admitted.

Plan `26b6a68b6b727493b6368aefa6f061d11410fbaed1b4270f5f60cfadee756864`; strong
`b29a260809bcf5aa9a8e4e8cca293ece948fd02728b93bc5525ddaa9d49e0f53`; release
`cb360de9ee6b421588aa459b756c47b7c5cb49fcd109aab33b9ddc58c61722de`.

[Portable comparison](../../../../../development/validation/qwen-q2-live-act-model-2026-10-21.json).
[Component qualification](Q2-LIVE-ACT.md).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r176-q2-live-act-model/`.
The wider P04 policy,other P01–P07/R01–R04 proposals,broad current-composition
256K/concurrency/HTTP checks and2300PP/37AR objectives remain open. MTP
optimization stays paused.


## Re-attribution of the unchanged selected parent

The retained R176 control2K/TG1 trace classifies100%of kernel time. This is a
profile-cost ranking,not an unprofiled t/s table or a memory-ceiling estimate.
The F16 family name describes matrix operands/compute,not checkpoint storage:
the dominant stacked SSM projection still reads original Q8_0 weights.

|Family|Kernel sum ms|Share|
|---|---:|---:|
|routed experts and preparation|378.530|30.549%|
|dense F16 matrix projection|341.367|27.550%|
|HC projection and mixing|290.924|23.479%|
|GDN PLE recurrent state|123.726|9.985%|
|attention and indexer|43.057|3.475%|
|Q8 dense projection|42.655|3.442%|
|Q8 activation quantization|5.431|0.438%|

Largest concrete variants are Q8_0/F16 stacked SSM input149.279ms/36calls,
Q2-down147.699ms/48calls and wide IQ2 paired projection136.803ms/48calls.
The next mechanism must address this preserved reached-path ranking. Prepared
expanded F16 SSM weights are already implemented and tested in R57(+18.219%
complete latency); they must not be relabelled as an unimplemented new idea.
Those historical results do not veto different decoded-fragment delivery or
projection/writeback designs,but such a design must identify its changed
reader/consumer contract before adding another variant. No follow-up GPU run
is inferred from this attribution. Source-requested byte counts are not actual
DRAM bytes or achieved bandwidth.
