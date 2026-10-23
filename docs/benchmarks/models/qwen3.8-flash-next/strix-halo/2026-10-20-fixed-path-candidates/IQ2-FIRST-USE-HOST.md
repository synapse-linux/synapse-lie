<!-- SPDX-License-Identifier: MIT -->
# IQ2 first-use host API diagnostic

R257 completes six original-Qwen-Q2 fixed2K C1 AR corpus-walk commands,
PP2048/TG1,ctx262273/YARN2,RAM0/liveOFF/SSD0. Same unmodified R252 numerical
module in OFF/ON plain pair and link-observed ABBA. No rocprof,extra device
operation or synchronization. Frozen review,68hashes,identical CPU replay and
external closure pass. Actual input/output IDs and normalized host launches match.

|Case|Core PP elapsed ms|First target launch host API ms|Remaining47 median us|
|---|---:|---:|---:|
|plain-control|1234.703|—|—|
|plain-candidate|1229.733|—|—|
|host-control-a|1232.439|0.007469|2.040|
|host-candidate-a|1228.403|0.234954|1.910|
|host-candidate-b|1235.990|0.179466|2.020|
|host-control-b|1234.610|0.012030|2.030|

The R253large first-point slowdown is not reproduced here. The observed first
candidate launch host spans0.179..0.235ms,not the hundreds of ms in those older
samples. This does not establish module loading as that cause,or categorically
exclude intermittent loader/runtime delays. The single-point TG1 diagnostic also
omits the first-point checkpoint capture branch/full128K process history; do not
pool these results with R253or call it a throughput fix.

The C17 recorder preserves actual API arguments/returns,records exact PIE base
and kernel registration offsets,and writes only after unchanged main returns.
All48newcalls replace48nativewide calls; both Embed phase boundaries share the
same host thread. The ledger firstAPI+other47targetAPIs+otherobservedAPIs+
unobserved spans closes each prefill host region exactly. These gaps include GPU
execution and unwrapped APIs,and are not pure CPU/offCPU time. No GPU duration
or internal loader attribution is provided by host API duration.

Context-specific selection remains valid in a shared phase/shape/physical-
frontier policy. Preserve positive envelopes,but qualify switching boundaries
and the first selected use. NormalR223remains selected; MTPoptimizationpaused.
[All observations](IQ2-FIRST-USE-HOST.csv).

Plan`dda1e204f67b8fbd0c05e670516725ee494040c95742e56df30235aca95d49f8`.
Strong`e622e53c3aa2a3eb9897803ef994c0bb7cd28e4444b45508207db37151485bdc`;
release`fe2774e829044fecba34303722d5faebb8005a31427ab8e66c4901af4aa3230d`at`2026-10-23T02:09:51.143333+00:00`.
Two external owned scans/KFD empty,boot/modelstat/exactregistry match. Standing
originalFD/GLM-off waivers apply without lock claims. No owned GPUjob/waiter/
reservation/futuregrant,no remote build/install/modelhash/mutation/tuning or
foreigncleanup. Initial local non-PIE guard failure remains; actual PIE binding
passes before this window. No taskquality or normal performance admission.
[Portable result](../../../../../development/validation/qwen-iq2-first-use-host-2026-10-23.json).
