<!-- SPDX-License-Identifier: MIT -->
# HC normalized-row register delivery qualification — October24

R325 compares the selected native fused HC MoE/normalization/next-injection
operator with the private register-even delivery candidate. Both are one
kernel, preserve the four barriers, F32 rounding/reduction, existing F16
publication and exact in-place injection. This is a synthetic fixed-operand
component result, not model PP/TG, task quality or a normal default.

|Metric|Selected native|Register-even candidate|
|---|---:|---:|
|Mean complete operator ms|1.934437414|1.797384083|
|Static LDS bytes|41472|20992|
|ELF VGPR count|92|91|
|ELF SGPR count|38|38|
|Private segment bytes|0|0|
|ELF-bounded instruction packets|2833|2945|
|Block barriers|4|4|

Latency change **-7.084919%**, all6 measured pairs favorable.
The two declared warmup pairs and all six measured pairs remain in the CSV;
slow samples are retained. Each timing arm contains two complete continuations
inside HIP events; resets, transfers, array checks, graph/HSA inspection stay
outside. Eager and changed-input graph execution are independently verified.

|Measured pair|Native ms|Candidate ms|Latency delta|
|---|---:|---:|---:|
|1|1.936493995|1.784077525|-7.870743%|
|2|1.933714030|1.843356490|-4.672746%|
|3|1.938434005|1.796257495|-7.334607%|
|4|1.929794550|1.757318495|-8.937535%|
|5|1.933653950|1.835216520|-5.090747%|
|6|1.934533955|1.768077970|-8.604449%|

[All timings, including warmups](HC-MOE-REGISTER-EVEN-SAMPLES.csv).

All96 complete output-array pairs match the current native body bitwise,
737856 independent FP64 witness values pass, with guards, zero/tail cases,
used1/10/32, rows16/17/95/96/127/128/2047/2048/2049, two continuations and three
changed-input captured graphs. Each graph binds its distinct actual function.
The actual original-model router513 stride is recorded in every fixture case;
the checker rejects substitution of257 and preserves the historical default.
The full saved raw arrays are independently CPU-replayed identically after
closure; all27 artifact hashes verify. The1669204888-byte gzip stays on the
target,26 artifacts local. Raw arrays are not claimed collected locally.

Post-timing HSA inspection binds the full co-resident native/candidate image
to the audited bytes. The ordinary module preserves all21 original HC bodies;
the private image preserves ten native bodies and adds one. The linked image
has the same11 bodies/resources. No global tensor payload is removed: this
candidate reduces only normalized-row LDS publication/consumption. Static
metadata and the weight-payload proxy do not establish occupancy or a DRAM
ceiling. [Preparation and typed byte budget](HC-MOE-REGISTER-EVEN-PREPARATION.md).

Workload/frozen review/independent full-array replay exit0. Strong closure,
release and two external owned PID/start/group scans pass; KFD empty, ports
free, model/boot unchanged and exact registry release. Standing five-FD waiver:
leases=[], no acquired/held/released/reacquired waived-lock claim. No original
model inference/hash/mutation, remote build/install/tuning, foreign cleanup,
waiter/reservation/future grant. Actual shared-model caller/launch and model
performance remain the next gates; the candidate is not selected by the model.

Plan `fa79a1efcd133e9c73169137d55843250c30d2d2282338a3fd24d7eddb56d1a3`.
Strong `4a76d91d31889ab4f1d87ee659ecae0c2dd2c313cfa4e5ebdb6f88e946e269d7`.
Release `fd44a8ba545a62054a9764cf7581b62beb30557d396590389a6ae4d4fc9d0e3c`.
