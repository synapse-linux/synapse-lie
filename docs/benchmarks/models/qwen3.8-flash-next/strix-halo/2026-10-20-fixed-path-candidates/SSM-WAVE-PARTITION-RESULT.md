<!-- SPDX-License-Identifier: MIT -->
# SSM same-tile wave partition: qualified negative result

R337 passes the complete numerical/graph/loaded-image gate, but latency rises from4.782103to5.457763ms per operator(+14.128941%).
All six measured pairs regress. The exact WM4/WN2 instance stays private;
native WM8/WN1 remains selected. No original-model performance run or new
normal selector follows. This rejects this tradeoff, not the whole P01 family.

|Round|First arm|Warmup|Native3calls ms|Candidate3calls ms|
|---|---|---|---:|---:|
|0|native|yes|14.2465181|16.5008202|
|1|candidate|yes|14.5446701|16.1945877|
|2|native|no|13.9772453|16.4038639|
|3|candidate|no|14.5738287|16.2740269|
|4|native|no|14.0931616|16.4714203|
|5|candidate|no|14.3693953|16.1333103|
|6|native|no|14.2972374|16.7271347|
|7|candidate|no|14.7669849|16.2299862|

Two declared warmup pairs remain separate; mean latency uses18 calls/arm
across six alternating measured pairs and three distinct weight/output banks.
Every event includes projection plus the native convolution boundary. All48
timed full-output comparisons pass; checks, transfer, archiving and post-main
HSA capture stay outside both timing arms. No slow sample is discarded.
[All eight timing pairs](SSM-WAVE-PARTITION-SAMPLES.csv).

The candidate changes only wave ownership at BM256/BN128/BK2/eight wave32,
with the native160-byte kernel ABI. Logical compute operand LDS requests
fall20% and static complete-entry LDS reads232->216, but VGPR220->237.
LDS49152bytes, zero scratch/spills,64static WMMA and original ordered K16
products remain. Source requests/instruction counts are not physical traffic;
no counter or occupancy measurement isolates why the candidate loses.
The current R335 profile prices this reached family at154.465ms/36calls;
these component results must not be pooled with historical timings to claim
a slowdown of the unchanged selected model.
[Design, native-code proof and CPU corrections](SSM-WAVE-PARTITION.md).

Eleven cases,22bit-identical full-array pairs,2,400,316,160compared bytes per
arm,44independent original-Q8/F16 encoded FP64 witnesses,22one-bit rejection
controls,19invalid bindings and three changed-input graph replays pass.
All required raw/history/Z/tail writes and untouched guards remain. Executed
row counts are1024/1025/1055/1056/2047/2048/2049; descriptor acceptance through
8192is not an8192GPU qualification. Captured graph functions exactly match
both audited mangled symbols/grid16x64/block256. Actual co-resident HSA image
bytes match the full audited image for both roles, with any storage suffix
explicitly retained. All23prior GPU bodies/metadata and11host entries stay exact.

Workload, frozen reviewer, exact independent saved-array CPU replay and
external keeper all exit0. All27artifact hashes verify;26metadata/image
artifacts are collected locally. Complete1,462,789,143-byte gzip remains
hash-bound on.157 and is independently CPU-replayed there, without a second
local raw-array copy. Thermal peaks in mC:{'amdgpu/temp1_input': 48000, 'k10temp/temp1_input': 79375}.
Strong closure/release and two independent external scans verify owned PID/
start/groups absent, KFD empty, boot/model metadata unchanged and registry
release exact. Ports/HTTP/model inference are outside scope. Leases=[] under
owner-waived-five-fds, no waived-lock acquisition/release/reacquisition claim
or future grant. Normal model binaries remain unchanged; MTP optimization
stays paused, P01/P02/P05 and2300PP/37AR remain open.

Plan `ff864350988a4beabbe1feee0ad6434f159e5eebcf3eba8cb7cf03c7f2369aa6`.
Strong `2adf0d2eac3953f34e219364705ec370311cc15cca1a127bf9dfc1b595520825`.
Release `7e9ab9c6052d3acf7bb3f30c109ea07a547079e7a1f439364cba353caabe9b5c`.
