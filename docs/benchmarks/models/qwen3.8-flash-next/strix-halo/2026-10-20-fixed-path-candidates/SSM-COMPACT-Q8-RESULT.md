<!-- SPDX-License-Identifier: MIT -->
# Compact original-Q8 SSM: qualified component result

R360complete projection+native convolution latency 4.768297to5.083800ms
(+6.616690%),0/6 favorable measured pairs. The exact private
BK2compact operand instance stays unselected. No original-model performance
run, selector or default change follows a negative component result. This
does not reject all compact layouts, larger K stages or broader P01work.

|Round|First arm|Warmup|Native3calls ms|Compact3calls ms|
|---|---|---|---:|---:|
|0|native|yes|14.3923292|15.3888254|
|1|candidate|yes|14.3716488|14.9788742|
|2|native|no|14.2329731|15.4431829|
|3|candidate|no|14.2565718|14.8709574|
|4|native|no|14.0552568|15.3775854|
|5|candidate|no|14.4144878|14.9065561|
|6|native|no|14.2492132|15.7975750|
|7|candidate|no|14.6208429|15.1125507|

Two declared warmups and every slow sample remain. Measured latency divides
all six alternating pair totals by18calls/arm, using three distinct weight/
output banks. Events include projection and original convolution boundary;
full-array checks, copies, archiving and post-main image capture are outside
both timing intervals. [Every timing pair](SSM-COMPACT-Q8-SAMPLES.csv).

Native BM256/BN128/BK2/WM8/WN1/eightwave32, global code/scale fetch ownership,
K16ordered products, B staging and convolution stay unchanged. Original Q8
codes and half scales stay compact in LDS, with the same half reconstruction
at consumers. Compiled LDS49152to36864bytes/VGPR220to215/zero private bytes
and scratch packets/64WMMA; full instruction packets3877to3975. These static
properties do not establish physical traffic, occupancy or the cause of
the measured regression. In particular, lower LDS does not alone imply speed.
[Source/compiler preparation](SSM-COMPACT-Q8-PREPARATION.md);
[complete qualifier and rejecting CPU oracles](SSM-COMPACT-Q8-QUALIFIER.md).

All11cases/22bit-identical full-array pairs/44encoded FP64witnesses/
22one-bit rejection controls/19invalid bindings/3changed-input graphs and
48timed full-array comparisons pass. 2,400,316,160bytes/arm are compared.
Required QKV/history/Z/tail stores and untouched guards remain. Executed rows
are1024/1025/1055/1056/2047/2048/2049; descriptor support is not extra GPU evidence.
Diagnostic graph4nodes/34explicit arguments/3edges and actual timing graphs
12nodes/102arguments/10edges bind every function, raw argument, grid/block and
bank. Native projection ABI160bytes, compact64; boundary7explicit arguments/
44semantic bytes and304byte full metadata with hidden HIP launch fields.
Actual co-resident HSA bytes match both expected roles. All23native device
bodies/ABI/resources and11public host entries remain exact.

Fixture/frozen review/driver/collection/exact saved-array CPU replay/external
checker exit0. All27artifact hashes verify;26metadata/image artifacts
are collected locally. Full1,462,789,143-byte GZip stays retained/hash-bound
on.157and is replayed there with GPU visibility masked, before/after hash
verification and bounded CPU/thermal limits. No local full-array copy claim.
Thermal peaks in mC:{'amdgpu/temp1_input': 42000, 'k10temp/temp1_input': 78500}. Strong/release and two independent
external scans verify own PID/start/groups absent, empty KFD, unchanged
model/boot metadata and exact registry tail. No assigned ports/HTTP, model
inference, payload hash/mutation, build/install/tuning/cleanup or future grant.
Leases=[]/owner-waived-five-fds; no waived-lock ownership/release/reacquisition
claim. Normal R334unchanged; MTPpaused and2300PP/37AR goals remain open.

Plan `397fb55222b876ac5a6db6c71c99d8ddf20da59143effc3993f2bfad8baa4987`.
Strong `92f22822689f0a789de309572fed2da7d9e3c4ec46db7be45971da58e145d5c8`.
Release `ea8e4d8e4f1ca129cddd4691859fff84ff1273235dc312adc6df849d7c237f42`.
