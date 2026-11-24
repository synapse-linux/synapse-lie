<!-- SPDX-License-Identifier: MIT -->
# Normal automatic HC Q8 register delivery — R362

R361normal automatic delivery is accepted for optimized gfx1151 ordinary
C1PP2048/chunk2048 within the retained2K..256Kphysical-frontier envelope.
R362compares retained R334normal against R361normal, without any HCoverride.
Both retain existing IQ2wide and MoEHC defaults, direct original table,
capacity262273/YaRN2/TG128/RAM0/liveOFF/SSD0/noMTP. Temporary prefix snapshots
stay outside PP/TG and inside whole-job time. Eight processes:two separate
2K/TG1diagnostic traces,two whole-process8K warmups,four ABBA measured walks.
All26frontiers(16measured/8warm/2diagnostic)remain; every physical/native128-ID
output vector matches. No benchmark algorithm or numerical precision change.

|Context|R334 PP t/s|R361 PP t/s|PP delta|R334 AR t/s|R361 AR t/s|AR guard delta|
|---|---:|---:|---:|---:|---:|---:|
|2K|1671.201|1681.606|+0.623%|27.736|27.736|-0.002%|
|4K|1569.983|1573.997|+0.256%|27.753|27.755|+0.005%|
|6K|1545.372|1555.452|+0.652%|27.775|27.760|-0.053%|
|8K|1528.822|1537.336|+0.557%|27.761|27.778|+0.061%|

Rates divide total actual new tokens by total phase time. All8adjacent PP
pairs improve; no arbitrary minimum-gain veto or excluded slow sample.
ARmeans have mixed signs(-0.0529..+0.0611%); retain every signed pair and
prior R335/R354/R355guard. Unchanged decode counts/bodies do not prove causal
ARgain, equivalence or a zero-overhead guarantee. This is prefill delivery.

[All24unprofiled observations including8warmups](HC-Q8-REGISTER-EVEN-NORMAL8K.csv);
[all48matched target calls](HC-Q8-REGISTER-EVEN-NORMAL8K-LAUNCHES.csv);
[complete signed profile kernel ledger](HC-Q8-REGISTER-EVEN-NORMAL8K-PROFILE.csv).

Actual automatic launch:48native HC Q8producers become48register-delivery
producers; all other prefill/decode counts and geometries remain exact.
Target sum in this single diagnostic pair:62.739909to54.823324ms(-12.618%).
Kernel/overlap/gap/span delta closes exactly. This trace is not an unprofiled
throughput sample, dynamic occupancy/physical-bandwidth measurement, or a
cause claim for all timing changes. Actual post-main HSA images match full
expected R334/R361bytes in every case. R361preserves all1239native function
bodies/ABI/resources and32whole images, adding the exact R352producer.
[Source/build/C17/ASan-UBSan-LSan gates](HC-Q8-REGISTER-EVEN-NORMAL-BUILD.md).

[R357same-private full2K..256Kenvelope](HC-Q8-REGISTER-EVEN-MODEL256K.md)
remains qualified:128positive PPdepth means,126both adjacent pairs positive,
with two small negative pairs retained. New automatic delivery is measured
here through8K; the normal C17selector retains the entire qualified range,
not a fitted cutoff. Normal MTP/decode/batch/vision/steering/trace/unsupported
context fallbacks stay; those features are not newly GPU-qualified here.
Broader P01/P02/P05/R02/P07,active-cache256K,serving/task quality,concurrency
and2300PP/37AR remain open. MTPoptimization remains paused.

All148collection hashes, exact unchanged frozen CPU replay, owned strong
closure/release and two independent external PID/start/group/KFD/model/boot/
storage/registry checks pass. No ports assigned or assessed. First collection
exits1on an SSHconnection timeout before any archive byte; failed empty
archive and stderr are retained. Bounded read-only reconnect confirms the
same boot/empty KFD, then unchanged collector retry exits0. No model restart.
No payload hash/copy/mutation, remote build/install/tuning/global cache flush
or foreign cleanup. Leases=[]/owner-waived-five-fds; no waived-lock acquisition,
holding/release/reacquisition claim, deployment or future grant.

Plan `b005b15ad63616f787fcd45328626d43e2ffd51a7ca269546fd42a5be02724ca`.
Strong `dbd6260b140f9aeabc2b898978049a10f4ae4985a64f1beb612461cd3eac765d`.
Release `376bb3ed08299c642920ffffa1eb79507227a55fffcf2c8637ed40e0b4d18ec7`.
