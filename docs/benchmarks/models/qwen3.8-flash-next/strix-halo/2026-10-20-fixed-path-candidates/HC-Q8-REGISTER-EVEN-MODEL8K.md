<!-- SPDX-License-Identifier: MIT -->
# HC Q8 register delivery: shared-model result — R354

R354 completes the canonical original-Qwen Q2 C1 AR comparison on .157.
It uses the same private R353 captured bench binary in both arms; only the
HC Q8 producer register-delivery selector changes OFF/ON. Original physical
IDs, PP2048/chunk2048/TG128, post-prefill contexts2K/4K/6K/8K, capacity262273,
YaRN2, RAM snapshots0/liveOFF/SSD0 and noMTP remain. Prefix checkpoint
capture/restore stays outside synchronized PP/TG and inside job totals.
Two separate2K/TG1diagnostic profiles precede two marked fresh-process warmups
and four unprofiled ABBA walks. This is26original-model frontiers,16measured,
eight warmup and two diagnostic. No sample is dropped.

|Context|Native PP t/s|Register PP t/s|PP change|Native AR t/s|Register AR t/s|AR guard|
|---|---:|---:|---:|---:|---:|---:|
|2K|1671.164|1682.429|+0.674%|27.757|27.731|-0.091%|
|4K|1573.153|1580.853|+0.489%|27.772|27.726|-0.165%|
|6K|1547.331|1553.647|+0.408%|27.777|27.733|-0.160%|
|8K|1529.532|1539.621|+0.660%|27.752|27.746|-0.022%|

**Retain the prefill candidate: all8adjacent PP pairs improve.** At every
frontier both candidate PP samples exceed both native samples. Rates aggregate
equal new-token work over two measured requests per arm; four depths are not
four independent repetitions or confidence intervals. Small gains remain useful.
No normal product default is changed by this qualification window.

The AR guard remains open: seven of eight adjacent pairs are negative and
all four depth aggregates range-0.022%to-0.165%. Decode function bodies,
counts and geometry stay native; this does not identify a causal decode cost
or prove that the end-to-end guard is harmless. Preserve these values and the
earlier R335guard for a balanced discriminator before normal admission. The
candidate is already confined to prefill; no decode variant is enabled.
[All24warm/measured observations and transfer-inclusive totals](HC-Q8-REGISTER-EVEN-MODEL8K.csv).

## Actual selection and separate profile closure

Each diagnostic trace verifies48native or48register-delivery producer calls,
with the same2048-row/256-thread geometry. All other prefill/decode counts are
exact; the new entry is absent from decode. Every process captures complete
actual loaded HC image storage after main, matching the frozen expected bytes.
All physical prefixes and128native output IDs at each walk frontier match.
Original ngram storage is selected directly with zero new payload copies;
source extent/cache inventory and model metadata stay unchanged.

Target profile sum is62.754006->54.987506ms
(-12.376102% latency). The matched48call ledger is retained.
Its target delta-7.766500ms plus other kernels
+11.635051ms closes to total kernel delta
+3.868551ms. Overlap delta is0; adding gap
delta+1.037485ms closes the measured profile span
delta+4.906036ms. These equations close exactly in
integer nanoseconds. The other-kernel drift is larger than the target saving
in this one separate profile pair; it is not the unprofiled throughput result
and does not assign the cause of its PP or AR changes. No physical bandwidth,
cache conflict, achieved occupancy or clock-normalized verdict is inferred.
[All48target calls](HC-Q8-REGISTER-EVEN-MODEL8K-LAUNCHES.csv) and
[complete per-kernel delta ledger](HC-Q8-REGISTER-EVEN-MODEL8K-PROFILE.csv).

## Collection and exact independent replay

All148artifact hashes verify; unchanged GPU-masked CPU replay
exactly reproduces the frozen remote reviewer, all case gates and final
progress journal. Eight model commands, remote review, driver, collection,
CPU replay and independent external keeper all exit0. Two external scans
find every owned PID/start/group absent and KFD empty, unchanged boot/model/
source storage and exact release tail. This direct bench scope assigns no
network ports (`ports=[]`); no8000/19880availability claim is inferred from
its empty port-check inventory. No GPU job/window remains owned.

Whole-command samples peak84.875C CPU and
77.000C GPU. Clock ranges in the structured
record cover entire commands, including loading/idle, not aligned PP/TG
windows; they cannot normalize an individual kernel arm. Local collection
and replay are GPU-masked under98C. Initial CPU-only fixture tar-hardlink
failure is retained; the real receiver still rejects hardlinks. Source/
numerical/reviewer bytes are frozen throughout the model window.

No remote build/install/tuning, model hash/conversion/mutation, global cache
flush, foreign cleanup or future grant. Standing waived leases[]/
owner-waived-five-fds: no acquired/held/released/reacquired lock claim.

Plan `873f188c1c4b96b08bf13501f8eb88cfae8769519852a24987efcb391032c5df`.
Strong `30a5301a73b241f36414a4616470be0b538f9f3fdaff87022a1eda4c63bad74a`.
Release `18735b29faf3c7f31d1e842bc374ff463236afcee408b944c8d6c0a3798decd7`.

## Remaining work

The original-model short comparison is closed. Retain the positive prefill
instance and all AR guards for balanced phase diagnosis, the supported-context
envelope and a separate normal-default delivery decision. No whole256K,
current-build active-cache256K, HTTP/concurrency, MTP or Terminal Bench/task-
quality result follows from this run. P01/P05 and2300PP/37AR stay open.

[Complete structured result, all samples, resources and receipts](../../../../../development/validation/qwen-hc-q8-register-even-model8k-2026-10-25.json).
Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r354-hc-q8-register-even-model8k/`.
