<!-- SPDX-License-Identifier: MIT -->

The [October24 current-original recheck](CURRENT-KV-AUTO8K.md) verifies
the same automatic cache behavior on R310 after direct-original storage
qualification. The historical results below remain unchanged.

# Automatic RAM cache — October21

Complete-state RAM sizing is automatic in the shared C17 core. The original
Qwen Q2 fixture below qualifies cold/full-hit/partial-hit AR and MTP restores.
The complete GPU module and numerical archives are unchanged from R120.
This is cache-policy/latency evidence, not a numerical-kernel speedup or quality score.

| Case | Physical tokens | New PP tokens | Reused | PP tok/s (new only) | TG tok/s | Job s | Capture ms | Restore ms | Budget MiB | Retained MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| saved-historical8k #1 | 2048 | 2048 | 0 | 1643.015 | 28.069 | 5.985537 | 0.000 | 0.000 | 0 | 0 |
| saved-historical8k #2 | 4096 | 2048 | 2048 | 1549.203 | 28.085 | 6.049959 | 0.000 | 0.000 | 0 | 0 |
| saved-historical8k #3 | 6144 | 2048 | 4096 | 1520.964 | 28.091 | 6.084124 | 0.000 | 0.000 | 0 | 0 |
| saved-historical8k #4 | 8192 | 2048 | 6144 | 1504.383 | 28.077 | 6.082522 | 0.000 | 0.000 | 0 | 0 |
| current-historical8k #1 | 2048 | 2048 | 0 | 1638.898 | 28.086 | 5.986293 | 0.000 | 0.000 | 0 | 0 |
| current-historical8k #2 | 4096 | 2048 | 2048 | 1545.407 | 28.067 | 6.055980 | 0.000 | 0.000 | 0 | 0 |
| current-historical8k #3 | 6144 | 2048 | 4096 | 1538.671 | 28.078 | 6.070676 | 0.000 | 0.000 | 0 | 0 |
| current-historical8k #4 | 8192 | 2048 | 6144 | 1500.080 | 28.072 | 6.086211 | 0.000 | 0.000 | 0 | 0 |
| auto-ar8k #1 | 8192 | 8192 | 0 | 1557.496 | 27.829 | 10.075743 | 47.864 | 0.126 | 1090.607 | 1021.376 |
| auto-ar8k #2 | 8192 | 0 | 8192 | N/A | 28.044 | 4.722499 | 0.084 | 6.930 | 1090.607 | 1021.376 |
| auto-incremental8k #1 | 2048 | 2048 | 0 | 1633.605 | 28.061 | 6.004451 | 20.395 | 0.125 | 536.756 | 353.991 |
| auto-incremental8k #2 | 4096 | 2048 | 2048 | 1539.951 | 28.069 | 6.074821 | 28.421 | 4.703 | 721.373 | 652.142 |
| auto-incremental8k #3 | 6144 | 2048 | 4096 | 1410.739 | 28.079 | 6.221730 | 53.986 | 5.066 | 905.990 | 775.220 |
| auto-incremental8k #4 | 8192 | 2048 | 6144 | 1497.859 | 28.046 | 6.142152 | 53.039 | 5.964 | 1090.607 | 898.298 |
| auto-mtp8k #1 | 8192 | 8192 | 0 | 1501.324 | 36.141 | 9.238337 | 49.552 | 0.126 | 1153.295 | 1078.845 |
| auto-mtp8k #2 | 8192 | 0 | 8192 | N/A | 36.397 | 3.696683 | 0.104 | 7.269 | 1153.295 | 1078.845 |
| current-historical8k-repeat #1 | 2048 | 2048 | 0 | 1635.390 | 28.080 | 5.989957 | 0.000 | 0.000 | 0 | 0 |
| current-historical8k-repeat #2 | 4096 | 2048 | 2048 | 1539.759 | 28.073 | 6.060787 | 0.000 | 0.000 | 0 | 0 |
| current-historical8k-repeat #3 | 6144 | 2048 | 4096 | 1512.578 | 28.094 | 6.090250 | 0.000 | 0.000 | 0 | 0 |
| current-historical8k-repeat #4 | 8192 | 2048 | 6144 | 1496.753 | 28.084 | 6.088920 | 0.000 | 0.000 | 0 | 0 |

The automatic serving cases omit the RAM-budget argument. Explicit RAM0
retains the historical PP2048/TG128 corpus-walk contract and its temporary
checkpoint; automatic serving snapshots remain a separate tier. Resident
device-session reuse and SSD are disabled in this qualification. Context
capacity262273/YaRN2, C1, physical2/4/6/8K, chunk2048/TG128. New-token PP
excludes cache transfer; submit-through-confirmed-output job latency includes
it. MTP here is a functional cache continuation, not a new MTP optimization.

The desired budget is3 times the largest complete observed state for this
single session, constrained by host/cgroup headroom, with lazy allocation.
The measured budget is reported for each point; it is not a new fixed default.
Historical control first and current control at both ends retain every sample.
Complete128 output IDs match the pinned reference at every frontier.

## Boundaries and receipts

GPU qualifier: lie-q2-auto-cache-20261021-r131; plan `a0ecac66dca8e554912da35d92ba97fe3099851f7cf9375ccbcf8b983d980f79`.
Strong `53cce65249bd2b4af6d6b7aae4a3498e821653376bf077028ef39a5fca421179`; release `91632b8038c5baa1d0c3dcce1b3a59a6f619c160ca0e258e17a117c2f7008c11`.
All63 artifact hashes and independent external closure pass.
Two owned PID/group scans are empty, KFD empty, model metadata unchanged,
release registry tail exact. Owner original-FD/GLM-off waivers apply; no
held-five-FD claim, foreign cleanup, model mutation or future grant.

GLM complete-state support remains unavailable in the provider; automatic
mode reports unsupported state and does not invent a snapshot. That boundary
has CPU capability coverage only. No GLM model inference or vision qualification
is supplied by this Qwen text run. Broader performance targets remain open.

## Same-binary ABBA follow-up — R132

The single6K incremental sample in R131 (1410.739 PP tok/s) is retained.
R132 changes only RAM budget auto versus explicit1024MiB on the same current
binary, with manual/auto/auto/manual order, original physical corpus and
PP2048/TG128 at2/4/6/8K. All four processes start fresh; no warmup or sample
exclusion. OS/model-file coldness is not asserted. These are prefix-cache
states, not cold-storage or isolated kernel experiments.

| Context | Manual PP samples | Auto PP samples | Mean PP difference | Manual TG samples | Auto TG samples |
| ---: | --- | --- | ---: | --- | --- |
| 2048 | 1634.225/1636.319 | 1635.334/1633.934 | -0.039% | 28.096/28.048 | 28.061/28.068 |
| 4096 | 1542.210/1537.564 | 1542.192/1537.990 | +0.013% | 28.091/28.055 | 28.057/28.071 |
| 6144 | 1477.178/1421.964 | 1459.743/1422.000 | -0.600% | 28.089/28.066 | 28.072/28.070 |
| 8192 | 1500.056/1494.007 | 1496.476/1497.779 | +0.006% | 28.080/28.051 | 28.061/28.066 |

Every frontier has2048 newly evaluated tokens and exact cached prefixes0/2048/
4096/6144. All128 output IDs match the pinned reference. RAM captures/restores
and total latency remain in raw records; no result is selected for a speed
promotion by this functional/performance observation.

Plan `fb1ec68cd06728ab4db36226f7d061b663cd13e0f9c0c5e92c24ec68929cb819`; strong `b5383af833629175f48c86675a3b5af35bc439810cb3659691f60f815b3ebb9c`;
release `6377b58e59561f4fe91de32b3ac36e1da628dd3e2d99ca8552889de18e56e54b`. All45 artifact hashes, byte-identical CPU
review replay and independent external closure pass. No owned GPU job remains.

At6K the last matched manual/automatic samples are1421.964/1422.000PP.
The first pair is1477.178/1459.743PP. Thus the slow behavior is also reached
without automatic memory probes; its exact common-path cause remains open.
The mean auto/manual difference at6K is-0.600% across these two samples,
with overlapping ranges. The data establish neither universal no-regression
nor a causal kernel effect; no slow sample is excluded. Other frontier mean
differences range-0.039%..+0.013%. AR remains approximately28TG here.

The recorded product host rebuild has77 C17 translation units with no `-O`
flag. This is a concrete follow-up audit point for the existing host-readiness
item, not proof that compiler configuration causes the6K tail or a promise
of throughput gain. Numerical GPU code remains identical.
