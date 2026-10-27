<!-- SPDX-License-Identifier: MIT -->
# R460 HC order calibration

R456 retained a 1.878420% complete-operator latency reduction, with different
signs in its two first-arm strata. R460 changes the measurement protocol,
not the numerical kernels, to distinguish an implementation effect from
first-arm behavior. No model throughput or hardware-clock cause is inferred.

The actual new executable embeds both complete R456 numerical modules
byte-for-byte. Its three input banks match independently hashed original
R456 weight, activation and reference-output arrays. The C17 initializer
is checked against those saved inputs, including under ASan/UBSan/LSan.
The normal R420 bench, captured bench and server remain unchanged.

| Cell | Comparison | Per-arm prewarm after pair idle |
|---|---|---|
| 0 | A/A: native versus the same native kernel | None |
| 1 | A/B: native versus the existing fixed entry | None |
| 2 | A/A: native versus the same native kernel | 64 graph replays |
| 3 | A/B: native versus the existing fixed entry | 64 graph replays |

Each pair starts after an observed idle of at least 500 ms. Each arm times
16 graph replays, each containing all three distinct banks: 48 complete
operators. Four cells rotate over 14 epochs; the first two epochs are
predeclared warmups, leaving 12 measured pairs per cell, six per first-arm
order. Keep every sample and each cell's ranges and order strata. Do not
average different cells or apply a universal minimum-gain threshold.

All full F32 and half output buffers are compared after every pair and
672 timed full-array fingerprints are recorded. The final archive stores
18 literal arrays, 35,408,648 bytes uncompressed, with active values,
inactive rows and guards. This calibration reuses the completed R456
120-pair/216-FP64 numerical gate; it does not replace it or claim model quality.

The qualification resource helper is a literal extraction of three old
source blocks. All other bytes of the original qualifier remain unchanged;
its three observer clients still compile. The graph protocol layout is
unchanged. Same-kernel A/A graphs require a separate explicit C17 policy;
existing callers retain their strict distinct-kernel default.

CPU preparation passes four CTests, including sanitizers, independent
original-bank identities and 38 malformed-reader controls. The outer method
passes 82 scope/archive/module/replay refusal controls and 16 fresh-state
controls. It preserves 19 owner helpers and the complete owner main flow.
All failures remain: the missing declaration flag, sandbox LSan refusal,
inner read-only path-mapping omission and CPU copy-mode omission. Corrections
change neither numerical oracles nor accepted failure codes; no sanitizer
or host setting is disabled.

The prepared scope is one prebuilt synthetic fixture: command at most
900 seconds, window at most 1800 seconds, remote CPU at most 100 C. Fresh
registry/boot/KFD/model-stat/RAM/storage/thermal checks still precede stage;
bounded owned retirement, strong closure, release, collection, exact frozen
CPU replay and two external scans are required. Standing owner-waived locks
are represented as `leases=[]`; none is acquired or claimed. No model
inference/hash/conversion, remote build/install/tuning/foreign cleanup,
normal-default/MTP change or future grant. CPU preparation is not admission.

[Preparation receipt](../../../../../development/validation/qwen-hc-order-calibration-method-2026-10-27.json).
