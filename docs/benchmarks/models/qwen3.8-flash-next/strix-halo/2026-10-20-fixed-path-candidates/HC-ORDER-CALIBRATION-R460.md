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

## Complete GPU calibration result

The fixture, frozen independent review, full collection, exact local CPU replay
and two external retirement scans pass. All four cells remain separate.

| Cell | Comparison | Prewarm | A ms/call | B ms/call | Latency delta | A-first delta | B-first delta |
|---|---|---|---:|---:|---:|---:|---:|
| 0 | AA | None | 0.766301062 | 0.765676088 | -0.081557% | -5.894710% | +6.139535% |
| 1 | AB | None | 0.767184344 | 0.759579871 | -0.991218% | -7.993149% | +6.485831% |
| 2 | AA | 64 replays/arm | 0.748276286 | 0.746484213 | -0.239494% | -1.006327% | +0.527351% |
| 3 | AB | 64 replays/arm | 0.741620441 | 0.728201283 | -1.809437% | -1.375665% | -2.241622% |

Negative latency delta means B is faster. A/A uses the same native kernel
with distinct output buffers; it measures protocol/address/order behavior,
not an optimization. Both order strata and all 56 rows, including the eight
predeclared warmup rows, remain available. No sample is removed afterwards.
These are complete synthetic operator timings, not model PP/TG or a measured
hardware-clock cause. The prior R456 numerical gate stays retained.

All 31 collected hashes verify; 18 literal full arrays,
672 full timed-array fingerprints, nine graph nodes/72 arguments/six edges
and both complete loaded numerical modules pass. Released `2026-10-27T13:18:27.844602+00:00`.
Strong SHA256 `b13f71dbc941f44fd1f61cffe91bf9084f144f437354afdded9c28e3b350f749`; release SHA256 `93dd895ec8282860b5639d369da2a5e063aaa4b1668001dc958417ef71580cbd`.
No owned GPU/collection job, waiter or reservation remains. R420 stays
selected and MTP paused; no waived-lock operation or future grant.

[Every timing pair](HC-ORDER-CALIBRATION-R460-TIMINGS.csv).
[Result receipt](../../../../../development/validation/qwen-hc-order-calibration-result-2026-10-27.json).

## Interpretation and next action

The identical-kernel unprewarmed cell demonstrates a first-arm effect:
-5.894710% with A first, +6.139535% with B first. That effect exists without
changing numerical kernels, so it cannot by itself indict the candidate.
Per-arm prewarm reduces but does not completely remove A/A order spread
(-1.006327/+0.527351%, aggregate -0.239494%). No particular hardware-clock,
cache or power mechanism is identified by these events.

The predeclared warmed A/B cell has 12/12 lower candidate latencies:
0.741620441 to 0.728201283 ms/call (-1.809437%), with both first-order
means lower (-1.375665/-2.241622%). Retain this useful qualified component
for shared ordinary-prefill integration; do not run another unmodified
calibration or impose a minimum-gain veto. Native fallback and unchanged
decode remain required. The actual original full-model PP2048/TG128 curve
must verify net benefit and guards before changing the selected R420 build.
