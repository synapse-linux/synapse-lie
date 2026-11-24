<!-- SPDX-License-Identifier: MIT -->
# Deferred HC feature tile128 — R533

Decision: retain native BM256 and selected R509. Private BM128 is numerically
correct but slower in all six measured pairs and both order strata. No normal
caller/default or unchanged model comparison follows. MTP stays paused; the
approximately 2300 PP / 37 AR objective remains open.

## Complete operator timings

| Order | Native BM256 ms/operator | Private BM128 ms/operator | Duration change | Faster pairs |
|---|---:|---:|---:|---:|
| all | 0.945533699 | 1.239176090 | +31.055730% | 0/6 |
| AB | 0.946553177 | 1.239795875 | +30.980055% | 0/3 |
| BA | 0.944514222 | 1.238556306 | +31.131568% | 0/3 |

Each arm times 96 complete 2048-row up/mix operators per round after 24
conditioning operators, through graphs with three distinct operand banks.
Eight balanced AB/BA rounds retain two declared warm pairs and all six
measured pairs. Copies, poisoning, checks, archive writes and loaded-image
capture are outside HIP event timing. Every sample remains in
[the full table](HC-DEFERRED-TILE128-R533-SAMPLES.csv). These are component
durations, not model PP/TG or whole HC-chain latency.

The original full eleven-argument ABI and dynamic batch/M/K stay in both
arms. Only BM changes from 256 to 128. VGPR usage falls from 242 to 162
and LDS from 24576 to 18432 bytes, without a speedup. CTAs increase from
640 to 1280, CTA-barrier instances from 28160 to 56320, and low-rank
assigned loads from 52.429 to 104.858 MB. These are source-level costs,
not measured DRAM transactions or a proven cause of the
regression. No occupancy, clock or bandwidth-causality claim follows.

## Numerical and execution proof

All 34 saved records, 102 complete-array pairs and 544 encoded FP64 witnesses pass,
including every saved timed bank, distinct native/private active poisons,
complete zero cases 1 and 6, three changed-input graph replays and eighteen
rejected enqueues with unchanged outputs. Actual native 16x40/private 16x80
grids, eight graph nodes, five edges, all 88 arguments and one whole combined
loaded module pass. The retained numerical oracle/tolerances remain exact.
Maximum FP64 absolute error: 8.78263852755e-08.

Plan: `af97e7dfa90de51d9d893621e85c33c3c20d50f26426876142218ee0c5dbec84`; source: `b06cb372e3002b55f9600b37f66b8661d7b60476`.
Admission: 2026-10-28T19:06:54.173704+00:00; supervisor 143886/start 61557167.
Masked preflight, fixture, frozen reviewer, keeper/driver, collection and exact
saved-array CPU replay exit 0. All 27 artifact hashes verify; 26 files are local.
Full arrays remain remotely hash-bound: 2133001632 compressed bytes,
2541964040 uncompressed bytes. No new quantization, precision narrowing, model
inference or task-quality assessment. Existing F16 stores are unchanged.
Observed CPU/GPU peaks: 78.250/50.000 C.

Strong: `3b67741f6528f261e4d4b49ecc4db763d750f3065a64d2ad861f0a133eb7211c`; release: `30fe934b158aab7ff3e177023056790a8306199bd1333552cb71f27cdf365456`
at 2026-10-28T19:07:24.639048+00:00. Two frozen external scans after release and
before CPU replay find owned workload/reviewer identities and groups absent,
KFD empty; boot/model-stat/registry receipt checks pass. Leases are empty
under `owner-waived-five-fds`; no waived lock operated. Ports were unassigned
and unchecked.

## Authorization and optional scan boundary

The user explicitly reaffirmed the already-standing test consent. The fresh
lookup, stage, bounded fixture and frozen collection/replay then completed.
Preserve the earlier pre-process export rejection and this confirmation as
history; do not represent the completed test as still awaiting approval.

An additional duplicate external scan after CPU replay was proposed after
the frozen method. Automatic review rejected it before process creation.
Its exit is null and its result remains unverified; no workaround/retry or
successful extra scan is claimed. It is not a requirement of the frozen
collector, whose required two release scans and complete CPU replay passed.
The original R530 additional scan is likewise not retried or reclassified.

This closes this exact tile experiment as a qualified negative. Broader P05
and performance work remain open. Revisit the largest retained paid family;
do not repeat an unchanged tile/model curve or select solely from lower
register/LDS metadata. R509 and the last R520 full model curve are unchanged.
