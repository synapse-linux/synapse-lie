<!-- SPDX-License-Identifier: MIT -->
# Wider-feature IQ2 BN128: four-arm original-model comparison

Canonical shared C17 corpus walks: PP2048/chunk2048/TG128 at physical 2K, 4K,
6K and 8K, capacity262273, YaRN2, C1 ordinary AR/no MTP, RAM0/liveOFF/SSD0.
The original snapshot capture/restore stays outside new-suffix PP/TG intervals
and inside job totals. No benchmark algorithm or timing definition changes.

The four arms are the exact R361 reference, complete recovered normal R372,
private R391 OFF and the same R391 ON. Three separate 2K/TG1 diagnostics verify
actual selection; four declared process warmups precede two complete Williams
squares: 32 measured walks, eight measurements per arm/context. Every warm and
slow sample remains. Depth points are not counted as repeated trials.

| Context | R361 PP | Normal PP | Private OFF PP | Private ON PP | ON/OFF | Positive pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1676.146 | 1676.165 | 1675.215 | 1683.804 | +0.5127% | 8/8 |
| 4096 | 1577.664 | 1576.017 | 1575.642 | 1584.848 | +0.5843% | 8/8 |
| 6144 | 1551.610 | 1551.119 | 1549.878 | 1558.709 | +0.5698% | 8/8 |
| 8192 | 1533.124 | 1533.090 | 1533.355 | 1542.271 | +0.5815% | 8/8 |

Rates are equal-token aggregate tok/s. CSV preserves every original interval in Ns.

| Context | R361 AR | Normal AR | Private OFF AR | Private ON AR | ON/OFF |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 27.737 | 27.748 | 27.760 | 27.761 | +0.0009% |
| 4096 | 27.737 | 27.757 | 27.767 | 27.770 | +0.0078% |
| 6144 | 27.749 | 27.775 | 27.786 | 27.784 | -0.0088% |
| 8192 | 27.741 | 27.754 | 27.763 | 27.776 | +0.0479% |

Decode is an unchanged-path guard; drift does not establish a causal AR gain.
Separate rebuild, diagnostic, delivery and total contrasts, within-block signs
and ranges appear in the summary/sample CSVs. No minimum-gain veto is applied.

All physical prefixes and full 128-output ID vectors match the retained native
reference. Actual fresh traces replace exactly 48 native BN128 calls with 48
wider-feature BN128 calls. Workgroups remain 256; X blocks halve from 10 to 5.
Per-layer Y and normalized complete counts/geometries match across the three
own traces. Native BN64 and complete decode counts are unchanged; the feature
entry never executes in decode. Every case verifies its exact selected whole
resident HSA image. Unused modules are not asserted resident.

The TG1 diagnostic per-kernel differences sum exactly to kernel differences;
overlap/gap terms close each span difference. These profile durations are
separate from the unprofiled throughput tables. The stage changes ownership
and reuse only; no additional weight quantization or activation narrowing.
Parent-relative component bit equality and these model outputs do not restore
the existing F32-to-F16 precision boundary or establish task quality.

Plan `c878bd77de61a8b7178867d8962f33a9c5fcc86613315069f6ca34dcd34a97d6`.
Strong `5c3251f5cf5f7ac8483d6ee09eea379b5f4af4163b98483f10e2f6227ea2ed4a`; release `bee60275b8cdf6e7b646d97cd762f09d9a5f113e73e30a9952b82b2117a76f3b`.
All 619 artifact hashes, unchanged exact CPU replay and independent external closure pass.
Original boot/model/storage identities are preserved. No model mutation/hash,
remote build, install, tuning, foreign cleanup or new precision conversion.
Owner waivers are leases=[]/owner-waived-five-fds; no lock ownership/release/
reacquisition or future-grant claim. MTP optimization stays paused.

[Every warm and measured sample](IQ2-FEATURE-WIDE-MODEL8K-SAMPLES.csv).
[Per-context contrasts](IQ2-FEATURE-WIDE-MODEL8K.csv).
[Diagnostic per-kernel deltas](IQ2-FEATURE-WIDE-MODEL8K-PROFILE-DELTAS.csv).

## Decision and measured scope

Accept the BN128 feature-wide producer for ordinary PP2048 at physical 2K through
8K. Every one of the 32 within-block prefill comparisons is favorable, with
aggregate gains of 0.5127%, 0.5843%, 0.5698% and 0.5815%. Decode guards have
mixed pair signs and unchanged counts; their aggregate differences range from
-0.0088% to +0.0479%, without a causal decode gain claim. All native output
streams match. Native BN64 stays selected because its independent component
comparison regressed.

The separate TG1 diagnostic shows the 48 target calls dropping from
134.616811 to 130.030410 ms (-3.407005%). Other
kernel timings also vary; their complete ledger is retained and no unique
hardware/cache/occupancy cause is inferred. Component gain applies to only part
of the prefill step, so it is not a promise of the same whole-model percentage.

The complete run peaks at CPU 85.375 C and GPU 79.0 C,
with no thermal stop. Two external scans verify all 40 owned
identities/groups absent, KFD empty, exact registry release and unchanged
boot/model/storage identities. One separate SSH observation timed out during
banner exchange; its record is retained. The main stream continued, no model
command was repeated, and the keeper observation error is null.

Automatic normal delivery still needs an explicit shared phase/context gate
and normal-build acceptance. Preserve native execution outside the measured
2K..8K envelope until the wider curve is independently measured. Original-F32
precision, 2300 PP/37 ordinary AR, serving and concurrency remain open.
