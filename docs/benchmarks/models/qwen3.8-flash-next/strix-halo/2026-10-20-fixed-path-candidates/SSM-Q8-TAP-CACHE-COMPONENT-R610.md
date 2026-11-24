<!-- SPDX-License-Identifier: MIT -->
# SSM coefficient reuse: actual complete-operator GPU test R610

R609 now has an actual GPU numerical and timing result. Complete-operator
latency improves by 0.537135%. Retain this small positive
candidate for the original-model comparison. R584 remains selected; MTP is
paused. These milliseconds are **not model PP/TG throughput**.

| Projection plus convolution boundary, 2048 rows | Parent | Coefficient reuse |
|---|---:|---:|
| Mean milliseconds per complete call | 4.801884494 | 4.776091894 |
| Latency change | reference | -0.537135% |

Five of six measured pairs improve. Mean latency improves in both ordering
strata: parent first -0.867403%, candidate first
-0.206082%. One measured pair regresses and remains
in the result. No minimum-gain threshold or slow-sample exclusion is applied.
Eight alternating rounds include two declared warmups and six measured pairs.
Each arm executes three complete calls on distinct weight banks, after equal
24-call conditioning. Copies, graph construction, oracles and archival writes
remain outside the GPU event interval.

| Round | Status | First arm | Parent ms/call | Candidate ms/call | Change |
|---:|---|---|---:|---:|---:|
| 0 | warmup | parent | 4.628616 | 4.544631 | -1.8145% |
| 1 | warmup | candidate | 4.782932 | 4.766292 | -0.3479% |
| 2 | measured | parent | 4.791825 | 4.765652 | -0.5462% |
| 3 | measured | candidate | 4.779105 | 4.798638 | +0.4087% |
| 4 | measured | parent | 4.812678 | 4.761185 | -1.0699% |
| 5 | measured | candidate | 4.796238 | 4.788545 | -0.1604% |
| 6 | measured | parent | 4.818251 | 4.770812 | -0.9846% |
| 7 | measured | candidate | 4.813211 | 4.771719 | -0.8620% |

[All samples as CSV](SSM-Q8-TAP-CACHE-COMPONENT-R610-SAMPLES.csv).

The immutable R609 numerical object is linked without recompilation. The
actual loaded complete 26-function module matches the frozen image. Parent
and candidate use native 16x64 projection grids, block256 and the full160-byte
ABI. Three actual graphs bind16 nodes,13 edges and152 argument values.

Eleven eager/tail/replay cases pass22 complete output-array comparisons and
44 FP64 witnesses. Three graph replays change both activations and every
original F32 convolution coefficient. All122880 coefficient values are retained
and independently checked bit for bit against the specified replay pattern.
Truncated, swapped, stale and one-bit-corrupted coefficient payloads are rejected
by CPU controls. All22 deliberately corrupted output arrays are rejected. Timing
rounds additionally verify48 complete output pairs against retained references.
The original numerical and graph oracles remain unchanged.

Ten CPU CTest groups, including ASan/UBSan/LSan graph checks, pass. There are
61 method and20 fresh-state negative controls.
An initial local method check correctly rejects a mismatch between the declared
coefficient archive contract and its expected scope. It is corrected before
freeze or SSH; both actual exits are preserved. This is separate from the
successful actual GPU fixture and frozen review, which both exit0.

Original Q8_0 codes/scales, existing F16 reconstruction, ordered K16 WMMA/F32
accumulation, original F32 convolution and history/tails remain unchanged.
The only kernel axis is coefficient delivery into4KiB of existing48KiB LDS.
Register reservation, LDS allocation and CTA-barrier count stay unchanged.
No physical-DRAM, occupancy or model speed attribution follows from static
instruction counts or this complete-operator timing alone.

All33 artifact hashes verify. A separate exact saved CPU replay succeeds on
.157 after two external retirement scans;32 small artifacts, including the
coefficient sidecar, are collected locally. Full output arrays remain remotely
under their SHA, without a claim of local full-array collection. Owned
PID/start/groups are absent, KFD is empty, and boot/model metadata/registry
receipt links match. Scans precede CPU replay; no later scan is claimed.
CPU/GPU peaks are76.500/64.000 C with CPU limit100 C.

The owner waived locks and ports; none are claimed checked. No model inference,
remote build, install, tuning, payload hash, conversion, foreign cleanup or
future grant occurs. Selected bench/server hashes remain unchanged.

The subsequent [actual model comparison R611](SSM-TAP-CACHE-MODEL8K-R611.md)
now completes the private8K model gate. It retains a +0.003732% PP aggregate,
with opposing order signs and a negative8K mean; no broad model speedup or
normal-default promotion is established. The next-step statement below records
the R610 checkpoint, before that later measurement.

Next: Retain the small positive operator candidate. Wire a private OFF/ON caller into the shared selected R584 core, prove the actual source/module/caller selection, then qualify matched original-model C1 AR corpus-walk PP2048/chunk2048/TG128, cache/reset policy unchanged. Report PP and AR separately; no model speed/default claim from R610. MTP remains paused; P01/P05 and 2300PP/37AR remain open.

Strong SHA256 `0c3f72c712d64abf92a69ab00caaa971bad6cf331b832dea53447d6faeb82626`.
Release SHA256 `097c776db7d35a80eb59df23081b6795b765a48817b9dfc9c4f23560bc22368b`.
[Machine-readable result](../../../../../development/validation/qwen-ssm-q8-tap-cache-component-2026-10-30.json).
