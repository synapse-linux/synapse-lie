<!-- SPDX-License-Identifier: MIT -->
# SSM original-F16 input addressing: actual GPU test R615-r2

R614 now has actual GPU numerical and complete-operator evidence. The specific
typed-buffer input variant is slower and stays private OFF. R584 remains
selected;MTP stays paused. These milliseconds are not model PP/TG.

| Complete projection plus convolution boundary,2048 rows | Native | Input buffer |
|---|---:|---:|
| Mean ms/call | 4.837063156 | 4.897523883 |
| Latency change | reference | +1.249947% |

All six measured pairs regress. Both order means regress:parent first
+1.036670%,candidate first
+1.463156%. All8 alternating rounds,including
two declared warmups,remain below and in the CSV. No slow sample is dropped.
Three distinct weight banks and24 equal complete conditioning calls precede
each arm. Copies,graph creation,oracles and archival writes remain outside
GPU events. Timing includes the unchanged convolution boundary.

| Round | Status | First | Native ms/call | Candidate ms/call | Change |
|---:|---|---|---:|---:|---:|
| 0 | warmup | parent | 4.703313 | 4.700153 | -0.0672% |
| 1 | warmup | candidate | 4.842616 | 4.848616 | +0.1239% |
| 2 | measured | parent | 4.844590 | 4.876869 | +0.6663% |
| 3 | measured | candidate | 4.803124 | 4.881575 | +1.6333% |
| 4 | measured | parent | 4.821817 | 4.893455 | +1.4857% |
| 5 | measured | candidate | 4.809510 | 4.884642 | +1.5621% |
| 6 | measured | parent | 4.842483 | 4.888975 | +0.9601% |
| 7 | measured | candidate | 4.900855 | 4.959627 | +1.1992% |

[Every sample](SSM-INPUT-BUFFER-COMPONENT-R615-R2-SAMPLES.csv).

The immutable R614 object is reused without numerical recompilation. Actual
loaded26-function module/native160byte ABI/block256/grid16x64 are verified.
Twenty-two complete array pairs compare bit for bit,44 FP64 witnesses and
history/tail/guard/store checks pass. Three graph replays change activations
and all40960 original F32 coefficients;all122880 coefficient values are
independently checked. The input-buffer path observes each refresh. All22
corrupted arrays are rejected;48 timed full-output comparisons also pass.
Original full-array/FP64/timing/conditioning oracles remain unchanged.

Only address delivery of existing F16 activations changes. Original Q8 bytes,
scales,F16 reconstruction,ordered WMMA/F32 arithmetic,convolution/history/tails,
tilings,prefetch and48KiB LDS remain. No precision conversion,repacking or
additional global memory is introduced. Static VGPR used211to210 but descriptor
reservation248 is unchanged. No physical-bandwidth,occupancy or causal-stall
claim follows from ISA counts or the timing negative.

The first frozen R615 attempt exited255 on TCP connect timeout before remote
execution. Read-only recovery proves its remote directory/admission absent,
unchanged R612 release/boot and empty KFD. This separately frozen r2 retains
the same binary/object/input/limits;the original failure remains preserved.
No GPU command from the failed attempt is claimed. The successful r2 fixture,
frozen review,driver and exact saved remote CPU replay all exit0.

All34 hashes verify;33 small artifacts are collected locally. Full arrays stay
remote under SHA and are replayed there on CPU,without claiming local full-array
collection. Both external scans precede replay:owned PID/start/groups absent,
KFD empty,boot/model-stat/registry links exact. CPU/GPU peaks
74.875/62.000C,CPU limit100C. Leases/ports
are owner-waived and empty;no waived check is claimed. No model inference,
remote build,install,tuning,conversion,foreign cleanup or future grant occurs.

Next: Keep this exact input-buffer variant private OFF:all six measured complete-operator pairs and both order means regress. No unchanged model retry. Re-audit the current dominant fixed/routed families and historical prepared-operand/HC evidence before selecting the next material source axis. R584 selected,MTP paused;2300PP/37AR and broader P01/P05/E/F remain open.

Strong SHA256 `255ebb7fe7616d9954105acde35636499e2c89f0c1aec4523616fc12e02dfd91`.
Release SHA256 `12768143a33cf59cb46f488de33bcc8e1fab3d72de9c0da747183dd9a4819a51`.
[Result receipt](../../../../../development/validation/qwen-ssm-input-buffer-component-2026-10-30.json).
