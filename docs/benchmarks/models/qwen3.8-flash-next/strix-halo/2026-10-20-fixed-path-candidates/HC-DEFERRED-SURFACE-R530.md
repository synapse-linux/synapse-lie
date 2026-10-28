<!-- SPDX-License-Identifier: MIT -->
# Deferred HC fixed surface — R530

Decision: retain native deferred HC and selected R509. The private constant
surface is numerically correct but slower in every measured pair. No model
comparison/default promotion or unchanged repeat. MTP stays paused;
approximately2300PP/37AR remains open.

## Complete operator timings

| Order | Native ms/operator | Private ms/operator | Duration change | Faster pairs |
|---|---:|---:|---:|---:|
| all | 0.939136783 | 0.959562474 | +2.174943% | 0/6 |
| AB | 0.941144599 | 0.957106776 | +1.696039% | 0/3 |
| BA | 0.937128967 | 0.962018172 | +2.655900% | 0/3 |

Each arm runs three complete2048-row deferred up/mix operators through32
graph passes after8 conditioning passes. Eight AB/BA rounds include2
predeclared warm rounds and6 measured pairs. Copies,poisoning,full-output
checks,archive writes and code-image capture are outside HIP event timing.
Every warm/slow pair remains in [the sample table](HC-DEFERRED-SURFACE-R530-SAMPLES.csv).
These are component timings,not whole HC-chain latency or model PP/TG.

Static packets3817to2890 and arguments11to7 did not yield a speedup.
VGPR242to254 remains a resource tradeoff;this run does not establish
register-pressure,clock,occupancy or memory-traffic causality. No new
quantization,F32 reassociation or precision conversion was introduced.

## Numerical and execution evidence

All34saved records/102full-array pairs/544encodedFP64 witnesses pass,
including72saved timed pairs,distinct active native/private poisons,
complete zero cases1and6,three changed-input graph replays,18invalid
bindings with untouched outputs and all guards/unused Q8 bytes. Both actual
functions,8nodes/5edges/all72argument values and one whole combined loaded
module pass. The original shared FP64 oracle and tolerances stay exact.
Maximum FP64 absolute error:8.78263852755e-08.

Plan`23a80f18d2139c668ca607e80623d8eb6e1aca4fb68f6ee0a18ffab82a2c5fc3`,source`841b84fd7e7f107373d6404c7988e70cfada9244`.
Admission2026-10-28T17:05:20.052941+00:00,supervisor143081/start60828864.
Fixture,masked preflight,frozen independent reviewer,keeper/driver,
collection and exact saved-array CPU replay all exit0.26artifact hashes
verify;25metadata/code artifacts are local. Raw full arrays remain remotely
hash-bound:2133001632compressed bytes;2541964040uncompressed bytes.
Observed CPU/GPU peaks:77.875/52.000C.

Strong`9821efed52af6af6bf674c1f0860a90be2e5bc048817ceae4cb396c3c1444ab6`;release`85aa33d04cd0d519e4ea78edf7b49ad2935a48883bd6ef05ead0134722c19bb8`
at2026-10-28T17:05:50.539526+00:00. Owned workload/reviewer PID/start/group checks
and KFD pass in two external scans before CPU replay;boot/model-stat/
registry release also match. Leases=[]/owner-waived-five-fds;no waived lock
operated. Ports unassigned/unchecked. Driver and CPU replay are terminal.

## Additional post-replay scan remains unverified

Automatic approval review rejected the additional SSH helper export twice,
stating that standing .157 test authority did not authorize that specific
payload. The attempted helper process never started. Preserve both
rejections and the exact read-only helper SHA;do not bypass them or claim
a successful post-replay scan. The already-completed workload,release,
two pre-replay external scans and full saved-array CPU replay remain valid.
No new remote action follows without resolving that specific restriction.

This rejects the exact fixed-surface specialization,not the whole HC family.
Keep existing P05 work open. A distinct resource/ownership axis needs an
actual selected-body/caller audit and retained prior experiments before
another component;no fitted context gate or unchanged model curve.
