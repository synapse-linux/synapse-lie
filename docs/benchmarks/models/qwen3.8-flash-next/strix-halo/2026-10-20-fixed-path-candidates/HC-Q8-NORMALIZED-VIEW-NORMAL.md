<!-- SPDX-License-Identifier: MIT -->
# Normal automatic HC normalized-view admission

R224 qualifies the normal shared bench/server caller. All26original-Qwen-Q2
jobs, both masked preflights, frozen review, identical independent CPU replay,
83hashes and external retirement pass. No private HC diagnostic setting is
present in any command. The actual new producer and mixer each execute48times
in the separate prefill trace and never in decode. All other normalized
prefill/decode counts and all native output-ID streams match.

## Matched normal performance

`synapse-lie-bench --suite corpus-walk-core`, `core-corpus-walk-v2`, C1 AR,
PP2048/chunk2048/TG128, physical2/4/6/8K, ctx262273/YARN2, RAM0/liveOFF/SSD0
and unchanged exact carried-prefix snapshots. Retained original R201 executable
versus normal R223 automatic build. Two predeclared process warmups then four
ABBA processes; two measured samples per arm/cell. All slow samples remain.

|Context|Original PP t/s|Normal PP t/s|Change|Original AR t/s|Normal AR t/s|Change|
|---|---:|---:|---:|---:|---:|---:|
|2K|1633.644|1658.307|+1.510%|27.7201|27.7342|+0.0507%|
|4K|1537.999|1561.188|+1.508%|27.7441|27.7471|+0.0105%|
|6K|1513.656|1532.098|+1.218%|27.7483|27.7421|-0.0223%|
|8K|1496.051|1516.999|+1.400%|27.7282|27.7382|+0.0361%|

All8adjacent PP pairs improve; each candidate PP range is wholly above its
observed control range. AR pairs have both signs at every depth and observed
arm ranges overlap. Keep the small6Kmean loss(-0.022333%); no isolated decode
gain is claimed. The8Kguard that was slightly negative in R222 is positive
here. These observed ranges are not confidence intervals or a guarantee for
every future workload. [All samples and paired changes](HC-Q8-NORMALIZED-VIEW-NORMAL.csv).

## Actual launch and complete cost

The separate2K/TG1profile measures the entire producer/down/mixer sequence:
168.595354 to 152.862275ms (-9.331858%).
Its delta is -15.733079ms, with +0.786723ms of other-kernel drift,
closing the total PP kernel delta -14.946356ms exactly.
Profiles are separate diagnostics, not extra throughput samples. R222 also
confirms the same qualified numerical bodies at all64depths through128K:
all512jobs/83hashes/replay/release pass and all64complete-target cells improve.
Its large mixed-history PP means remain separate from the isolated kernel gain.

## Automatic selection and unchanged contracts

The build scopes the C17 `lie_qwen_hqv_enabled` policy to optimized gfx1151.
`lie_qwen_hqv_model_eligible` and the one-use16span ticket enforce ordinary
C1N2048/hidden2560/streams4/rank320, original F16down/up and F32residual/gamma/
injection, with exact half-stage identity. Normal builds do not consult the
private diagnostic override. It cannot enable an unqualified target. Both
front ends share the same model executor and entire HIP module; the normal
module is byte-identical to the R220 module qualified in R218/R219/R221/R222.

The original F32 multiply tree and explicit rounding boundaries reconstruct
the omitted global normalization. Existing F16down input, down/SiLU and
F32/F16/Q8publications remain unchanged. The real normalized/mixed half alias
keeps same-stream read-before-overwrite order. Accepted producer failure is
sticky, with no stale-F32 fallback. No new allocation, worker, lock, extra
synchronization, session field, snapshot/API change or precision conversion.

Decode, MTP, batch, MTP-stage tracing, steering and other shapes keep their
native numerical route. Ordinary activation observation sees the unchanged
block/residual; ROCm profiler tracing itself does not disable the view. Static
host stack growth is recorded separately; its presence alone is not measured
CPU latency. Actual original-reference AR guards above cover the common caller.

## Selected artifacts and closure

Normal bench: `/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/build/q2-hc-q8-norm-default-r223/synapse-lie-bench`,
SHA256 `87c4a1ac888a8002d14333abc3b198090e8c62d3e3a5b4c90370c726f9f8fd9e`.
Normal server: `/home/paperboy/workspace/projects/synapse-linux/synapse-lie/worktrees/refactor-core-integration/build/q2-hc-q8-norm-default-r223/synapse-lie-server`,
SHA256 `1b74a3bb1be95ae3c40601b8a884a2e3cf27ee6656f2a5f18344528d5bd58f37`.
Shared numerical module SHA256 `dd022dc38b5a05980b7189b0ef84f4169c614f7ac19a3c83a8f527d3b1a38168`.
Retained original R201 reference stays unchanged at SHA256
`178aaea95bd15085bcc514e6a8e84689618c86f6eedc70efb67aa297840ada6a`.

Strong closure SHA256 `58ce4c164fcdc2760f816d8738c4125ff5e3dd98fef0259b9dbfa38308d89b28`;
release SHA256 `9f49902c25f04091fded6d8a7651440312987918283f9fec03140e43f71a19ef`.
Two external owned PID/start/group scans, KFD/ports, boot, exact plan/strong/
release/registry identity and original model metadata pass. Standing original-
five-FD waiver applies without a held/released-lock claim. No owned job, waiter,
reservation or future grant remains.
Remote observed CPU peak90.125C and GPU peak78.000C.

This admits the automatic qualified prefill variant. It closes this P05
delivery slice; broader projection/writeback and plan observability, R02
service-aware reads, P01dense reuse, P07long attention and all16proposal
families remain open. MTP optimization stays paused. No task-quality,256K
or C2–C8qualification is inferred.

[Portable admission, raw runs, hashes and scope](../../../../../development/validation/qwen-hc-q8-normalized-view-normal-2026-10-22.json)
