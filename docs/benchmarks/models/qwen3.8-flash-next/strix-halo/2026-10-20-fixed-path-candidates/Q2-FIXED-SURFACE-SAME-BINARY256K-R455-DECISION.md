<!-- SPDX-License-Identifier: MIT -->
# R455 complete result and delivery decision

Keep normal R420 selected. Same-binary OFF/ON does not reproduce the
previous consistent ordinary-AR decrease, but it does not establish a
coherent whole-model prefill gain. This is a sign/coherence decision,
not a minimum-gain threshold. Preserve the small component improvements
and all negative cells; do not infer a context-dependent cutoff.

| Equal-token aggregate | OFF t/s | ON t/s | Change | Pair A | Pair B |
|---|---:|---:|---:|---:|---:|
|PP|1382.653369|1383.310733|+0.047544%|-0.149274%|+0.244613%|
|AR|26.582412|26.590680|+0.031105%|+0.058754%|+0.003492%|

PP improves in 88/128 mean cells, but only 25 improve in both pairs.
AR has 16 negative mean cells and 3 negative in both pairs, compared
with 128/117 in the earlier different-binary R450 comparison. Total
core-job elapsed changes -0.032890%.
The paired AR result is positive; its cause and the earlier negative
guard remain unidentified. Do not call either an AR kernel change or
discard a consistent guard as noise. Required HSA object counts still
differ OFF/ON, but this does not establish a causal relationship.

## Signed diagnostic ledger

These cumulative prefill profiles are separate from unprofiled suffix
PP/TG. Negative time means faster. Every ledger closes exactly.

| Depth | Complete Q2 delta ms | Other kernels delta ms | Span delta ms | Closure ns |
|---|---:|---:|---:|---:|
|8192|-2.697986|+2.753990|-0.647204|0|
|16384|-7.152780|+27.546020|+17.908275|0|
|262144|+303.834088|+4180.039552|+4518.133566|0|

At 256K the complete Q2 diagnostic is slower by 1.641740%; other
kernels also slow down. Equal work geometry is verified, but whole-case
sensor averages are not phase-aligned clocks and do not identify a cause.

## Closed evidence and next gate

All 12 cases, 774 frontiers, 768 unprofiled full output vectors, 216
artifact hashes, exact unchanged CPU review replay and two external
retirement scans pass. Six early profile snapshots now bind to the
closed inventory without alteration. CPU/GPU peaks are 96/84 C.
Release: `2026-10-27T11:27:29.294320+00:00`; no GPU workload from this scope remains.
Strong SHA256: `aa948aaae57bfaa177803a74391315ba280440cd9c72d4465aad8a17f48e535e`.
Release SHA256: `210a356430337245274aa4fe5776fa23dedcf7f7e79c594dd0f8d900d71211f6`.

R457 same-module preparation remains available but receives no GPU
admission here. The AR result does not justify treating module count
as its cause. Prioritize the prepared R456 HC operator qualification;
its numerical/complete-chain gates precede any model integration.
The R458 retained-trace ledger prices major fixed Q8/F16 AR costs
without inventing a physical bandwidth ceiling. MTP stays paused.
Original-F32/task quality and 2300 PP / 37 AR remain open.

Standing lease policy is owner-waived-five-fds; no waived locks were
operated. New windows still require fresh runtime ownership/device/
registry/model/storage/RAM/thermal checks. No future grant.

[Complete curve and samples](Q2-FIXED-SURFACE-SAME-BINARY256K-R455.md).
