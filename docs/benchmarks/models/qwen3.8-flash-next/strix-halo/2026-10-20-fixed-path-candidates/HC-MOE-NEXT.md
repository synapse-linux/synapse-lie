<!-- SPDX-License-Identifier: MIT -->
# Deferred MoE combine and next injection — October 21

The exact ordinary-prefill specialization saves a repeated normalized-row
consumer. R200 confirms a small improvement at every measured depth, with all
16 adjacent prefill comparisons favorable. The normal automatic selector passes a separate same-binary delivery in
R202 and is selected for the qualified scope. This does not close the broader HC
projection/writeback work, long-context qualification or the 2300 PP / 37 AR
targets.

## Matched unprofiled confirmation

The same saved control and candidate binaries used in R199 are reused in R200.
Each process uses `synapse-lie-bench --suite corpus-walk-core`, the unchanged
`core-corpus-walk-v2` contract, fixed physical input IDs, C1 AR, PP2048,
chunk2048 and TG128. Context capacity is262273; each walk visits2/4/6/8K.
RAM prefix retention, live-session reuse and SSD cache are off. Exact snapshots
restore the existing prefix; each checkpoint measures2048new prefill tokens.
MTP is off and its optimization remains paused.

Two complete process warmups, one per binary, were declared before admission.
All their outputs and timings are retained separately. Eight measured walks
follow ABBA then BAAB. No measured sample is excluded. Rates below aggregate
physical work divided by summed phase time at each depth; depths are not
pooled into repetitions. Profiled runs never enter these rates.

| Context | Control PP t/s | Candidate PP t/s | PP change | Control AR t/s | Candidate AR t/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2048 | 1625.483 | 1636.780 | +0.6950% | 27.7544 | 27.7311 | -0.0838% |
| 4096 | 1530.098 | 1541.541 | +0.7479% | 27.7558 | 27.7534 | -0.0089% |
| 6144 | 1505.332 | 1515.646 | +0.6851% | 27.7761 | 27.7586 | -0.0632% |
| 8192 | 1488.493 | 1499.431 | +0.7349% | 27.7640 | 27.7392 | -0.0892% |

At each depth, all four candidate PP samples exceed all four controls.
Adjacent PP differences range from+0.3105% to+1.0127%. The smaller AR differences
are retained, including every negative pair; no decode speedup is claimed.
The source excludes this specialization from decode, and the separate trace
has identical decode kernel counts. No new task-quality run was performed.

| Context | Four control PP samples | Four candidate PP samples |
|---|---|---|
| 2048 | 1626.350,1624.434,1627.282,1623.871 | 1635.688,1636.512,1638.004,1636.921 |
| 4096 | 1531.070,1529.762,1532.543,1527.028 | 1538.525,1542.969,1542.266,1542.413 |
| 6144 | 1507.389,1505.910,1506.476,1501.566 | 1512.070,1518.868,1517.101,1514.561 |
| 8192 | 1491.151,1487.296,1490.278,1485.261 | 1497.727,1502.359,1498.581,1499.065 |

All40original-model jobs, including warmups, preserve every output ID and the
input/cache accounting. Frozen review, exact local replay,95artifact hashes
and independent external closure pass. [All samples and receipts](../../../../../development/validation/qwen-hc-moe-next-warm-confirmation-2026-10-21.json).

## Earlier anomaly retained

R199 passed numerical and launch checks, but its first control measured only
419.905PP at2K; the later controls measured1617.301–1629.943PP. Its aggregate
+73.1%2K difference is not an optimization claim. The original command, slow
sample, telemetry and complete review remain retained. Available telemetry
cannot isolate initialization, paging, cache or host-wait causality. R200's
predeclared warmups establish a matched warmed comparison; they do not explain
or erase the earlier anomaly. Historical rates from another boot/run are not
substitutes for this matched control.

## Actual work and arithmetic

The parent combines the expert/shared outputs, updates the F32 residual and
normalization scales, and writes the existing F16 projection input. Its next
attention consumer rereads the deferred F32 normalized row for injection.
The new kernel reuses the normalized row in LDS after the old readers retire,
computes the same three injection partials, and publishes a distinct C17
one-use ticket for that adjacent consumer. The original projection, residual,
scales, weighted expert order and injection reduction remain unchanged.

This does not convert F32 data to F16. Both paths already write the same F16
projection input. The candidate independently preserves the original F32
normalization orders for that output and for injection. R195/R196 exposed
rounding/reassociation errors; both failed capsules remain retained. The R197
fix anchors those original orders and the native y-first initial dot before
later ascending stream products. No tolerance was relaxed.

R197's nine cases pass72complete native-array pairs,553392FP64 witness values,
32timed-array checks,26invalid GPU bindings and three graph replays. Complete
chain timing falls2.217024 to1.909842ms (-13.856%),6/6favorable measured pairs.
The actual model entry uses the same body and ABI, with a different symbol.
All1234parent device functions and1232metadata records remain identical.
The new kernel uses41472bytes LDS,92VGPR,38SGPR and zero private scratch.
These are compiled resources, not measured occupancy or DRAM bandwidth.

R199's separate2K/TG1 profiles verify46fused producers replacing46combine plus
46injection launches; one native final combine remains. All other prefill and
decode counts match. The target chain falls92.495528 to84.818141ms, saving
7.677387ms. Total prefill kernel time falls1272.107583 to1266.009612ms, saving
6.097971ms. Other kernels drift+1.579416ms; the sum closes exactly. Those traces
support selection and attribution, not the unprofiled throughput table.

## Shared owner and eligibility

The actual shared model owner is
`gufo::models::qwen38_flash_next::rocm::Executor::ForwardBody`, through
`CombinePrepared` and `HcMixPrepared`. Bench and server link the same owner
and GPU module. The typed C17 handoff binds residual, gamma, scales, row count,
next weights and partial buffer; a match or mismatch consumes it. It cannot
outlive one forward or alter session/cache/snapshot ABI. Eleven borrowed spans
are validated before enqueue, including the exact permitted in-place injection
alias. No fallback may rerun a producer after its residual was mutated.

Automatic selection is restricted to optimized gfx1151 ordinary2048-row
prefill, hidden2560, four streams, three injection parts, existing raw F16
projection weights and F32 injection. The next layer must be adjacent and
free of PLE/steering edits. MTP, speculative verification, batching, other row
counts and other targets keep their native selection. Those exclusions are
source/lifetime checked; they are not new MTP, concurrency or other-GPU
performance qualifications. Normal/ASan/UBSan state and binding checks pass.
The initial sandbox LeakSanitizer ptrace failure is retained; the unchanged
executables pass outside that wrapper without disabling leak detection.

R201 changes only the host default: its entire HIP module is byte-identical
to R198. `LIE_DIAG_HC_MOE_NEXT=0` remains an internal native-control override;
normal use needs no new option. R202 verifies the default launch and same-
binary matched delivery below.

## Evidence and limits

- Component: [R197 record](../../../../../development/validation/qwen-hc-moe-next-qualification-2026-10-21.json).
- Shared model preparation: [R198 record](../../../../../development/validation/qwen-hc-moe-next-model-preparation-2026-10-21.json).
- Initial model/trace result and anomaly: [R199 record](../../../../../development/validation/qwen-hc-moe-next-model-2026-10-21.json).
- Matched warmed confirmation: [R200 record](../../../../../development/validation/qwen-hc-moe-next-warm-confirmation-2026-10-21.json).

The runtime matrix observer still reports its existing dense roles; the HC
handoff has the separately pinned binding/source/launch evidence above. Broader
HC selection observability, projection/writeback fusion, context beyond8K,
C2–C8, HTTP and task-quality qualification remain open. No measured physical
bandwidth ceiling or larger-model benefit is inferred from this fusion.

## Normal automatic-default delivery — R201/R202

The final control and candidate use the **same** saved product executable.
Only the control sets `LIE_DIAG_HC_MOE_NEXT=0`; the normal candidate has no HC
diagnostic variable. Two complete warmup walks precede four measured ABBA
walks. Same physical input, core contract, PP2048/chunk2048/TG128, capacity,
cache/reset and process policy as R200; these are a distinct delivery sample,
not pooled with R200. Two subsequent2K/TG1 traces establish launch selection.

| Context | Native PP t/s | Normal PP t/s | PP change | Native AR t/s | Normal AR t/s | AR change |
|---|---:|---:|---:|---:|---:|---:|
| 2048 | 1627.304 | 1633.888 | +0.4046% | 27.7727 | 27.7803 | +0.0274% |
| 4096 | 1528.952 | 1538.653 | +0.6345% | 27.7603 | 27.7589 | -0.0049% |
| 6144 | 1505.037 | 1515.199 | +0.6752% | 27.7887 | 27.7932 | +0.0164% |
| 8192 | 1486.535 | 1497.782 | +0.7566% | 27.7632 | 27.7553 | -0.0287% |

All eight adjacent PP comparisons are favorable; no measured sample is dropped.
Every candidate PP sample exceeds both controls at its depth. Negative AR
cells and pairs remain retained. All26jobs, including warmups and profiles,
preserve expected outputs. The existing decode route and kernel counts are
unchanged. Normal selection reaches46fused producers,0separate injections and
1native final combine; there are0fused decode calls.

The target-chain profile falls92.253216 to85.029431ms (-7.223785ms). Total
prefill kernel time falls1270.697560 to1264.099429ms (-6.598131ms). Every
per-kernel delta is retained and their sum closes exactly; other kernels add
0.625654ms of drift. Profiled phase spans do not replace unprofiled tok/s.

The full current phase attribution has100%classified duration and dispatches.
The table names the execution path; F16 operands do not imply all stored
weights are F16. The dense family includes original encoded-weight paths.
These aggregate families have no measured DRAM byte count and are not used
to assert a bandwidth ceiling. The single explicit decode step is a diagnostic
profile, not a TG128 performance sample.

| Prefill family | Native ms | Normal ms | Normal share | Normal launches |
|---|---:|---:|---:|---:|
| routed experts and preparation | 389.127 | 389.124 | 30.78% | 288 |
| dense projection via F16 operands (mixed weight storage) | 350.488 | 351.899 | 27.84% | 268 |
| HC projection and mixing | 302.207 | 293.846 | 23.25% | 242 |
| GDN PLE recurrent state | 122.454 | 122.273 | 9.67% | 257 |
| attention and indexer | 44.412 | 44.443 | 3.52% | 36 |
| Q8 dense projection | 42.823 | 42.879 | 3.39% | 72 |
| Q8 activation quantization | 5.446 | 5.581 | 0.44% | 25 |
| normalization | 4.560 | 4.654 | 0.37% | 6 |
| Q8 vocabulary projection | 3.063 | 3.088 | 0.24% | 1 |
| expert router | 2.961 | 2.982 | 0.24% | 48 |
| activation and casts | 1.366 | 1.374 | 0.11% | 4 |
| expert combine and counts | 0.802 | 0.801 | 0.06% | 49 |
| embedding | 0.565 | 0.584 | 0.05% | 1 |
| runtime buffer operations | 0.422 | 0.572 | 0.05% | 242 |

The remaining routed, dense and HC work still dominate this short-context
prefill profile. Their existing P01–P07 design and qualification items remain
open; this fusion does not establish an explanation for every family's cost.
The complete prefill/decode tables, spans, gaps, p95 values, counts and raw
samples are in the [delivery record](../../../../../development/validation/qwen-hc-moe-next-product-delivery-2026-10-21.json).

Selected build: `build/q2-hc-moe-next-product-r201/synapse-lie-bench`, SHA256
`178aaea95bd15085bcc514e6a8e84689618c86f6eedc70efb67aa297840ada6a`.
Shared server: `build/q2-hc-moe-next-product-r201/synapse-lie-server`, SHA256
`fe7dd6f5c03ff6494a89903687d623638e17034e840b37d1699bf113aeef0413`.
Both contain HIP module SHA256
`febe2799fe83cf73a93d0e4dd612ee3ea7f52ae00184ffbc8f902907d1cf2cd7`,
identical to R198. This is a local build, not a server deployment or HTTP test.

R202 plan `355a1bcd0d85f30afb9f67ff460beac8f8e909cbee7d2ca1819e14e34471b2f4`;
strong `48f6432a050f1cd96698d37d83bd7f66fda38a52023e0d0da79ea1dbf4982d57`;
release `757f5f26f8ec7847f2ccb9d9b6a8e7e2323613ee30e9543e8d3017fa04ab068b`.
All83artifact hashes verify; frozen reviewer, exact GPU-masked CPU replay and
independent external closure pass. Both owned PID/group scans are empty, KFD
is empty, model metadata is unchanged and the registry matches release.
Standing original-FD/GLM-off waivers apply without a held/released-FD claim.
No owned GPU work or future grant remains.

Observed remote temperature maxima: amdgpu/temp1_input 77.000 C, k10temp/temp1_input 86.375 C. No clock/power/fan tuning occurred.
