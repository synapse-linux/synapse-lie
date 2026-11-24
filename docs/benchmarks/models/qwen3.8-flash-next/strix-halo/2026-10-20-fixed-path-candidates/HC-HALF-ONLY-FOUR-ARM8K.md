<!-- SPDX-License-Identifier: MIT -->
# HC half-only publication: recovered four-arm comparison

Canonical shared-core C1 corpus walks: PP2048/chunk2048/TG128 at physical2K/4K/6K/8K,
capacity262273,YaRN2, RAM0/liveOFF/SSD0, ordinary AR/noMTP. Temporary prefix
checkpoint capture/restore stays outside new-suffix PP/TG and inside job totals.
Three separate2K/TG1diagnostics, four declared process warmups and32measured
walks: two complete Williams squares, eight measurements/arm/context. No
slow samples removed. A depth sweep is not counted as repetitions.

The four arms are the exact R361reference, complete recovered normal R372,
recovered private R373OFF and the same R373ON. Rebuild/diagnostic/publication
contrasts are separate. Normal selection is unchanged pending assessment; this
report makes no task-quality, MTP, serving, active-cache or wider-context claim.

| Physical context | R361 PP | Rebuilt PP | Private OFF PP | Private ON PP | ON/OFF | ON/R361 |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1679.104 | 1679.308 | 1683.947 | 1681.134 | -0.1670% | +0.1209% |
| 4096 | 1576.636 | 1578.281 | 1581.923 | 1580.318 | -0.1014% | +0.2335% |
| 6144 | 1551.923 | 1552.734 | 1556.094 | 1554.326 | -0.1137% | +0.1548% |
| 8192 | 1533.808 | 1534.949 | 1537.280 | 1535.254 | -0.1318% | +0.0943% |

Rates are equal-token aggregate tok/s; original Ns and all individual samples are in CSV.

| Physical context | R361 AR | Rebuilt AR | Private OFF AR | Private ON AR | ON/OFF | ON/R361 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 27.745 | 27.732 | 27.760 | 27.740 | -0.0717% | -0.0182% |
| 4096 | 27.749 | 27.732 | 27.760 | 27.732 | -0.0979% | -0.0614% |
| 6144 | 27.777 | 27.760 | 27.766 | 27.744 | -0.0821% | -0.1206% |
| 8192 | 27.757 | 27.738 | 27.748 | 27.730 | -0.0644% | -0.0964% |

AR is a guard: the prefill-only change does not establish a causal decode gain.

All native128-output vectors and physical prefixes pass. The actual diagnostic
96native HC-down calls become96half-only calls, with no new entry in decode.
Other prefill/decode counts/geometry and every post-main full HC image pass.
Per-kernel diagnostic deltas sum exactly to kernel delta; overlap/gap changes
close each span delta. Those TG1diagnostic timings are separate from rates.

The extra shader retains the previously qualified half-output bits, FP64
witnesses, graph/argument checks and untouched F32-output proof. It omits an
unobserved F32 publication; it does not introduce a precision conversion.

Plan `30c64b0a90d1984a8dedaae9f19730ae4bf06f3241e6869b00609bf271e4048a`.
Strong `f61f21d3ead8bd9e688287130c27c3713b7cfa4819df77a1dbc03c03feb404e5`; release `3b043c3394609558cc6813f6e583373545112d255ac36d1180648ea65e84ff1d`.
All619artifact hashes, unchanged exact CPU replay and independent external retirement pass.
The original collector exited1 at a stale external-check filename from the
old three-arm order. That failure and frozen checker remain unchanged. A
separate post-release checker derives the first storage witness from the
frozen case list; all original identity/registry/KFD/storage assertions pass.
No benchmark, receipt, reviewer or input changed and no inference was rerun.
Standing owner waivers apply as leases=[]/owner-waived-five-fds; no waived-lock
ownership/release/reacquisition, assigned-port availability or future grant claim.

[All sample Ns and rates](HC-HALF-ONLY-FOUR-ARM8K-SAMPLES.csv).
[Per-context contrasts](HC-HALF-ONLY-FOUR-ARM8K.csv).

The half-only option stays OFF. Same-private ON/OFF PP regresses at all four
contexts by0.1014..0.1670%; only5/32within-block pairs improve. The rebuilt
normal route matches the retained reference (PP+0.0121..0.1043%, mixed pairs);
these small differences do not establish an algorithm speedup.

Private OFF is independently0.1519..0.2763% above rebuilt normal,30/32PP
pairs favorable. Retain this positive build-context signal for reconciliation;
its cause is unproven. All native device bodies/ABI/resources are exact, so
this is not evidence for the disabled half-only kernel. No existing positive
component result or slow model sample is discarded.

| Diagnostic contrast | HC-down delta ms | Other kernels ms | All kernels ms | Gap ms | Span ms | Closure residual ns |
|---|---:|---:|---:|---:|---:|---:|
| diagnostic | -2.387785 | -3.426034 | -5.813819 | +0.922571 | -4.891248 | 0 |
| delivery | +3.279079 | -0.878349 | +2.400730 | -1.211615 | +1.189115 | 0 |

All overlap deltas are zero. The delivery profile observes HC-down+3.279079ms;
the complete kernel/gap ledger closes its+1.189115ms span change exactly.
These are separate single TG1diagnostics, not an unprofiled speed estimate or
a proven microarchitectural explanation.
[Every per-kernel delta](HC-HALF-ONLY-FOUR-ARM8K-PROFILE-DELTAS.csv).
