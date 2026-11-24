<!-- SPDX-License-Identifier: MIT -->
# Normal HC MoE delivery: R482 versus automatic R509 — R513

Distinct normal control and automatic normal HC candidate; original2048-row gate, no runtime override.
Canonical shared-core corpus walk: C1 AR/noMTP, PP2048/chunk2048/TG128,
physical 2K/4K/6K/8K, capacity262273/YaRN2, RAM0/liveOFF/SSD0.
PP measures each new2048-token suffix. Temporary prefix capture/restore
remains outside PP/TG and inside the saved original total/counters.
Two process warmups precede four measured ABBA walks. Two diagnostic
full-prefix traces are separate from throughput. Every sample is retained.

| Context | Control PP | Candidate PP | PP delta | Control AR | Candidate AR | AR delta | PP positive pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1693.616 | 1695.372 | +0.1037% | 27.759 | 27.730 | -0.1036% | 1/2 |
| 4096 | 1591.213 | 1594.083 | +0.1804% | 27.766 | 27.748 | -0.0645% | 2/2 |
| 6144 | 1562.570 | 1566.832 | +0.2728% | 27.764 | 27.756 | -0.0298% | 2/2 |
| 8192 | 1559.945 | 1564.208 | +0.2733% | 27.763 | 27.760 | -0.0139% | 2/2 |

Equal-token PP: 1600.048816 to 1603.404256 tok/s (+0.209709%).
Paired changes: +0.160469% / +0.258931%.

Equal-token AR: 27.763118 to 27.748422 tok/s (-0.052934%).
Paired changes: -0.192297% / +0.086687%.

## Separate 8K cumulative-prefill diagnostic

| HC MoE delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms | Closure ns |
|---:|---:|---:|---:|---:|---:|
| -16.543844 | +17.313692 | +0.000000 | +2.890218 | +3.660066 | 0 |

The signed ledger closes span=HC_MoE+other-overlap+gap. No profiler time is
subtracted from measured model timings. These are not sustained AR profiles.
Actual complete HC images, all46calls per chunk and unchanged other
launch geometry pass. All26frontiers and24full unprofiled128-ID vectors pass.
Retained-route parity does not establish original-F32 fidelity or task quality.

All148collected hashes, exact frozen-review replay and two external retirement scans pass.
CPU/GPU peaks 87.875/76.000C. Strong `eb481ccd2b0f496865cfdec934cdcb0d9420cc6d53ceed879f30dcd04833d0d8`; release `b59c04ef80864d5b4dd658332ab76c9e221d2fe5a34cd4ee3138707a6060b469`.
Leases=[]/owner-waived-five-fds; no waived lock was operated. Ports were
not configured or checked in this CLI-only window. No model mutation,
new quantization/activation narrowing, MTP resumption or future grant.
Publishing this result does not itself change the selected normal build.
The retained full256K HC comparison and sustained-AR assessment remain
R508/R466; this short check does not claim a new normal256Kcurve.

## Normal delivery decision

Select the already-qualified automatic R509 shared bench/server/captured build
for the existing gfx1151 ordinary-prefill C17 phase/context/shape envelope.
Retain R482 and its original measurements as the comparison reference.
R513 equal-token PP improves0.209709%,paired+0.160469/+0.258931%; all four
cell means improve and three have both pairs favorable. The2Kcell has one
slower pair; all-cell noninferiority remains unproven. Ordinary-AR dispatch
is unchanged and its guard is-0.052934%,with opposing pair changes. No
causal decode optimization or strict end-to-end AR noninferiority is claimed.

The lineage retains R501 complete-operator-5.912976%latency,R5058Ksame-binary
PP+0.226226%,R508full256KPP+0.130773%with opposing pairs,and the historical
R503private distinct-binary PP-2.869949%result. No sample is removed. This
normal comparison does not replace those observations or claim a fresh
normal256Kcurve,HTTP qualification,MTP benefit or task-quality assessment.

Root build policy now enables the identical prepared numerical body only
for optimized gfx1151 without HC private comparisons. C17 still owns every
phase/context/span/refusal/fallback gate. Numerical sources and existing
qualified binary bytes are unchanged; there is no new public CLI switch.
40distinct CPU checks,including ASan/UBSan/LSan,32build-policy cases and
7actual CMake configurations pass the completed validation. Initial old
contract-marker failure and the intermediate CMake comparison-variable
error remain retained; only the failed contract was rerun after correction.

The first post-release collector exited1 because its inherited external
checker pointed to historical R483. That checker and failed result remain
unchanged. A separately named,exact-plan-bound read-only checker verifies
the real R513 root,148hashes,two owned-identity/group scans,empty KFD,
unchanged boot/model metadata and registry release. GPU workload/reviewer
exit0 and exact saved CPU replay are unaffected; no GPU rerun occurred.
