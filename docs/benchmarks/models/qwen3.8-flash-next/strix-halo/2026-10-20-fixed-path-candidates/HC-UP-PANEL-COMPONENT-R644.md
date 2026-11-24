<!-- SPDX-License-Identifier: MIT -->
# R644: actual HC-up lossless panel GPU comparison

The one synthetic GPU fixture, independent remote review, driver and exact saved
CPU replay pass. All36artifact hashes and two external retirement scans pass.
The packer preserves every original16-bit payload across eight aligned bases.
All121full output-array pairs are bit-identical to the actual native controls;
560FP64 witnesses,38graphs and all three complete loaded images pass. Inputs
are synthetic in the reached original-F16 M10240/K320 format/shape. This is
operator evidence,not original-model throughput or Terminal Bench quality.

Retain the resident panel consumers for shared C17 model-owner integration.
All three resident cells improve in both orders and all six pairs. Preparation
is measured separately as part of each complete consumer invocation; those
cells have opposite order signs. No gain from preparing a mirror on every
call is established. A persistent mirror must account for preparation,actual
eligible tensors,memory and lifetime before a model benchmark or default.

Normal R627 remains selected. MTP optimization remains paused. No minimum
gain floor,context cutoff fitted to results,or normal admission is introduced.

## Complete operator device-event times

Rows2048 in every timed cell. Negative latency change means faster. Each
sample measures32complete consumer calls after eight graph prewarm replays;
three banks,two warmup pairs and six measured pairs per cell. AB/BA are
the separate native-first/panel-first strata. Optional injection stays inside
the complete deferred consumer; preparation scope also includes the packer.

| Consumer | Scope | Native ms | Panel ms | Change | AB | BA | Faster pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| deferred | resident-consumer | 0.934272995 | 0.877473136 | -6.079578% | -8.768730% | -3.315098% | 6/6 |
| deferred | prepare-plus-consumer | 0.934812129 | 0.934932510 | +0.012878% | -2.713519% | +2.818538% | 3/6 |
| deferred+injection | resident-consumer | 1.416119496 | 1.369435509 | -3.296614% | -4.903816% | -1.662213% | 6/6 |
| deferred+injection | prepare-plus-consumer | 1.415949484 | 1.415391604 | -0.039400% | -1.839361% | +1.790689% | 3/6 |
| Q8-norm-view | resident-consumer | 0.988642852 | 0.906096170 | -8.349495% | -10.938857% | -5.678692% | 6/6 |
| Q8-norm-view | prepare-plus-consumer | 0.989621778 | 0.966971716 | -2.288759% | -4.893117% | +0.395552% | 3/6 |

[All96warmup/measured event samples](HC-UP-PANEL-COMPONENT-R644-SAMPLES.csv) retain
every sign. Timing excludes host transfers,raw archive writing,FP64 review
and CPU hash/replay work. The preparation scope is measured after the same
declared warmup protocol;it is not cold-cache evidence. Subtracting its means
from the resident means would not isolate packer latency or physical traffic.

## Numerical, graph and module checks

- Eight full raw pack records:26,214,400original elements,all65,536half bit
  patterns and independent source/mirror/guard permutation checks. No float
  arithmetic or conversion participates in packing.
- 35records at96/127/128/129/2047/2048/2049rows;asymmetric,zero,subnormal
  fixtures,both consumers,optional injection and six changed-input replays.
- 121full output-array pairs,including16optional-injection pairs; all
  publication guards and unused output arenas retain their required bytes.
- 560independent FP64 witnesses; maximum absolute error5.8631906996176042e-08.
  The frozen checker exercises one-bit and wrong-witness rejection. Exact
  native/private bits are a separate gate from the FP64 tolerance.
- 38graphs bind complete function,argument,dimension and dependency records.
  Both combined native/private consumer images and the raw packer image
  are captured in full and match the pinned embedded images.
- R643 separately proves all50native full functions and resource metadata
  unchanged; both private kernels retain native WMMA/barrier counts,LDS and
  scratch. Static resource equality is not a measured occupancy cause.

Current evidence identifies a complete-consumer timing benefit for resident
packed weights. It does not isolate cache/TLB transactions,physical bandwidth,
clock effects or the cause of the order asymmetry. No rate is normalized or
rescaled,and no crossing workload average is presented as model PP/TG.

## Closure and next gate

Run`lie-hc-up-panel-20261031-r644`,planSHA256`cd1d3b2a305c9a99b5a01ec257164de10225679f69e6652093148749c311cbdc`.
Driver elapsed44.248922s;fixture/review/driver exit0,no timeout.
StrongSHA256`a3914128d5aaf2501d8cb0e59ad7c167a52baa46fd93647341f748df490853c9`;
releaseSHA256`0ce2fced9bae3e8f93b6b5b6c436c313e77e1e89acdec1e9fe4fb66b9dd30a19`at`2026-10-31T04:40:38.660122+00:00`.
Two external scans find ownedPID/start/groups absent,KFDempty,unchanged
boot/model metadata and the exact registry release tail. Scans precede the
saved local CPU replay; no later fresh scan is claimed. Waived leases/ports
remain empty: no waived operation,port availability check or future grant.

The lossless collected archive is1601929713bytes,
SHA256`a754e92f9f5c3db3c902e60b7a3c87e2033fb5ad602998fbc9b5af49797a1dae`. Full original bytes remain local;
numerical binaries and raw archive are not added to Git. The initial CPU
outer-envelope mock-role-order failure remains preserved;its correction
changed no GPU qualifier,kernel,frozen reviewer or measured request.

- [x] Execute and review the complete actual GPU fixture and all samples.
- [x] Collect/hash,two external retirement scans and exact frozen CPU replay.
- [ ] Add shared C17 immutable-mirror ownership,actual tensor eligibility,
  accounting and ordered preparation/lifetime;connect real model callers.
- [ ] Build/bind bench and server over that same owner,then qualify matched
  model outputs,resource fit,preparation cost and C1 PP2048/TG128 walks.
- [ ] Admit any beneficial model path only after that gate. Overall P05
  and the2300PP/37ordinaryAR objective remain open.

[Bound source/command/result receipt](../../../../../development/validation/qwen-hc-up-panel-component-r644-2026-10-31.json).
[R643 implementation](HC-UP-PANEL-IMPLEMENTATION-R643.md).
[Frozen scope](HC-UP-PANEL-COMPONENT-R644-PLAN.md).
