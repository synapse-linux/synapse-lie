<!-- SPDX-License-Identifier: MIT -->
# R660: frozen descriptor-reuse Q2 operator scope

Run `lie-q2-reuse4-20261031-r660`, plan SHA256
`0773676f25e8ef60d818d291ceb971dea99d54b82fabbcfc229ba7f95b7033e2`.
The plan/source/client hashes are frozen before stage. This is one synthetic
original-format Q2 operator comparison, not model inference or a PP/TG test.

The exact R659 native and reuse-aware numerical objects are reused. One
GPU-masked build-info and one complete fixture compare fixed original Q2_K
operands, M2560/logical K640/physical K768, BM128/BN48/BK2, block256/wave32.
Only coordinate selection changes; low16 expert equality within a physical
four-descriptor group selects group4 or native coordinates. No packing,
requantization, numerical-order change or normal-model dispatch change.

Required gates:33 complete output-array pairs,1056 independent encoded FP64
witnesses, full guards/tails/sparse/nonpadded descriptors/zero input,112
invalid-call refusals, original12 arguments plus typed uint32 count/frame100,
one two-node graph/one edge, three changed-activation AND changed-descriptor
replays at unchanged addresses, and both complete actual loaded images.

Complete eager operator plus stream synchronization wall timing includes all
selector overhead. Per distribution:two warmup and six measured pairs,three
of each AB/BA order,two conditioning calls and eight timed calls per arm.
All16 pairs and all results,including regressions,remain retained. There is
no minimum gain floor,synthetic-pattern selector or fitted context cutoff.

Fixture maximum600s,whole window1800s,CPU100 C. The keeper owns collection,
independent review,two retirement scans and strong closure,release,and external
verification. Original-model access is stat-only. No GPU/model build,heavy
model hash,conversion,install,tuning,service,cleanup or Terminal Bench.
Owner-waived leases=[]/ports=[];no waived action is claimed. No future grant.

Before freeze:47 exercised keeper controls and18 fresh-state refusals pass.
R658 strong/release/review/replay are checked;all38 predecessor artifacts are
freshly rehashed remotely. Live boot/registry/KFD/model stat/CPU/RAM/disk pass.
Runtime repeats live gates before stage. The preparation/freeze itself is not
GPU admission. Normal R654 selected,MTP optimization paused.

## Actual admission and closure

Admitted `2026-10-31T14:44:35.876193+00:00`,supervisor PID/start
`192326/85903914`. Masked preflight,fixture,frozen review and original driver
exit0;driver34.231s. No retry or replacement run.
Strong SHA256 `28051478c62a26a560e8386e33697ef6077b61efe17ac9e87ba4f55a1eb90462`.
Release SHA256 `9a6e0b6348b4e2f78ffb9ac8ba813833e78bb38ab3f23bde1996b78ed8620424`
at `2026-10-31T14:45:00.280823+00:00`.
Both external scans and exact full saved CPU replay pass;40 hashes verified.
External scans precede replay;no extra later free-machine check is claimed.
No owned GPU job/FD/lease/waiter/reservation/future grant remains.

[Actual arrays,graphs,timing and all samples](Q2-REUSE4-COMPONENT-R660.md).
[R659 source/build/CPU checkpoint](Q2-REUSE4-PREPARATION-R659.md).
