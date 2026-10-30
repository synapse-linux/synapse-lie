<!-- SPDX-License-Identifier: MIT -->
# R629: selected normal build, retained prefill kernel costs

**CPU analysis only. No new GPU run, kernel, default change or performance gain.**
The latest actual normal-build test remains [R628](SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md).
This intake consumes its two closed, hash-verified diagnostic profiles, using
the selected R627 captured client and the pinned R606 family classifier.
All 55 reached names per arm are classified into 13 families. No time is left
unclassified. Four actual 2048-token prefill chunks form the divisor in each
profile; the single diagnostic decode step is excluded. These are instrumented
kernel sums, not new model PP/TG rates or sustained decode evidence.

## Selected prefill costs per 2048-token chunk

| Family | Kernel ms/chunk | Share | Dispatches/chunk |
|---|---:|---:|---:|
| routed experts and preparation | 376.399357 | 29.4888% | 288 |
| HC projection and mixing | 304.571099 | 23.8615% | 292 |
| dense Q8/F16 matrix projection | 300.200737 | 23.5191% | 218 |
| GDN and PLE recurrent state | 122.612507 | 9.6060% | 257 |
| attention and indexer | 108.172277 | 8.4747% | 117 |
| Q8 and small dense projection | 48.120749 | 3.7700% | 82 |
| Q8 activation quantization | 5.230073 | 0.4097% | 25 |
| normalization | 5.053026 | 0.3959% | 15 |
| expert router | 3.003172 | 0.2353% | 48 |
| activation and casts | 1.379153 | 0.1080% | 4 |
| expert counts and combine | 0.801340 | 0.0628% | 49 |
| embedding | 0.448979 | 0.0352% | 1 |
| runtime buffer operations | 0.420908 | 0.0330% | 242 |

The first three families account for 76.8694% of selected profiled
prefill kernel time. This is a cost distribution, not an achievable speedup.

| Actual reached kernel | ms/chunk | Share | Calls/chunk |
|---|---:|---:|---:|
| `RoutedQ2HalfStorageKernel` | 149.387660 | 11.7037% | 48 |
| `DenseF16SsmLdsColourKernel` | 148.044112 | 11.5984% | 36 |
| `RoutedIq2FeatureWideKernel` | 129.607358 | 10.1540% | 48 |
| `HcDownFixedSurfaceKernel` | 87.732669 | 6.8734% | 96 |
| `WmmaCausalAttentionKernel` | 83.289943 | 6.5253% | 9 |
| `GdnRowSplitKernel` | 83.153606 | 6.5146% | 36 |
| `RoutedIq2FixedBoundsKernel` | 82.546792 | 6.4671% | 48 |
| `HcMoeHalfIssueFenceKernel` | 72.488927 | 5.6791% | 46 |
| `DenseF16GEMMKernel` | 70.495521 | 5.5229% | 36 |
| `HcQ8NormViewRegisterEvenProducer` | 54.886572 | 4.3001% | 48 |
| `AttentionFixedShapeKernel` | 46.565981 | 3.6482% | 12 |
| `HcQ8NormViewMix` | 44.056548 | 3.4516% | 48 |

[All families and both arms](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/families.csv).
[All 110 kernel rows and both arms](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/kernels.csv).

## Actual current Q2 specialization

The largest individual reached kernel is the original-format routed Q2 down:
149.387660 ms/chunk, 48 calls/chunk. The unique matching function is in the
selected normal fatbin. Its complete ELF function is checked through all return
blocks: 12 user arguments, 96-byte kernarg frame, 256 threads/eight wave32,
BM128/BN48/BK2, 96 used/reserved VGPR, 38 metadata SGPR, 18,560 static LDS
bytes, 18,944 profiler-reported LDS bytes, zero scratch, 2,641 static instruction
packets and eight static barrier sites. Static sites do not count dynamic barriers.
The generic runtime surface remains selected; the private fixed-surface variant
is not silently enabled. The actual model archive caller is `kernels.hip.cpp.o`
through `lie_hip_qwen_routed`, with the shared C17 plan and HIP dispatch.

This binds a reached trace name to a unique embedded function and preserved
model archive. R628 captured the SSM target module, not the routed Q2 module;
no runtime Q2 capture is claimed here. Static/allocated resource fields do not
establish occupancy, bank conflicts, DRAM bandwidth or an instruction bottleneck.
The tensor traffic is not priced in this intake; no physical bandwidth ceiling
or traffic-based stage priority is claimed.

## Existing experiments checked before another variant

| Candidate | Existing actual test | Retained decision |
|---|---|---|
| Q2 temporal raw-code reuse, R433 | [R434 complete operator](Q2-CODE-REUSE-R434.md): uniform +0.589%, skew +0.811% latency | Private; no demonstrated benefit in those regimes |
| Q2 BN32, R571/R572 | [R573 complete operator](Q2-TILE32-R573-COMPONENT.md): complete +48.018% uniform / +18.246% skew; all 24 pairs lose | Private; do not treat the preparation as untested |
| Q2 fixed parameter surface | [R455 full 256K decision](Q2-FIXED-SURFACE-SAME-BINARY256K-R455-DECISION.md): PP +0.047544%, opposite paired signs | No coherent full-model gain established; small component benefit retained |
| Q2 same-module packaging, R457 | [CPU preparation](Q2-SAME-MODULE-PREPARATION-R457.md) | No actual GPU follow-up identified in the retained experiment index; not a measured module-residency cause |
| HC down raw-buffer, R625 | [R626 complete operator](HC-DOWN-BUFFER-QUALIFIER-R626.md): +4.505816% latency, 0/12 faster pairs | OFF; no unchanged model retry |

These results bound specific instances, not the algorithms forever. A renewed
attempt needs a distinct, current-parent mechanism and complete operator proof;
do not repeat these unchanged variants or infer a context cutoff from one pair.
The next work is the largest routed Q2 load/reconstruction/delivery path and
the existing fixed-path alternatives, before admitting another numerical variant.
No new optimization is admitted by this analysis. MTP remains paused.

## Reader checks and limitations

Every kernel count/duration and phase total reproduces the saved R628 review.
The signed kernel/gap/overlap/span identity closes exactly for both profiles.
An unknown family is rejected. Two initial CPU reader failures are preserved:
the runtime fill symbol lacks a C++ namespace; static LDS metadata differs from
the profiler allocation. The corrections affect display/resource validation,
not the source traces, family durations, GPU code, numerical oracles or timing.
Both corrected CPU commands exit 0. No failed GPU test is hidden by this correction.

[Machine-readable receipt](../../../../../development/validation/qwen-selected-kernel-costs-r629-2026-10-30.json).
[Independent CPU verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r629-selected-kernel-costs/verification.json).
The selected normal build and latest strong/release receipts remain R627/R628.
No new stage, job, lease, waiter, reservation or future grant is created.
