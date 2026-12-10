<!-- SPDX-License-Identifier: MIT -->
# G01 retained baseline reconciliation

**Scope:** read-only evidence review on 2026-12-10. The results here were
collected in earlier coordinated GPU windows. New implementation and
qualification belong to separate receipts. Rates are PP / TG in tokens/s.
See [Resume here](../ROADMAP.md#current-work--resume-here).

## Halo: release, repeat and original geometry

The December 5 release plots are one walk per model and mode with 262,273
allocated positions, YaRN2, 128 physical frontiers of PP2048, chunk2048,
TG128, C1, and serving KV off. Snapshot, restore and prefix replay are
excluded from the incremental PP/TG times. The 2K row has an empty prefix.
The November 29 report shares physical input identity
`c52664c9f6e72e4bff23af9512eef0271ee9762bc0081b95cfe1f6cd0465d19e`.
Raw rates and scope come from the [November 29 report](../../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-11-29/README.md)
and [December 5 report](../../benchmarks/models/qwen3.8-flash-next/strix-halo/release-2026-12-05/README.md).

The separate retained `halo-qwen-{q2,q4}-release-prefill-abba8k-20261205-r1`
windows repeat the retained executables with the same physical prefix, chunk,
TG128, allocation and YaRN2. Their endpoint is 8K, so the first frontier
has a matched empty prefix without replay. Reported 2K PP is a harmonic
mean of two samples. These timing rows and the release rows are separately
measured results.

| 2K cell | Nov 29 release row PP | Dec 5 release row PP | Repeat Nov → Dec PP | Paired changes | Judgment |
| --- | ---: | ---: | ---: | ---: | --- |
| Q2 AR | 1572.61 | 1391.54 | 1632.21 → 1553.65 | +1.88%, −11.48% | Signs disagree. The single release drop is real as a sample. Its causal size is unconfirmed. |
| Q2 MTP | 1635.12 | 1513.68 | 1749.22 → 1514.10 | −13.52%, −13.36% | Matched loss in both orders. |
| Q4 AR | 828.06 | 881.06 | 1851.87 → 1531.59 | −19.32%, −15.12% | Matched loss in both orders despite opposite single-walk signs. |
| Q4 MTP | 889.83 | 456.01 | 1237.75 → 1592.86 | +71.60%, −14.12% | Historical controls span 929.37–1852.41. Investigate storage/page pressure and distinguish it from device work. |

Continuity test: the paired releases are exact within each executable.
Across releases the timing witness differs at 117 of 128 output IDs per
short Q2 arm and 74 of 128 per short Q4 arm. Original integrated walks also
show cross-release token drift. Test correctness/quality under the contract
before adopting an arithmetic rollback.

The independent short-capacity `halo-qwen-first2k-historic-recheck-20261205-r1`
uses 4,096 positions, native RoPE, exactly 2,048 physical IDs, chunk2048,
TG128, native C1, and serving prefix reuse off. All 24 forward/reverse order
requests and its independent review passed. The retained three executable
hashes and physical input hash matched on December 10. The grouped F32
route explains a measured portion of each MTP loss discussed below.
AR has two samples with opposite changes in both models and needs stronger
repeat controls.

| 2K native cell | November 28 replay | December 5 alpha | December 5 then-current | Historical PP sample range |
| --- | ---: | ---: | ---: | ---: |
| Q2 AR | 1612.94 / 27.92 | 1557.55 / 30.70 | 1553.67 / 30.66 | 1492.97–1753.88 |
| Q2 MTP | 1754.68 / 35.30 | 1399.14 / 35.29 | 1397.32 / 35.31 | 1749.22–1760.18 |
| Q4 AR | 1290.98 / 26.32 | 1598.86 / 28.91 | 1599.27 / 28.98 | 982.34–1882.41 |
| Q4 MTP | 1855.47 / 32.31 | 1467.83 / 33.69 | 1469.05 / 33.69 | 1854.04–1856.91 |

The 1855.47 Q4 figure is now identified and is specifically native 2K MTP.
The 1851.87 Q4 AR figure is the earlier executable at the first YaRN2
frontier under the repeated long-allocation control. There is also a
separate eight-pair Plane128 experiment at 4,096 positions: automatic
packed V measured 1702.52 PP / 26.11 TG AR, with all 128 generated IDs
matching the ordinary-V arms. The December 5 C8 with lossless packed Q4
and the 256K original-layout C1 walk use different backing and policies.

### Attribution and bounded recovery

Profiles are limited to first-chunk witnesses. They are separate from
the unprofiled throughput rows. In the 262,273-position Q2 AR and Q4 MTP
profiles, the alpha replaces twelve WMMA attention launches with twelve
scalar F32 launches.

| First-chunk profiled quantity | Q2 AR old → alpha (ms) | Q4 MTP old → alpha (ms) |
| --- | ---: | ---: |
| Attention kernel, 12 calls each | 42.58 → 217.04 | 42.08 → 213.16 |
| GPU active total | 1184.23 → 1335.71 | 1116.99 → 1298.50 |
| Between-kernel gap | 7.99 → 9.90 | 141.23 → 61.22 |
| Device span | 1192.22 → 1345.61 | 1258.22 → 1359.72 |

The alpha spends +174.46 ms (Q2) and +171.08 ms (Q4) in the attention leaf,
with other device changes contributing −22.98 and +10.44 ms, respectively.
The Q4 device gap decreases by 80.01 ms in this profile. These traces
establish a device-stage change but cannot assign the whole unprofiled
first-walk PP drop or an achieved-bandwidth ceiling. Tensor traffic for
these exact leaves was not measured.

At 4,096 positions the base C17 selector admitted the grouped F32 MTP
route only at the 262,273-position allocation. Consequently the alpha's
ordinary short MTP prefill falls back to twelve scalar attention calls.
The retained controlled original-weight comparison
`halo-qwen-mtp-first-chunk-f32-auto2k-20261205-r1` binds the automatic
grouped route specifically to the first dense PP2048 chunk. Q2 MTP improves
1400.33 → 1518.15 PP (+8.41%) and Q4 MTP 1467.92 → 1600.71 PP (+9.05%).
Both orders improve on both models. Twelve attention calls drop
330.22 → 214.57 ms for Q2 and 330.83 → 213.61 ms for Q4. It preserves
full target/restored logits and 768 generated IDs per model across the
timing and AR witness cases. The reached body uses the original F32
arithmetic. CLI and core policy guards exclude non-C1 MTP, vision,
observers, wrong chunk, later/sparse short frontiers and unsupported
model routes.

The first G01 code slice ports only the already evidenced C17 default
selector guard, separately from scheduler work. The previous executable
is an evidence lead for this guard, not a build receipt for the new
branch. Rebuild and compare the actual source with the existing OFF
diagnostic under identical weights/conditions. Require an exact logits
and output witness in that cell, and derive speed tolerance from repeated
controls. Longer prompts and the remaining MTP delta require separate
evidence. The base already contains a 262,273-position MTP selector, so
reconfirm its execution rather than introducing another implementation.

A later closed same-binary F32 dense-finalization candidate
`halo-qwen-f32-dense-finalize-product-model2k-20261205-r3` retains exact
full target/restored logits. Its Q2/Q4 AR/MTP first-chunk pairs all improve
about 1.1–2.5% and leave decode close. It belongs to its retained source
diff and build with a separate review. Keep it as a bounded candidate
until it can be isolated against the actual G01 integration.

### Preserved artifact identities

The listed scope labels are under the existing
`worktrees/q4-deepseek41-integration/evidence/` collection. Keep the
original raw logs and executables there. Locate the named artifacts in
the owner worktree or archived evidence when reproducing.

| Evidence and artifact | SHA-256 |
| --- | --- |
| First2K historic replay, `plan.json` | `bc3a9a7ac716a19253cbcda7a0d81c23e95cf5514346e081b7da1babb9b6b99a` |
| First2K historic replay, `verified-summary.json` | `b6fa308124273d53642bed9b1a77be19f104cc16f1f5e160c4c3bdad751bb85a` |
| Q2 release prefill ABBA, `first-prefill-attribution.json` | `691f9127f7b67640b8a3fba5ab907903707893304e1441b8fa209b2c61d9c642` |
| Q4 release prefill ABBA, `first-prefill-attribution.json` | `35523151e639887995b036ff6b74095611e05e399a76f88cb729d5f8ef119cc0` |
| First-chunk grouped MTP automatic qualification, `plan.json` | `3121d95a66924049c4f4ec1f7c99ccbd31ce4bfdf4338d8733313aacbb6f44b` |

Read the frozen commands with `jq -r '.work[] | [.label, .argv] | @json' plan.json`
or directly from the collected per-command JSON. Verify inputs/receipts with
`sha256sum`, and compare the raw `local-review.json` under each label.
Use the runtime registry only for fresh permission and predecessor checks.
The December 10 read-only Halo observation found SSH reachable, no PID entries
under KFD, no target listening port and the previously used executables still
present. Availability must be checked again at admission.

## Spark and Point

Spark r7 at ~2400 PP refers to the native affine4/group32 64K sample
(2384.32 / 30.65), including first sampling, rather than a fixed-2K
Antirez comparison. The retained separate original Antirez Q2 source
`7382bac210ab38cbccf4a419e580ca4d505c69bf` measures 2492.09 / 28.95 versus
its 2443.17 / 29.16 parent, C1 PP2048, chunk2048, TG32. The later cross-platform
candidate records Q2 1104.91 / 28.91 and Q4 173.07 / 22.99 at PP2048/chunk2048,
TG128. Those two latter runs are single samples. The Q4 direct four-warp
expert launches once per token, with grouped resident prefill unfinished.
This documents a Q4 porting gap and a plausible Q2 integration gap.
Restore a matched Q2 control with the same output length and dispatch
witness before selecting the last good and first bad. Keep SP16–SP18 open
under the [canonical Spark plan](../../DGX-SPARK.md). Spark development
SSH responded in the December 10 inventory; exclusive eligibility was not
established. Reference service remains frozen.

Point's [historical gfx1150 baseline](../../benchmarks/models/qwen3.8-flash-next/strix-point/README.md)
is PP 479.881 and TG 10.440, C1 PP2048/TG128, Unsloth UD-Q4_K_XL. The later
cross-platform branch retains a masked build for original Antirez Qwen on
gfx1150. Its model identity and evidence scope differ from the historical
run. The read-only Point SSH verification on December 10 failed with
`No route to host`. Retry when connectivity is restored and keep the
matched shared-change gate open.
