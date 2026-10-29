<!-- SPDX-License-Identifier: MIT -->
# Q2 BN32 complete operator — R573

Complete synthetic original-format Q2 operator; no model throughput or task-quality result.
The exact R572 client and original R571 numerical objects are unchanged. Native BN48 remains selected.

| Routing | Timing scope | Native ms | BN32 ms | Latency change | Faster pairs |
| --- | --- | ---: | ---: | ---: | ---: |
| uniform40 | prepared | 2.985121 | 4.402960 | +47.4969% | 0/6 |
| uniform40 | complete | 2.992592 | 4.429567 | +48.0177% | 0/6 |
| skewed | prepared | 2.985138 | 3.525758 | +18.1104% | 0/6 |
| skewed | complete | 2.988943 | 3.534300 | +18.2458% | 0/6 |

Each cell retains two warmup and six measured balanced AB/BA pairs, eight
replays and equal conditioning per arm. Both orders regress in every cell;
all24measured pairs lose. No outlier or minimum-gain filtering. The complete
scope charges the additional GPU descriptor map; prepared scope measures
the consumer only. Common routing preparation is already available to both.
[All32warm/measured samples](Q2-TILE32-R573-SAMPLES.csv).

All48complete parent/candidate output pairs are bit-identical.1536encoded FP64
witnesses, all guards/stores, zero input, tails, empty experts,104entry refusals,
three invalid-map snapshots and three changed-data graph replays pass.
All11actual graph nodes/108arguments/four edges and three complete loaded
images are checked. Frozen review and exact independent saved-array CPU replay
exit0;33artifact hashes verify. The6,773,614,272uncompressed output bytes
remain in the remote hash-verified archive; metadata is collected locally.

The smaller tile increases descriptors512to1024for uniform40and657to803for
the skewed synthetic routing. R571 also measured VGPR96to108 despite lower
LDS. These are verified tradeoffs, not a proven hardware cause. There is no
new quantization, original-model weight copy, model selector or occupancy claim.

Keep this width variant private. No unchanged model retry is justified by
these measured regimes; the broader P01 optimization remains open. Normal
R509/R520 and the MTP pause are unchanged. The next intake returns to the
current Q8-stored SSM projection and existing negative results before any new shader.

Strong`e7d8e71c5aa7507034813ffe54a7ecac01e689f6f9483524de8f366b84e6607f`;release`dead10da35e8477794ebfd48c0c7e2715acb9e058e58fba2dd63d695484bc365`.
Released`2026-10-29T15:06:20.907696+00:00`;CPU/GPUpeak75.250/55.000C.
Two external owned PID/start/group and KFD scans, boot/modelstat/registry
linkage pass. Leases=[]under owner waiver; no waived-lock or port check claim.
No own GPU job/waiter/reservation or future grant remains.

[Receipt](../../../../../development/validation/qwen-q2-tile32-component-2026-10-29.json).
