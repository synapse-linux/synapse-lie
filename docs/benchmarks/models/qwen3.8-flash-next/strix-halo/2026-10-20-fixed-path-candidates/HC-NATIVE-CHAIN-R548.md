<!-- SPDX-License-Identifier: MIT -->
# Complete native-footprint HC chain — R548

Decision: `COMPLETE_NUMERIC_PASS_NO_STABLE_NATIVE_GAIN_PRIVATE`. Original numerical contract passes. The normal default
remains R509/R520; this is a synthetic complete-chain result, not model PP/TG
or task-quality evidence. MTP remains paused.

## Complete-chain times

| Order | Native ms/chain | Row16 ms/chain | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| all | 3.369332 | 3.392798 | +0.696445% | 0/6 |
| AB | 3.370357 | 3.401409 | +0.921319% | 0/3 |
| BA | 3.368308 | 3.384187 | +0.471433% | 0/3 |

[All warm and measured samples](HC-NATIVE-CHAIN-R548-SAMPLES.csv),
[means and ranges](HC-NATIVE-CHAIN-R548-TIMES.csv).

Both arms retain BM256/BN128/BK1,512threads/640CTAs,24KiBLDS and the same
157286400A+Bstage requests. Producer/in-place injection and down are unchanged.
Only the final mix assigns original independent low/high K16 chains to one
wave. Ten ordered updates/chain,rounded low+high,four ordered F32 mix FMAs,
normalization and original cooperative F32/F16 stores remain. All128F32
accumulators/thread stay;no format/precision/packing or retile change.
Static244vs242VGPR,18vs26barriers and3028vs3817packets were premeasured;
this scope does not isolate occupancy,LDS-bank or bandwidth as a cause.

Three distinct banks,24conditioning/96timed complete chains per arm/round,
two predeclared warm and six balanced AB/BA pairs;all slow samples retained.
Retain this actual native-footprint result and the R545 matched mechanism;do not repeat the unchanged layout. Return to current paid HC/Q8/routed stage attribution and specify a distinct useful ownership/delivery mechanism before a new candidate. R509/R520 and MTPpause remain.

## Actual numerical and graph evidence

All34records/272full GPU pairs/3128FP64summaries,272one-bit and612common-mode
corruption controls pass. Actual shared half tail,HC-gate subviews/backing/gap,
in-place injection and every changed-input/timed continuation stay checked.
Actual24nodes/296arguments/21edges,3changed-input replays and12invalid enqueues
pass;native geometry is checked directly,without normalizing observations.
The two loaded whole images match:observer parent is combined producer/native/
private HC image;observer candidate is unchanged down,not a second variant
module. Exact saved-array independent CPU replay matches the frozen reviewer.
All29artifact hashes verify before/after replay,
28metadata/image artifacts locally. The
10300420184Bcompressed/10450453528Braw
archive stays remote;no raw payload downloaded or replaced. No numerical
shader rebuild occurred in the qualifier or on the remote target.

## Closure

Run `lie-hc-native-chain-20261029-r548`,plan `c9958559e3cd5e5c9992db7f7fb7a12123318a25844f0dc2db61021f2f2cbefc`. Fixture/review/driver/external/CPUreplay all
exit0. Strong `2929526065d338d69e182034a1e5fae8c28fe7822ebec893e700c2e03ae65cc7`;release `a7437be40e762c255a2cc71d503ac6db7e4d5c4d63f23e868f6cefa5c5983bf6` at
`2026-10-28T23:39:50.604910+00:00`. Two frozen post-GPU/pre-CPUreplay external scans
find own PID/start/groups and KFD absent;boot/modelstat/registry match. No
extra later scans or port checks claimed. Peaks mC:`{"amdgpu/temp1_input": 54000, "k10temp/temp1_input": 73000}`,
CPU limit100C. Leases=[]/owner-waived-five-fds,no waived-lock operation claimed.
No current own GPU job/waiter/reservation/future grant. No model inference,
payload hash/transfer,conversion,remote build/install/tuning or foreign cleanup.
Broader P05/2300PP/37AR and shared-model acceptance remain open.
