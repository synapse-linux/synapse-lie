<!-- SPDX-License-Identifier: MIT -->
# Wider IQ2 feature ownership: BN128 component improves

R389 doubles paired gate/up feature ownership from 64 to 128 outputs per CTA,
retaining eight waves and the original numerical expressions. The complete
48-operator mixed replay improves from 227.435308 to 221.556152 ms
(latency -2.584979%). All six measured pairs and both
execution-order strata improve. Retain this BN128 instance for model qualification;
normal model selection is unchanged and no model PP/TG gain is claimed.

| Changed token width | Native mixed48 ms | Candidate mixed48 ms | Latency delta | Favorable pairs |
|---:|---:|---:|---:|---:|
| 128 | 227.435307778 | 221.556151889 | -2.584979% | 6/6 |

[Summary CSV](IQ2-FEATURE-WIDE128-COMPONENT.csv) and
[all warm and measured samples](IQ2-FEATURE-WIDE128-SAMPLES.csv).
Native-first/candidate-first strata are -2.551009/-2.618875%.
All eight alternating pairs remain: two declared warmups, six measured pairs,
two full conditioning passes and three timed full passes per arm. Each pass
runs 48 wide-before-tail operators/96 kernels with 48 distinct synthetic encoded
weight banks. Timing is eager stream-synchronized wall time, without a profiler.
Real captured counts/maps are preserved, while weights/activations and original
gather locality/cache/allocation context are synthetic or unknown. This is
neither model throughput nor physical DRAM bandwidth evidence.

## Preserved numerical contract

The [R387 preparation](IQ2-FEATURE-WIDE-PREPARATION.md) keeps original IQ2_XXS
codes/scales, existing F16 activations, K16accumulation order, F32accumulators,
SwiGLU and output stores. Grid X halves from 10 to 5 at M640/K2560. The wider CTA reuses
activation staging across twice the features, but raises BN128 VGPRs from 142 to 232
and LDS from 25,728 to 34,944 bytes, with zero scratch. The complete measured cost includes
these resource/scheduling tradeoffs; no single cache/occupancy cause is proven.
Native BN64tail execution remains unchanged. No additional quantization,
activation narrowing, model mirror or model-file change is introduced.

The frozen checker verifies 435 complete native/candidate array pairs: 51 unique
archived pairs plus 384 exact timed-array references, including all output guards
and required stores. It independently evaluates 1,632 encoded FP64 positions,
32 per unique case. Three changed-input graph replays, 21 actual invalid candidate
ABI refusals with unchanged outputs, and all 192 actual graph nodes/2,304 argument
values/191 edges pass. Parent/candidate/carry complete HSA images match the frozen
expected files, beyond symbol presence. The unchanged array/FP64/timing readers
and rejecting CPU controls are documented in the
[R388 qualifier](IQ2-FEATURE-WIDE-QUALIFIER.md).

Independent GPU-masked CPU replay runs the same frozen checker over saved full
arrays, reproduces the remote review exactly and checks every artifact hash
before and after replay. Every native/candidate array hash matches. This proves
parity with the current parent in this tested envelope, not original-F32 model
precision or task quality. Existing F32-to-F16 weight preparation and activation
quantization remain a separate open precision gate.

## Verified closure

Run `lie-q2-iq2-feature-wide128-20261026-r389`, plan
`8bcaae73853d2d38bbecab323dac459354e73903d1ad46e24a7013fa6848024b`; source commit`8c23470b5`.
Admitted 2026-10-25T23:35:46.347661+00:00,supervisor90764/start37251604.
Masked preflight, fixture, frozen review, foreground driver, final collection,
exact CPU replay and external checks exit 0. All 35 artifact hashes
verify, with 34 metadata/image artifacts local.
The complete 2,857,707,802-byte GZip remains hash-verified/replayed
on.157; no local raw-array copy is claimed. The first metadata transfer exceeded
120seconds and exited1; its partial archive is retained. Only transfer timeout
changed for collection retry; no GPU workload or frozen assertion changed.

Strong closure SHA256 `fb6480ccececd5a45413cee46135d56c4b62d692e309489b142bbd5c1ff1585e`;
release SHA256 `a88a1e62e9a131873c4a98c3251af021b74c143b8836fb5e7818aeaeb52040bf`,
released 2026-10-25T23:38:22.581441+00:00. Two independent external own PID/start/group
scans pass with KFD empty, exact registry release and unchanged boot/model stat.
Fixture/review CPU peaks 75.125/
83.625 C, below 100 C.
Leases=[]/owner-waived-five-fds; no lock acquisition/release/reacquisition claim.
No model inference/hash/mutation, remote build/install/tuning, ports/HTTP,
foreign cleanup, owned GPU job, waiter, reservation or future grant remains.

## Next gate

Qualify the already-built BN64 width independently under a fresh frozen plan and
live checks. Keep only widths with accepted benefit, then bind the retained
candidate into shared C17 ordinary-prefill selection for both bench/server and
run the canonical PP2048/TG128 corpus walk. Do not promote from component timing
alone. MTP remains paused; 2300 PP/37 ordinary-AR and original-precision gates stay
open.

[Machine-readable result and receipts](../../../../../development/validation/qwen-iq2-feature-wide128-component-2026-10-26.json).
