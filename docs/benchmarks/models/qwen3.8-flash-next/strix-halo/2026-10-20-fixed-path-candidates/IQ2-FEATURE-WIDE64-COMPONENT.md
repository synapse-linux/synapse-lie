<!-- SPDX-License-Identifier: MIT -->
# Wider IQ2 feature ownership: BN64 component regresses

R390 doubles paired gate/up feature ownership from 64 to 128 outputs per CTA,
retaining eight waves and the original numerical expressions. The complete
48-operator mixed replay regresses from 227.872779 to 238.960620 ms
(latency +4.865803%). All six measured pairs and both
execution-order strata regress. Keep native BN64; this instance stays unselected;
normal model selection is unchanged and no model PP/TG gain is claimed.

| Changed token width | Native mixed48 ms | Candidate mixed48 ms | Latency delta | Favorable pairs |
|---:|---:|---:|---:|---:|
| 64 | 227.872779167 | 238.960620389 | +4.865803% | 0/6 |

[Summary CSV](IQ2-FEATURE-WIDE64-COMPONENT.csv) and
[all warm and measured samples](IQ2-FEATURE-WIDE64-SAMPLES.csv).
Native-first/candidate-first strata are +5.040348/+4.691679%.
All eight alternating pairs remain: two declared warmups, six measured pairs,
two full conditioning passes and three timed full passes per arm. Each pass
runs 48 wide-before-tail operators/96 kernels with 48 distinct synthetic encoded
weight banks. Timing is eager stream-synchronized wall time, without a profiler.
Real captured counts/maps are preserved, while weights/activations and original
gather locality/cache/allocation context are synthetic or unknown. This is
neither model throughput nor physical DRAM bandwidth evidence.

## Preserved numerical contract

The [R387 preparation](IQ2-FEATURE-WIDE-PREPARATION.md) keeps original IQ2_XXS
codes/scales, existing F16 activations, K16 accumulation order, F32 accumulators,
SwiGLU and output stores. Grid X halves from 10 to 5 at M640/K2560. The wider CTA reuses
activation staging across twice the features, but raises BN64 VGPRs from 104 to 159
and LDS from 17,536 to 26,752 bytes, with zero scratch. The complete measured cost includes
these resource/scheduling tradeoffs; no single cache/occupancy cause is proven.
Native BN128 execution remains unchanged. No additional quantization,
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

Run `lie-q2-iq2-feature-wide64-20261026-r390`, plan
`cf9b81ede721e5fe7100acceb4046541577120ad4b33e7c2268f6078abce7362`; source commit `8ad128361`.
Admitted 2026-10-25T23:53:58.010217+00:00, supervisor 91157/start 37359907.
Masked preflight, fixture, frozen review, foreground driver, final collection,
exact CPU replay and external checks exit 0. All 35 artifact hashes
verify, with 34 metadata/image artifacts local.
The complete 2,857,707,802-byte GZip remains hash-verified/replayed
on .157; no local raw-array copy is claimed. Metadata collection uses 600 s rather than 120 s based on the retained R389
transfer timeout. The only collector AST change is that transport bound; the
frozen workload/reviewer is unchanged and no R390 GPU command is repeated.

Strong closure SHA256 `ff1c4876e35d26dbf48748395a37c4256abca569d10ae0bac25f4a3250917c08`;
release SHA256 `f8032e96cdbb9923db742a68d29503886028aafa1cb7a69d57d9413184dbc7d7`,
released 2026-10-25T23:56:33.746463+00:00. Two independent external own PID/start/group
scans pass with KFD empty, exact registry release and unchanged boot/model stat.
Fixture/review CPU peaks 76.25/86.5 C, below 100 C.
Leases=[]/owner-waived-five-fds; no lock acquisition/release/reacquisition claim.
No model inference/hash/mutation, remote build/install/tuning, ports/HTTP,
foreign cleanup, owned GPU job, waiter, reservation or future grant remains.

## Next gate

Do not rerun this unchanged BN64 instance. Bind the independently favorable
R389 BN128 candidate into shared C17 ordinary-prefill selection for both bench/server
and run the canonical PP2048/TG128 corpus walk with native BN64. Do not promote from component timing
alone. MTP remains paused; 2300 PP/37 ordinary-AR and original-precision gates stay
open.

[Machine-readable result and receipts](../../../../../development/validation/qwen-iq2-feature-wide64-component-2026-10-26.json).
