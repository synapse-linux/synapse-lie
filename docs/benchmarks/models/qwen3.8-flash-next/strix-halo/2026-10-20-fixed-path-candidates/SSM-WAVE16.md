<!-- SPDX-License-Identifier: MIT -->

# SSM wave ownership — October21

The sixteen-wave SSM candidate is exact on the complete retained fixtures but
slower than the current eight-wave operator. Keep it diagnostic-only, excluded
from the ordinary build and without a model caller.

| Complete Q8/F16 projection plus convolution | Mean ms/call |
| --- | ---: |
| Native eight waves |4.388341|
| Diagnostic sixteen waves |5.476931|
| Latency increase |24.806%|

All six measured alternating pairs regress. Two warmup pairs and every slower
sample remain retained. These are component times, not model PP/TG rates.
No inference, quality score, achieved-bandwidth ceiling or model-speed gain is
claimed. The unrelated R124/R125 cache measurements use the unchanged product.

## Measured hypothesis and actual wiring

The current R122 original-model trace attributes about598 ms over four PP2048
frontiers to the SSM Q8/F16 projection/convolution. This experiment changes
cooperative wave ownership, not the stored format, output tile, K16 WMMA
product order, output grid, convolution or original256-thread boundary kernel.
Each CTA still computes256 feature rows by128 tokens. Sixteen waves share the
native eight transpose slices in two cohorts, adding one CTA barrier.

The native per-thread logical accumulator slots fall128->64, but the compiled
VGPR count rises220->256. SGPR19->20, LDS49152 bytes in both, zero private
scratch and spills. Static instruction count3877->3602 does not establish speed.
This is a different hypothesis from earlier tile/aspect and planar-operand
negatives. Original encoded weights remain44,564,480 bytes; this candidate
claims no weight-traffic reduction or measured DRAM bandwidth.

- Plan: `lie_qwen_f16_ssm_wave16_plan_make`, C17 shape/launch contract.
- Device entry: `DenseF16SsmWave16Kernel`, shared original numerical body.
- Owner entry: `lie_hip_qwen_f16_ssm_wave16`, enqueue-only borrowed buffers.
- Actual caller: `tools/qualification/ssm-wave16-gpu.cpp` only.
- Compile gate: `LIE_QWEN_SSM_WAVE16_DIAGNOSTIC=1`, dedicated qualifier.
- Normal model selection/allocation: absent; ordinary AR and MTP remain native.

The code derives from the existing owned numerical port with its original
MIT/SPDX provenance, pinned upstream source
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. No additional donor code was imported.

## Preserved launch failure and correction

R126 exits1 before the first compared case with `unspecified launch failure`.
The component is not numerically or performance qualified by that attempt.
Its exact source, fixture binary and21 artifact hashes are retained; strong
closure/release and independent external verification pass.

The diagnostic's preprocessor-disabled planar branch left its preceding
`else` attached to a `static_assert` declaration. The native dispatch chain
therefore remained reachable after the sixteen-wave launch, using512 threads
for a native kernel declared for256. The corrected single `if constexpr`
chain selects exactly one projection plus its original boundary launch.
Host disassembly reduces launch sites3->2; all23 device functions, including
the new candidate, remain byte-identical after this host-only fix.

R128's graph gate verifies four kernel nodes for the combined two arms:
three256-thread nodes (native projection and both boundary kernels), and
one512-thread projection with the expected grid. Extra native dispatches now
fail that gate before graph replay or timing. The source correction preserves
the nine normal public host entries byte for byte against the retained parent.

## Executed numerical and timing scope

R128 qualifies rows1024/1025/1055/1056/2047/2048/2049, three captured-graph
continuations with changed input, and one complete timing reference. Full
projection/convolution allocations include poisoned unwritten interiors,
guards and complete inactive tails; all required raw boundary/Z and convolution
stores are checked finite. The C17 builder accepts1024..8192 rows, but GPU
qualification here reaches only2049; no larger runtime envelope is admitted.
The original Q8 codes/scales, F16 input, convolution
weights and history remain unchanged before and after all calls.

All22 complete array pairs match exactly,44 FP64 dot witnesses pass,22
one-bit corruptions are rejected and19 invalid bindings refuse without stores.
Three distinct44.56MB weight banks and independent output destinations per arm
avoid merely recycling one matrix. Both complete output arrays from each of48 timed calls are
compared against the retained full reference before reuse. Two warmup and six
measured alternating three-call graph pairs retain every observation.

The exact1,462,789,143-byte gzip archive remains on the remote owned run.
An independent GPU-masked CPU replay rechecks every saved array and its hash
after release; it is not a CPU model forward. All21 artifact hashes verify,
20 locally and the raw archive remotely. CPU peaks72.75C, GPU52C. Focused C17
launch checks pass normally and under ASan/UBSan separately from GPU evidence.

R129 compiles the ordinary provider object with no diagnostic definition.
All22 original device functions and all9 public host functions are byte-
identical; the extra kernel/entry are absent. This candidate is not admitted
into a production binary, so there is no new model-throughput claim or
additional unchanged-product throughput rerun.

## Receipts and next boundary

R128 plan `17e52024eeda6204b8286c21beaf8de32d9b34d79e30e8d056cc3268677553f1`;
strong `4e5095a345a4738c6c1ade5a2da8ac848ed5653d0557a3948cc054651be4da98`;
release `82d284530fc8a73e85f31f6afc1c1c4beab01685b174ec5870a0961d2e6a9399`.
Two external owned PID/group scans are empty, KFD empty, model metadata
unchanged and registry release tail exact. Owner FD/GLM-off waivers apply;
there is no held-FD claim, waiter, reservation or future grant.

[Structured qualification](../../../../../development/validation/q2-ssm-wave16-2026-10-21.json).
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r123-ssm-wave16/`,
`r126-ssm-wave16/`, `r127-ssm-wave16-dispatch/`, `r128-ssm-wave16/`,
`r129-ssm-native/`.

Larger projections, HC/GDN ownership, readiness and ordinary-AR optimization
remain open. This closes one negative geometry experiment, not the broader
performance target. The owner's automatic RAM-snapshot sizing question was a
separate open shared-core requirement at this component report. The subsequent
[automatic RAM delivery](AUTO-RAM-CACHE.md) implements and qualifies bounded
Qwen text AR/MTP sizing independently; it changes no SSM numerical result.
