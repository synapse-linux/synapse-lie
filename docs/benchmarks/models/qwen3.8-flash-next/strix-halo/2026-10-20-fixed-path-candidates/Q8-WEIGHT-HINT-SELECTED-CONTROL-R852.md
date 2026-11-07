<!-- SPDX-License-Identifier: MIT -->
# Weight-hint qualifier with the selected CU control: R852

**Update,2026-11-07:** actual R858/R860 builds,15 CTests,complete machine/IR
and loaded-image audits and R861 GPU qualification now pass. Latency improves
0.226%/0.588% on the two reached shapes,12/12 pairs each. Model integration and
canonical model PP/TG remain open;R757/MTP unchanged. Historical preparation
observations below retain their original scope.
[Actual result,failures and remaining checklist](Q8-WEIGHT-HINT-OPERATOR-R861.md).

The private R851 candidate now has source-bound full-operator client wiring
and a complete saved-result reader. Actual local dispatch/reader checks pass.
The HIP numerical candidate/client, actual GPU outputs and performance remain
**unqualified**. No selected model path or running Mini build changes.
[R853 prepares the full-machine build gate](Q8-WEIGHT-HINT-MACHINE-GATE-R853.md)
against the actual selected reference and reconciles original tensor/call costs;
it does not close the actual candidate HIP/device/performance gates.

The original shared Q8 operator fixture defaults to the historical WGP
`mul_mat_vec_q8_k_cooperative` control. That is appropriate for its original
CU-versus-WGP experiment, but would conflate execution mode with R851's new
weight-load hint. The new private composition instead calls:

| Role | Exact private entry | Required graph identity |
| --- | --- | --- |
| Control | `lie_qualify_q8_cu_mode` | Already selected `mul_mat_vec_q8_k_cu_mode` |
| Candidate | `lie_qualify_q8_weight_cache_hint` | New `mul_mat_vec_q8_k_weight_hint` |

Both roles retain one output row, 64 threads and CU mode. No WGP control is
admitted by the new reader. This is prepared wiring, not proof that either
imported object has already linked or run in this new comparison.

`q8-weight-cache-hint-client-compose.py` applies seven reversible edits to
the complete existing `q8-k-row-pairs-gpu.cpp`: role guards, private header,
control graph identity, candidate submit, native submit and build-info fields.
The full inverse restores every original byte. Operands, complete-array
records, encoded FP64 reference, graph lifetime/dependencies, conditioning,
balanced timing order, event boundaries and cleanup remain unchanged source.
The original shared C++ fixture is not edited or copied into another source
implementation. The generated client is build output only.

The common two-object CMake recipe now accepts this private scope and composes
the client before compiling. It imports both prebuilt numerical objects by
explicit absolute path and SHA256; the new candidate symbol must match the
expected signature. The control must provide the CU entry that the composed
client actually calls. The native and hinted full GPU image/function/resource
audit is still required before any numerical or timing qualification. No
production option, model selector or automatic GPU admission is added.

## Actual local checks

Two C++20 programs compile actual sections of the composed client, including
its `Names`, candidate-submit function, borrowed binding and native-submit
lambda. Host-only leaf recorders verify that each arm calls only its correct
entry with the original binding, request and stream pointers. Separate negative
return values also remain distinct. Both O3 normal and combined ASan/UBSan with
leak checking pass. These recorders do not execute real HIP entries or a GPU.

Twenty-one missing/duplicate/already-edited source mutants are refused. Three
actual compiler cases also reject missing, disabled or conflicting qualifier
roles, with the intended guard diagnostics. The final source-bound batch has
seven actual commands: four successful compile/execute commands and three
deliberate compiler refusals. The first smaller dispatch batch also passed;
there is no discarded failure in this block.

The new reader uses the unchanged original array/FP64, same-geometry graph,
conditioning/timing and complete-loaded-image comparison functions. Five actual
CPU test methods pass, including one complete **artificial reader fixture**:
103 output pairs, 76 FP64 witnesses, 168 timed-array records and three changed
activation replays. The toy integer operands and artificial module bytes
test the reader; they are not measured GPU results, executable GPU modules or
original-model inference. Thirty-three adversarial scope, stage, receipt,
case, pointer, geometry, edge, conditioning and module cases are refused.

An independent saved-output/source reconciliation passes and verifies that
the original shared GPU fixture/oracles and all R851 numerical/transport inputs
remain unchanged. Source pins are explicitly recorded **after** these checks;
they are not retroactively described as a frozen pre-admission plan. Peak
sampled local temperature56C<98C. CMake/CTest and the complete HIP client have
not been configured or executed on this SDK-less local machine.

## Remaining qualification

- [x] Source composition binds selected CU control and distinct hinted entry.
- [x] Real composed dispatch sections compile/run in normal and sanitizer modes.
- [x] Wrong source/role configurations and stale WGP reader scope are refused.
- [x] Complete reader/oracles pass their explicitly synthetic CPU fixtures.
- [x] Imported-object component build and CLI checks are prepared.
- [x] Actual pinned candidate HIP build and complete native extraction-neutrality
  / function / descriptor / resource audit; no load-sentinel substitution.
- [x] Actual imported-object client link, masked build-info/CLI and declared CTests.
- [x] Full GPU arrays, changed-input graph replay and actual loaded-image custody.
- [x] Balanced original-format full-operator timing for both supported M shapes.
- [ ] Only after those gates, separate common-core model integration and a
  canonical model comparison. No predicted speed or fitted default selection.

R848 remains the only admitted .157 scope. The same original first-task runner
is verified live at04:06:13UTC; zero tasks are terminal. Formal thinking remains
off and MTP active; the previously recorded cross-response repetition is not
excluded by zero within-response loop/error counters. No harness, sampling,
timeout, server, task sequence, restart or parallel GPU build changes.
Prepared HC-down work still comes first after actual Mini retirement; any
subsequent scope needs fresh predecessor/live checks. No future grant.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r852-q8-weight-hint-selected-control/`,
`attempt2/verification.json`, actual command/thermal records, reader output,
post-check source pins and `review.json`. New code is first-party MIT; original
Gufo/MIT numerical provenance remains unchanged. No DS4/sibling import.
