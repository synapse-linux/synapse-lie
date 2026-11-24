<!-- SPDX-License-Identifier: MIT -->
# Full 256K prefill gap audit and prepared-boundary observer

R263 reuses the two hash-verified R261 TG1 diagnostic walks: 128 frontiers per
arm, 2K..256K, zero new inference or GPU work. R262's separate PP2048/TG128
throughput results are unchanged. Every one of 41 saved source artifacts is
rehashed before publication. The selected numerical build remains R223.

## What the saved traces establish

The union ledger closes at all 256 device windows, including overlapping launches
and every uncovered interval. These windows were heuristically grouped from
Embed2048 up to the next Embed1. They are **not exact core-prefill boundaries**:
254 of 256 core-minus-device-span residuals are negative. The initial nonnegative
residual assertion failed with actual exit 1 twice; both failures and the final
successful signed-residual replay remain. At native 2K, the core clock is
2,250,351,353 ns versus 2,257,254,796 ns for that heuristic span. This is a scope
mismatch, not negative host work or a reason to clamp the residual to zero.

The largest repeatedly uncovered interval lies between the final
`HcCombineVec4Kernel<float>` and `NarrowKernel<__half>`, on the same stream 18.
It appears 128 times per arm. Source analysis places a PLE row dependency and
host-to-device embedding publication at this boundary; names alone do not
attribute the gap to I/O, CPU scheduling, upload or device execution.

|Saved diagnostic|Gap at this boundary, all 128 points (ms)|All uncovered intervals (ms)|Boundary share|
|---|---:|---:|---:|
|profile-control-ar|150149.032|179516.708|83.641%|
|profile-candidate-ar|147699.860|171034.393|86.357%|

The next largest bracket runs from vocabulary Q8 projection to a copy kernel;
post-forward sampling/checkpoint work may occur before Embed1. That possible
inclusion is why no exact core host-cost claim is made. Kernel-only target
latencies, launch identities and output checks retain their existing scope.
No time from TG1 profiling is subtracted from a TG128 throughput run; process
user/system CPU sums are also not critical-path elapsed times.

[All 256 point ledgers](IQ2-PREFILL-GAP-ATTRIBUTION-256K-POINTS.csv),
[all 161 gap-pair aggregates](IQ2-PREFILL-GAP-ATTRIBUTION-256K-GAP-PAIRS.csv),
and the [portable audit with actual failed/successful exits](../../../../../development/validation/qwen-prefill-gap-attribution256k-2026-10-23.json)
preserve the complete evidence, including negative residuals.

## R264: precise private observation prepared, not GPU-qualified

A bounded C17 link-only observer opens a process marker at the actual Qwen
preparation submit and closes it after synchronous sequence prefill. The
selected physical frontiers are 2/8/64/128/192/224/244/256K. It pauses collection
for the other frontiers, decode, sampling and checkpoint serialization; any
initialization before the first marker remains distinguishable. Actual ROCtx
collection behavior still needs a small synthetic GPU protocol qualification.
The marker is an inner prepared subrange, not a claim that its clock equals
the outer core phase clock byte-for-byte.

The row dependency observer records reader wait,stage-copy completion and the
actual large H2D upload API. It preserves forwarded status, outputs, tickets and
errno. Its earlier version fails the new errno negative control with exit -6;
that is a deliberate CPU fixture failure,not an inference failure. No I/O
policy, workers, precision, model or numerical code changes.

Normal 19-scenario boundary fixtures and the same 19 under ASan/UBSan/LSan pass:
default-off passthrough, selected/unselected physical frontiers, opaque range 0,
original main/API failures, cancellation/resource refusal, missing/mismatched
phases, duplicate/concurrent owner, overflow, incomplete lifetime, invalid existing
or symlink outputs, and unsupported profiler control. Row forwarding/lifetime/
errno fixtures pass normally and under ASan/UBSan/LSan too.
Both focused CTests pass with the current private fixture binaries. The
historical product test directory matched no tests; it is not counted as a
successful check.

Both diagnostic executables relink the exact retained native/private objects.
Their complete HIP modules remain byte-identical to normal R223/private R260:
`dd022dc38b5a05980b7189b0ef84f4169c614f7ac19a3c83a8f527d3b1a38168`
and`71c62caddaf14d273600eb4fdbc81b74c0f5a0f4b5fd6426f87b94cd3868fb9e`.
All link inputs are hashed before/after and both GPU-masked build-info checks
exit 0. The only C++ component is the existing HSA image-reader ABI bridge.

[Exact build, input, source, command and sanitizer record](../../../../../development/validation/qwen-prefill-boundary-observer-build-2026-10-23.json).
Local peak CPU 94.625 C for the saved-data audit, 89.625 C for the observer block,
under the 98 C guard. Compilation and CPU mocks are not GPU scope, numerical model
qualification or throughput. No new remote window is frozen or admitted.

## Remaining gate within the existing roadmap item

R265/R266 subsequently close the first gate below with a corrected official
selected-region protocol. The first failed attempt remains recorded; the
successful fixture retains eight exact full arrays and every actual GPU copy
transport. This does not close model attribution. [Actual GPU qualification
and remaining work](PREFILL-BOUNDARY-SCOPE-PROTOCOL.md).

1. Qualify actual marker/pause behavior with a tiny synthetic GPU fixture,
   including deliberately unselected and post-prefill kernels.
2. Observe the same PP2048/TG128 full 256K walk history at the eight declared
   frontiers, without collecting all decode launches. Bind loaded images,
   exact output witnesses and actual C17 dependency events in the same pass.
3. Close the observed preparation/wait/copy/kernel ledger before changing any
   resource policy or selecting a context cutoff. Retain all positive cells;
   separate phase/context eligibility from an unqualified global promotion.

All 16 family/2300PP/37AR objectives remain open; MTP optimization stays paused.
