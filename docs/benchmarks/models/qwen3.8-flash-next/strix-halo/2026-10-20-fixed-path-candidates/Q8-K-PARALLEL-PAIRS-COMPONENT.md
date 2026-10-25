<!-- SPDX-License-Identifier: MIT -->
# Parallel Q8 output owners: exact, but slower

R386 completes the distinct two-output/four-wave comparison against the current
native one-output/two-wave Q8 input operator. Both reached shapes regress in
every measured pair and both order strata. Keep the native implementation;
the parallel instance remains private and unselected. No model PP/TG or
task-quality improvement is claimed.

| M, with K2560 | Native ms/operator | Parallel ms/operator | Latency delta | Favorable pairs |
|---:|---:|---:|---:|---:|
| 16384 | 0.191601417 | 0.194431732 | +1.477189% | 0/12 |
| 13312 | 0.156579152 | 0.159615436 | +1.939137% | 0/12 |

[Summary CSV](Q8-K-PARALLEL-PAIRS-COMPONENT.csv) and
[every warm and measured sample](Q8-K-PARALLEL-PAIRS-SAMPLES.csv).
Native-first/candidate-first strata are+1.448087/+1.506300%atM16384 and
+1.932922/+1.945351%atM13312. Two declared warmups precede12alternating pairs
per shape; no slow samples are removed. Each arm uses the same HIP-event scope
around32replays of three distinct weight-bank calls,96complete operators per
arm. Weights/inputs are shared across arms, output buffers are disjoint, and
no profiler is active. Synthetic repeated-bank timing is not a physical DRAM
bandwidth measurement or an original-model throughput measurement.

## What changed and what did not

The [R385 preparation](Q8-K-PARALLEL-PAIRS-PREPARATION.md) preserves Q8_0 codes,
half scales, Q8_1 input bytes, ten ordered rounded products/FMA updates and
the32-lane butterfly. Each row still has two waves. Two rows share one input
scale publication in a128-thread CTA and have independent reducer waves.
Input-code reads repeat across the rows. No weight conversion, activation
narrowing, mirror or normal model route is introduced.

All96native numerical bodies, ABI and resource metadata remain exact in the
private complete module. The added entry has214static packets/35VGPR/10SGPR/
3840LDS/zero scratch/one barrier. Native one-row has175/36/11/2560/zero/one.
The lower per-thread register count and logical scale/LDS request savings
do not overcome the complete measured cost. A particular cache, occupancy,
instruction or barrier cause has not been demonstrated. The old sequential
two-row instance was also slower, but its historical rates do not isolate the
causal effect of parallel reduction in this new run.

## Numerical and actual-execution evidence

The frozen checker accepts103complete native/candidate bitwise array pairs,
76independent encoded-operand FP64 witnesses over19encoded cases,168timed
complete-array checks, three changed-input graph replays and21device-binding
refusals. Every output element and inactive guard is checked; FP64 witnesses
are selected positions, not an assertion that every array element has a
separate FP64 evaluation. Wrong-answer/guard/nonfinite/stale-input/archive
and actual-graph controls were qualified by the unchanged CPU oracle tests.

Actual five graphs expose14kernel nodes, all42pointer argument values and
nine dependencies. Native nodes use64threads and candidate nodes128, including
both timing graphs at each shape. Post-workload HSA capture matches the full
audited code image for both numerical entries. Independent GPU-masked CPU
replay uses the same frozen checker and saved arrays, reproduces the review
exactly and rechecks every artifact hash before and after replay.

This proves numerical parity for the tested operator envelope against the
current parent. It does not qualify original-model task quality or establish
that the parent's existing F32-to-F16 preparation and activation quantization
preserve original precision. That separate precision gate remains open.

## Closure and decision

Run `lie-q2-q8-k-parallel-pairs-20261025-r386`, plan
`f3fef2d4d8a2c81bf327673bfd5092d1f4a9afa443c9c67a23767bd6245a3ef1`.
Admitted2026-10-25T22:41:09.912203Z, supervisor89972/start36923943;
released22:41:18.701442Z. Masked preflight, fixture, frozen review, foreground
driver, collection, exact CPU replay and external verification exit0.
All28artifact hashes verify. Complete719,534,664-byte GZip remains hash-verified
on.157;27metadata/images are collected locally. No local raw-array copy is
claimed. An initial read-only local summary used the wrong observation field
and exited1; its failure is retained. No workload/review was changed or rerun.

Strong closure SHA256
`710ddce4fa1a973fd6e2bfeafd7afb1233f22111f3faecc3732b8301dc0224ae`;
release SHA256
`66b9f930df6933d23af7dd23a6e771d65263686f471603b71502f873b7b18ecf`.
Two independent external scans find owned PID/start identities and groups
absent, KFD empty, model/boot metadata unchanged and the exact registry release.
Fixture CPU peak72.5C, review68.125C; both below the frozen100C bound.

Leases=[]/owner-waived-five-fds; no acquired/held/released/reacquired lock claim.
No model inference, model payload hash/copy/mutation, remote build, install,
tuning, assigned ports/HTTP test, foreign cleanup, remaining owned GPU work,
waiter, reservation or future grant. Original model defaults remain unchanged
and MTP optimization remains paused.

Do not rerun this unchanged instance or add a model benchmark from this negative
result. Resume the existing dominant-prefill routed gate/up operand/fragment
reuse intake, reconciling current selected specializations and earlier tested
envelopes before another distinct candidate. The2300PP/37AR targets remain open.

[Machine-readable result and exact receipts](../../../../../development/validation/qwen-q8-k-parallel-pairs-component-2026-10-25.json).
