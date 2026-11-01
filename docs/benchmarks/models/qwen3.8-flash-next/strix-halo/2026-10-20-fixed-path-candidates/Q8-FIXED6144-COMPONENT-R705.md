<!-- SPDX-License-Identifier: MIT -->
# R705: actual fixed6144 GPU numerical and complete-operator test

The R704 private ordinary-AR Q8 kernel has now run on `.157`/gfx1151.
All numerical, graph, loaded-image, review, replay and retirement gates pass.
The timing mean is slightly slower in both execution orders; the private
option remains OFF and normal R654 remains selected. This is a complete
encoded-input operator measurement, not original-model PP/TG or task quality.

| Measured complete matvec | Generic control | Fixed6144 candidate |
|---|---:|---:|
| Mean latency per call | 76.329949844 us | 76.350844601 us |
| Candidate latency change | - | +0.027374257% |
| Control-first latency change | - | +0.002353286% |
| Candidate-first latency change | - | +0.052399739% |
| Faster measured pairs | - | 2/6 |

No gain floor was applied. Two faster pairs and all four slower pairs are
retained. This tiny negative observation does not prove a general slowdown;
it supplies no measured benefit for this instance and no reason to repeat it
unchanged in a full-model benchmark.

## Boundary and actual numerical coverage

Both arms execute M2560/K6144/rows1,32 threads/wave32, original Q8_0 weights
and already encoded Q8_1 input through the F32 output store. Input
quantization is outside BOTH boundaries and is unchanged. The exact R704
object is imported without numerical recompilation. The actual loaded module
has97 functions and SHA256
`271c505c44f4e5fff1500c5d6eb0cd01631d8462f03ddae827585289ee811c00`.
The native8-argument and candidate3-argument symbols, all44 explicit graph
arguments, geometry,8 nodes and5 dependency edges are independently verified.

- 15 direct cases cover three allocation origins and five asymmetric/extreme/
  sparse-cancellation/subnormal/zero-scale patterns; three changed-input graph
  cases and three timing-bank references complete21 encoded operand cases.
- 45 full control/candidate output pairs pass bit comparison, guard and input
  immutability checks. All2560 rows/case are checked against FP64:53760 rows.
  The checker rejects21 one-bit output mutants from actual saved arrays.
- Three changed-input replays pass. All48 complete timed output arrays are
  checked. Twenty-two invalid borrowed bindings/regimes refuse without output
  mutation; the earlier C17/source/sanitizer gates remain separately recorded.
- Reviewer/driver/collector and independent saved-array CPU replay exit0.
  All29 artifact hashes verify,28 collected locally; the299105089-byte raw
  archive remains remotely retained and hash-bound, outside Git.

## Every warmup and measured pair

Each event interval covers96 complete matvec calls, replaying a three-bank
graph32 times. Each arm has eight conditioning replays. The first two rounds
are the predeclared warmups; six measured rounds alternate first arm.
`first=0` is control-first, `first=1` candidate-first. Values below are total
event milliseconds per96 calls; only the means above are per call.

| Round | Warmup | First | Native event ms | Candidate event ms |
|---:|---|---:|---:|---:|
| 0 | True | 0 | 7.32781601 | 7.33101606 |
| 1 | True | 1 | 7.32861519 | 7.33205605 |
| 2 | False | 0 | 7.32165623 | 7.32625580 |
| 3 | False | 1 | 7.32709599 | 7.32773495 |
| 4 | False | 0 | 7.33493519 | 7.33113480 |
| 5 | False | 1 | 7.32761478 | 7.33413506 |
| 6 | False | 0 | 7.32841492 | 7.32813311 |
| 7 | False | 1 | 7.32633400 | 7.33069277 |

[Machine-readable samples](Q8-FIXED6144-COMPONENT-R705-SAMPLES.csv).

The three weight banks total50135040 bytes, not a measured physical-cache or
DRAM-traffic guarantee. Coarse sensors sampled CPU/GPU peaks
55.875/43.000 C, below the100 C CPU bound. These samples cover
the whole fixture, including preparation/compression; their clock readings
are not event-aligned. No clock-normalized speed, occupancy, hardware-cache
cause, bandwidth ceiling or model t/s is inferred.

## Closure and remaining work

Plan `51b0061a8fee89317d82279784208939e19df2b839b5d99990305b7ba112d63a`; strong
`ad89b65b9b582feb05be38b4374c3ae09c97566e75bc5abb0403a55699d57f37`; release
`bd6c561e426a05bdf7b7885be438c3b2372abf7ab9fcc3b02f45ec553518f914` at `2026-11-01T02:46:29.208134+00:00`.
Two external scans verify owned PID/start/groups absent, KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[]: no five-lock reacquisition or port scan is claimed. The scans
precede the saved CPU replay; no later live scan is asserted. No owned job,
waiter, reservation or future grant remains from this scope.

The first publication invocation exited2 because its script had not been
created; that CPU failure is retained separately. No GPU work was restarted.
Actual bench/server model linking and selection of this private instance have
not been qualified, and no PP/TG result is claimed for it. R702 remains the
latest completed original-model benchmark. The next distinct intake is current
HC ordinary-AR source bytes/reuse from the retained R702 trace and callers,
before choosing another concrete variant. MTP optimization remains paused.

[R704 implementation and six CPU tests](Q8-FIXED6144-PREPARATION-R704.md).
[Latest original-model PP2048/TG128 through256K](SSM-GROUP8-MODEL256K-R702.md).
[Typed result](../../../../../development/validation/qwen-q8-fixed6144-component-r705-2026-11-01.json).
