<!-- SPDX-License-Identifier: MIT -->
# R707: actual ordinary-AR HC-down row-pair GPU comparison

The exact R706 numerical object runs on `.157`/gfx1151. Correctness, actual
loaded code/graphs, review, replay and retirement pass. The private two-output-
row instance regresses in every measured pair and both order means. Keep it
OFF; normal R654 remains selected. No original-model PP/TG or task quality
is claimed from this synthetic complete-operator result.

| Complete HC-down operator | Native | Two output rows/block |
|---|---:|---:|
| Mean per call | 30.678953142 us | 31.873262179 us |
| Latency change | - | +3.892926303% |
| Native-first latency change | - | +3.983531174% |
| Candidate-first latency change | - | +3.802411631% |
| Faster measured pairs | - | 0/6 |

No arbitrary gain threshold is applied. All slow samples and both warmups
are retained. This concrete result supplies no reason to retry the unchanged
instance in a model benchmark; it does not veto the HC family or another
regime/layout. Lower source input traffic is not a measured acceleration.

## Actual boundary and numerical evidence

Both arms consume original F16 weights M320/K10240 and one F32 input row,
then publish all320 F32 outputs. The native grid is320, the candidate160;
both use512 threads and preserve the per-output ordered FMA and wave32 /
16-wave reduction. No normalization, SiLU, weight packing, activation narrowing
or model representation changes are hidden in one arm. The exact R706 object
is imported without numerical recompilation; all32 original functions/metadata
remain exact. Actual full loaded33-function module SHA256:
`ecce631a4a662328d5c61e1ca07422c4d1f132a6636f46b7a83e0163cbefad15`.

- Fifteen direct cases cover three allocation origins and five asymmetric,
  large-finite, sparse, half-subnormal and zero patterns. Three changed-input
  graph replays and16 distinct timing-bank references complete34 operand cases.
- All162 full output pairs pass bit comparison, guards and input immutability.
  An independent CPU reader checks all320 rows/case against FP64:10880 rows.
  It rejects34 one-bit mutants from the actual saved arrays. All256 complete
  timed output arrays pass against their retained references.
- The three actual graphs have34 nodes,31 edges and102 explicit pointer
  arguments. Native/candidate symbols, distinct loans, grids,512-thread blocks
  and dependencies all verify. Twenty-two invalid GPU bindings refuse without
  output mutation. Preparation's42 CPU refusals/mode and24 machine-order controls
  retain their separate CPU/static scope.
- Fixture, frozen reviewer, original driver, collector and exact saved-array
  CPU replay exit0. All29 artifact hashes verify,28 locally collected. The raw
 225024136-byte uncompressed archive stays remotely retained and hash-bound;
  its compressed size is 180912380 bytes, outside Git.

## Every timing sample

Each event spans12 graph replays of16 distinct matrices:192 complete matvecs.
Each arm first executes128 conditioning graph replays, equally excluded from
the event. Timing weights total104857600 bytes. These source bytes are not a
physical cache-residency or DRAM-counter measurement. The first two rounds are
predeclared warmups; first=0 is native-first and first=1 candidate-first.
The table gives total event milliseconds per192 calls, not per-call latency.

| Round | Warmup | First | Native event ms | Candidate event ms |
|---:|---|---:|---:|---:|
| 0 | True | 0 | 5.88660097 | 6.12259197 |
| 1 | True | 1 | 5.89271879 | 6.12495279 |
| 2 | False | 0 | 5.88923883 | 6.13027287 |
| 3 | False | 1 | 5.90247917 | 6.11391306 |
| 4 | False | 0 | 5.88751793 | 6.11887312 |
| 5 | False | 1 | 5.89395905 | 6.11479282 |
| 6 | False | 0 | 5.88551998 | 6.11671305 |
| 7 | False | 1 | 5.88343906 | 6.12343311 |

[All raw event samples](HC-DOWN-ROWPAIR-COMPONENT-R707-SAMPLES.csv).

Sampled fixture CPU/GPU peaks are 58.250/50.000 C, under the
100 C CPU bound. Sensors cover the whole command, including preparation and
compression, and are not event-aligned. No occupancy, register, cache, clock
or physical-bandwidth cause is established. The resource/source tradeoff is
recorded in R706; this timing result qualifies only its concrete operator scope.

## Actual tests, failure and closure

The independent reader passes32 CPU negative controls, including strict warmup
types, graph arguments/grids/dependencies/loans, missing archives, guards,
nonfinite inputs and wrong full-row FP64 output. The unchanged owned-lifecycle
helpers pass60 method/failure/stage controls and20 fresh-state controls. The
first local qualifier link exited1 at the missing existing C17 inject-parts
policy dependency. Adding the existing token-ops source resolves it; original
argv/log/exit1 remain. No numerical object rebuild or GPU work came from that
failed local link.

Plan `e1f129a3aaf97e140955bd950b2e1af3e8c3c4d2301d366d849a450f240669d0`; strong
`31cd607598ccd7f93cce557c92255bffa901fde5a237912c89141300e00d6603`; release
`0350fbdf81b6265080648094ad395f39a041c1b5b6553f70018be026c0839f76` at `2026-11-01T03:31:18.886865+00:00`.
Two saved external scans verify owned PID/start/groups absent, KFD empty,
unchanged boot/model metadata and exact registry/receipt links. Owner-waived
leases=[] and ports=[]: no five-lock or port-scan action is claimed. Scans
precede CPU replay; no later live scan is asserted. No owned job, waiter,
reservation or future grant remains from this scope. No remote build/install/
tuning/model hash/conversion/cleanup or foreign process termination occurs.

The next distinct intake re-audits dominant ordinary-AR Q8 lossless delivery /
layout against current callers and historical evidence. HC rowpair and fixed6144
stay OFF. The PP2300/ordinary-AR37 objectives remain open, normal R654 remains
selected and MTP optimization stays paused. R702 remains the latest model test.

[R706 implementation and preparation tests](HC-DOWN-ROWPAIR-PREPARATION-R706.md).
[Latest complete PP2048/chunk2048/TG128 model test](SSM-GROUP8-MODEL256K-R702.md).
[Typed result](../../../../../development/validation/qwen-hc-down-rowpair-component-r707-2026-11-01.json).
