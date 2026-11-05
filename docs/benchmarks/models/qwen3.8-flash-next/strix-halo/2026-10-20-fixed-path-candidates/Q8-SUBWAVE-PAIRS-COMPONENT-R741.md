<!-- SPDX-License-Identifier: MIT -->
# R741: corrected Q8 passes full GPU checks, but both shapes are slower

The current two-row/one-wave candidate has now been compiled and tested on
gfx1151. All numerical,full-array,FP64,guard,changed-input graph and actual
loaded-image checks pass. It is slower in every measured pair for both reached
shapes,so it remains private OFF. Normal R718 stays selected;MTP stays paused.

| Output rows M, K2560 | Native us/call | Candidate us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| 16384 | 191.774312 | 202.968283 | +5.837054% | 0/12 |
| 13312 | 156.784922 | 166.709988 | +6.330370% | 0/12 |

These are complete isolated Q8 operator times,not model PP/TG. Both shapes
use original Q8_0 weights,Q8_1 activations,F32 output and singleton ordinary AR.
R735 remains the latest completed original-model corpus-walk benchmark. No
new model test or speedup is claimed for this regressing Q8 variant.

## Actual correctness and timing protocol

- 13 numerical cases,103 complete output pairs and19 encoded operand cases.
- 76 independent FP64 witnesses,19 negative-output controls and intact guards.
- Three changed-input graph replays;five captured graphs,14 nodes,nine edges
  and42 actual pointer arguments checked. Actual candidate block32/two rows
  and native block64/one row are verified before adapting the graph reader.
- 168 timed complete arrays checked. All actual loaded bytes match their two
  expected full images,including the unchanged96-function native module.
- Per shape,two predeclared warmup pairs followed by12 measured pairs,
  alternating arm order. Each arm has equal eight graph-conditioning replays,
  then32 three-bank graph replays/96 complete calls timed by GPU events.
  Copies,archives and numerical oracle work lie outside those events.
- All28 pairs,including warmups and every slow sample,are published in
  [the complete CSV](Q8-SUBWAVE-PAIRS-COMPONENT-R741-SAMPLES.csv).
  Both arm-order strata regress for each shape;no context cutoff or gain floor.

The same hash-bound saved arrays are independently replayed on CPU after
release. All30 strong-artifact hashes are verified before and after that
replay;29 metadata/image artifacts are local and the full raw array archive
remains on .157 outside Git. No model payload is read or changed.

## Source correction and build failure retained

R739 had4320/16384 differing values because the compiler reassociated the
last three F32 additions. R740 compiles the correction that materializes both
final partials before adding them. Native bytes,products,FMA order and output
precision remain unchanged. R741 now passes the complete exact-output gate.

R740 compiles one candidate numerical TU and links the client using the exact
selected native object. Five actual reader/CLI/graph CTests,including
ASan/UBSan/LSan,pass. Its frozen reviewer exits1 because this author left a
stale `build` pathname where the actual directory is `client-build`.
The original failed review/window remains exit1. A separate saved-data audit
verifies682 artifact hashes,all five structured JUnit records,complete linked
images,metadata,and every reached instruction byte,without recompilation or
GPU execution. That audit qualifies the artifact for the fresh R741 scope;
it does not relabel R740 as a passed window.

The actual candidate has91 VGPR,zero LDS,zero barriers andzero spills;native
has36 VGPR,2560 bytes LDS andone barrier. Removing the barrier did not improve
this measured operator. These static resource differences do not prove the
performance cause;no occupancy or physical DRAM-bandwidth claim is made.

## Closed scope and remaining work

- [x] Compile corrected source and bind its exact object/images into the client.
- [x] Full GPU numerical,FP64,guard,graph and loaded-image qualification.
- [x] Both shapes measured in both orders;all samples and losses retained.
- [x] Exact saved CPU replay,receipt verification andtwo external retirement scans.
- [x] Keep the slower candidate excluded;preserve the R739/R740 failures.
- [ ] Broader PP2300/ordinary-AR37 optimization remains open. This negative
  does not warrant an unchanged model run or an automatic selector.

No build/install/tuning,model access,cleanup or second workload occurs in
R741. CPU100C bound,owner-waived leases=[]/ports=[],bounded keeper and owned
groups only. Both external scans find owned PID/start/groups absent,KFD empty,
boot/model metadata unchanged and receipt/registry links exact. No lock or
port scan is claimed under the waiver;no owned job or future grant remains.

Plan `5bcb78738cc17369b5f2916e224fba9ebb7e34964637f93c667af4fc55ff41d5`. Strong `3cebb6026b2f36a30a839a867119e92bf59b86e7276e438cbc0705d31a8a88ba`.
Release `80f4cdc0153896b08ecd40d77867735878f3c9dfdb5583fab23d53c6d8c0a62d` at `2026-11-05T16:11:59.212465+00:00`.
