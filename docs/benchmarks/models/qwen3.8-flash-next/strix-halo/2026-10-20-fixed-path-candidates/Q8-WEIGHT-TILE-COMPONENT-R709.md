<!-- SPDX-License-Identifier: MIT -->
# R709: actual Q8 eight-block tile GPU tests

The exact R708 object runs on `.157`/gfx1151. Packing preserves original codes
and all half-scale bits. Full numerical arrays, actual graphs/images, saved
CPU replay and retirement pass. Both ordinary-AR shapes are slower in every
measured pair. Keep the private tiled layout OFF; normal R654 is unchanged.
These are complete-operator latencies, not new model PP/TG or task quality.

| K2560, one input row | Native us/call | Tile us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| M16384 | 191.724207552 | 192.373769097 | +0.338799963% | 0/12 |
| M13312 | 156.519505729 | 157.583023177 | +0.679479176% | 0/12 |

M16384 native-first +0.320532609%; candidate-first +0.357069018% latency.

M13312 native-first +0.670455138%; candidate-first +0.688503695% latency.

Each shape retains14 event pairs: two predeclared warmups and12 measured
pairs, alternating order. Each event covers32 graph replays of three distinct
matrices:96 complete matvecs, after equal128 conditioning graph replays/arm.
Packing, copies, graph creation, archiving and CPU oracles are excluded equally.
No physical-cache, bandwidth ceiling or clock cause is established.
[Every event](Q8-WEIGHT-TILE-COMPONENT-R709-SAMPLES.csv) and
[all separate packing observations](Q8-WEIGHT-TILE-COMPONENT-R709-PACKING.csv).

Packing observations span0.508548-0.524667ms for M16384 and0.433149-0.442749ms
for M13312 over17 actual prepares; these are not repeated latency trials.
The272-byte tile retains eight34-byte original blocks. A future model mirror
would add2038824960B for48 matrices while retaining original weights for
prefill/MTP. This negative instance adds no model allocation or integration.

## Actual numerical and launch tests

- Eight packing-only GPU cases cover1/7/8/9/255/256/257/65536 blocks, partial
  tiles, unused poisoned bytes, guards and immutable source; all65536 original
  half-scale bit patterns, including NaNs/signs, are copied without conversion.
- Ten asymmetric direct matvecs cover both reached M shapes and five patterns:
  mixed finite, signed extremes, sparse, half-subnormal and zero weights.
  Three changed-input graph replays and six distinct timing-bank references
  complete19 finite encoded operand cases.
- All103 full output pairs are bit-exact with guards/inactive rows retained.
  An independent FP64 reader checks all286720 output rows, not just witnesses,
  and rejects19 one-bit defects in the actual saved outputs. All168 complete
  timed arrays reproduce their retained references.
- Five actual graphs bind14 nodes,9 edges and42 pointer arguments, both real
  symbols, distinct loans/outputs and64-thread geometry. Eight invalid actual
  GPU bindings refuse without changing poisoned outputs.
- The exact R708 numerical object is linked without recompilation. All96
  native functions/full metadata remain exact; the loaded98-function module
  adds only the packer and tiled consumer. [Separate CPU/static preparation](Q8-WEIGHT-TILE-PREPARATION-R708.md).

Fixture, frozen reviewer, driver, collector and exact saved CPU replay exit0.
All27 hashes verify;26 metadata/image files are collected locally. Raw arrays
remain remotely retained and hash-bound, outside Git.
Compressed raw archive 1422692150B; frozen uncompressed layout 1577911290B.

The independent reader rejects222 synthetic evidence defects. Retained lifecycle helpers pass60 method/failure/stage and20 fresh-state controls.

Initial local failures remain: the composer falsely recognized an existing
sibling conditional as a repeated edit; tile-specific names fix that ambiguity.
The auditor initially omitted compiler-hidden packer arguments, now explicitly
bound in its280-byte ABI. The first fixture compilation retained old planner
signatures and lacked the existing native-wrapper define; its corrected local
build passes. A CPU archive test catches the old ordinal offset before admission.
The first publication command exited2 before its script existed; this corrected
publication is CPU-only. None of those failures started a GPU command.

## Closure and decision

Plan `691f85e60d850bfc79038d15a53c3e67a57500dcb05be0f21b066220357e9f0f`; strong `d8386a4f62d81ff0cc0f07980e3586328a0db54a3e002a37a008fc4564ad8e62`; release `af711876d97e98e443716accf3b67ae83e6a90bd9de71602646bab61b6824cac` at `2026-11-01T04:03:58.314363+00:00`.

Sampled whole-fixture CPU/GPU peaks 68.375/54.000 C; CPU bound100 C. Sensors are not event-aligned.

Two external scans verify owned PID/start/groups absent, KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[]; no five-lock or port action is claimed. Scans precede saved CPU
replay; no later live scan is asserted. No job/waiter/reservation/future grant
remains from this scope. No remote build/install/tuning/model hash/conversion,
foreign termination or cleanup occurs.

Every measured pair regresses, without an arbitrary minimum-gain floor.
No unchanged model retry is justified. R366's whole-plane M16384 small positive
remains in its historical mixed-order scope; this distinct tiled-layout result
does not erase it. R702 remains the latest full original-model PP2048/chunk2048/
TG128 comparison through256K. PP2300/ordinary-AR37 remain open; MTP stays paused.
