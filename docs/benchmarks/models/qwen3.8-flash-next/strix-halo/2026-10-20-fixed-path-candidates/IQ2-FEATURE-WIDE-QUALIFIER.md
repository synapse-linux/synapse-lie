<!-- SPDX-License-Identifier: MIT -->
# Mixed-route IQ2 feature-wide qualifiers prepared

R388 builds two independent qualifiers for the R387128-feature/eight-wave
gate/up candidate. One changes BN64only, the other BN128only. Each retains
the other current native width and executes the captured48wide-before-tail
maps over distinct synthetic weight/output banks. This is CPU/static
preparation; no GPU numerical result, latency gain or model promotion is
claimed. Normal model selection remains unchanged.

The numerical objects and tables are reused from R387 without recompilation.
Each linked executable binds the complete native BN64, native BN128 and its
one private candidate image, including the reached function bytes. The current
native archive and original model files are unchanged. GPU visibility is
masked during all local builds and build-info executions.

## Shared original verification

The original fixture's types, archive writer and encoded-IQ2 FP64 decoder move
to one shared header. Expanding it reconstructs the previous client exactly.
The existing complete-array reader, FP64 evaluation, timing calculation and
route/profile reader ASTs are unchanged. Only the existing metadata sequence
check is extracted into a reusable function. Rebuilding the old default client
still emits byte-identical masked build-info after the new mode is added.

The new mode records actual graph arguments, geometry and serial dependencies.
An independent reader validates each bank's encoded-weight, shared-input,
map/bounds, row-map and output spans, intentional shared reads and disjoint
output banks. It verifies all12argument values per node, including null
epilogue pointers, M640/K2560, exact tile-map offsets and the up-weight pointer.
The candidate X grid is5; native and unchanged-width grids remain10. Every
node uses256threads. Summary success flags are not substituted for these values.

Nine CTests pass, including three ASan/UBSan/LSan executions. The C17 graph
contract rejects156malformed arguments/geometries per normal/sanitized mode.
Five new reviewer unit methods check both width modes, all12argument
corruptions, symbol/grid/block/dependency/bank faults, missing records,
loaded-image mismatch and the complete926-record metadata sequence. Existing
reader fault tests continue to pass. These use visibly synthetic protocol
data, not fabricated GPU numerical outputs.

## Prepared actual GPU scope, per width

| Required evidence | Extent |
|---|---:|
| Captured count/map records, distinct synthetic weight banks | 48 |
| Base full output pairs | 48 |
| Representative changed-input full pairs | 3 |
| Exact timed full-array references | 384 |
| Logical full pairs, including references | 435 |
| Independent encoded-operand FP64 witness positions | 1632 |
| Actual captured graph nodes | 192 |
| Explicit actual graph argument values | 2304 |
| Actual graph dependencies | 191 |
| Deliberately invalid candidate ABI calls, unchanged output required | 21 |
| Complete expected/loaded numerical image roles | 3 |

The fixture compares every retained output element and inactive guard. FP64
witnesses are32positions for each of51encoded cases, not every array element.
Changed-input outputs must differ from their base references. Borrowed weights,
inputs and maps are regenerated/read back outside timing and must stay exact.
Recorded source counts/maps do not recover unrecorded original gather locality,
model activation values, allocation context or physical DRAM traffic.

Eight alternating arm pairs retain two declared warmups and six measured pairs.
Each arm conditions with two complete passes, then times three full passes of
48mixed operators/96kernels using eager stream-sync wall time. Every warm and
slow sample is retained. Numerical/image gates precede time interpretation.
Widths are decided separately; a losing width cannot withdraw a qualified
gain in the other one. No model PP/TG is inferred from component timings.

## Remaining execution and product gates

Each width still needs a fresh frozen GPU window, actual rejecting numerical
execution, full loaded-image capture, unchanged frozen CPU replay, artifact
hashes, owned strong retirement and independent external release checks.
Begin with the BN128instance because its current diagnostic cost is larger,
then test BN64independently. There is no GPU stage, job or admission in R388.
Standing waived leases must be recorded honestly as[]; no lock or future-grant
claim follows from this preparation.

Only a qualified component benefit can proceed to ordinary-prefill model/
session integration and canonical PP2048/TG128 corpus comparisons. This
finite synthetic-operand envelope does not establish original-model task
quality or resolve the existing F32-to-F16/activation precision debt. No new
weight quantization or activation narrowing is added. MTP stays paused and
the2300PP/37AR objectives remain open.

The final local build/test CPU peak is88Cunder the98C bound, nice10/j2.
Initial preparation and final protocol-extension builds are both retained;
all actual command exits remain recorded. No GPU/model execution, remote
build, installation, tuning or normal-product change occurred.

[Source, frozen binaries, image bindings and exact CPU receipts](../../../../../development/validation/qwen-iq2-feature-wide-qualifier-2026-10-25.json).
