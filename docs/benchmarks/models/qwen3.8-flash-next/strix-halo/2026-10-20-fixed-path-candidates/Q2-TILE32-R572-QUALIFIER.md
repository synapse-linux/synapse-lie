<!-- SPDX-License-Identifier: MIT -->
# Q2 BN32 complete-operator qualifier preparation — R572

Local GPU-masked build and CPU checks only. No new GPU launch, numerical or
performance acceptance, model inference or normal default change. MTP stays paused.

The client links the exact R571 native BN48 and private BN32 objects without
recompiling their numerical code. All three embedded whole images and exact
function bodies match their pins. The additional integer GPU map borrows the
existing compact bounds and preserves expert/tile order; its compiler allocation
is25VGPR,24SGPR,zero LDS/scratch,one32-thread wave. This is static metadata,
not a speed or occupancy result.

Two normal/ASan/UBSan/LSan graph CTests pass. Five CPU reader control groups
exercise complete archives, original encoded FP64 witnesses, output corruption,
poison/guards/nonfinite/zero-input failure, every actual matrix argument,
graph dependencies, balanced timing/warmup protocol and three whole-image
substitution/truncation failures. Missing GPU evidence fails explicitly.
The new reader's event inventory and recursive protocol types were corrected
before the first run; no GPU outcome has been reinterpreted or accepted.

The prepared GPU scope requires48full output pairs,1536encoded FP64 witnesses,
three changed graph replays,11actual nodes/108arguments/four edges,104entry
refusals and three invalid-map snapshots without partial publication. It compares
prepared consumer timing separately from GPU map preparation plus consumer.
Both scopes retain two warmup and six measured balanced AB/BA pairs per pattern,
eight repetitions and equal conditioning. Transfers, full-array copying and
independent CPU review stay outside GPU timing in both arms.

The two large routing patterns are synthetic. Historical route metadata used
by R571 does not establish current model activations. Invalid map tests do not
establish consumer fault recovery; that remains an integration contract.
No model/default route follows from this build. Actual device correctness,
complete-operator benefit and later shared-core model delivery remain pending.

[Receipt](../../../../../development/validation/qwen-q2-tile32-qualifier-2026-10-29.json).
