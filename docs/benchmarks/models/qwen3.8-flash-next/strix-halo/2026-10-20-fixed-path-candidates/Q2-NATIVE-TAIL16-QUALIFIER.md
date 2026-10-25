<!-- SPDX-License-Identifier: MIT -->
# Q2 native16 qualifier prepared

R383 builds a private native48/native16 qualification executable against the
exact original routed object from the recovered provider. No numerical kernel
is rebuilt or added. Both reached functions and the entire 2,173,616-byte
module match the retained native image. These are static build bindings;
actual loaded-image and launch checks remain required on the target GPU.

The existing Q2 fixture helpers move into a shared header. Expanding that
header reconstructs the retained original client byte for byte. The independent
encoded-weight FP64 function keeps its complete original AST, with an additive
return of the already checked values. Bulk half-array bit checks use NumPy and
are tested over all 63,488 finite and 2,048 nonfinite F16 patterns.

Three focused CTests pass: normal and ASan/UBSan/LSan C17 graph contracts,
plus five independent reviewer unit tests. Each C17 mode rejects 68 malformed
graph bindings, including use of the prompt-token map in the down projection.
The reviewer rejects output mismatch, guard/nonfinite/shape/truncation errors,
wrong encoded headers or inverse scale, stale graph inputs, all 12 corrupted
argument values, map digests, aliases, false references and timing metadata.
These CPU protocol fixtures are not GPU or model qualification.

The first CTest attempt exits8 because CMake selected a Python3.11 interpreter
without NumPy. Its log and actual exit remain. The existing system interpreter
already has NumPy; CMake now requires that component explicitly and the build
pins that interpreter. No dependency is installed. Final masked build-info and
all three CTests exit0. The observed monitored final-check peak is89.75C under
the local98C guard; no earlier unrecorded peak is invented.

## Exact caller and retained workspace

The actual Q2 scaled-half down caller uses `rows_slot` for both input and output.
The gate/up projection's prompt-token gather map is different and is not reused
as the down input map. Two valid synthetic slot layouts preserve every routed
assignment: reverse expert-major slots and a declared bijection over20,480slots.
Neither layout claims to reproduce unrecorded original gather locality.

The original C17 encoder still prepares each real map. The candidate adds the
R382 stable native48/native16 partition and index rebase, retaining the same
appended IQ2 map and transfer length. Three separate host map workspaces per
bank cover the three asynchronous passes; a workspace is not rewritten while
its upload/consumer can still read it. All numerical buffers stay borrowed
through stream completion. Actual GPU lifetime remains unverified.

## Target test prepared, not executed

| Required actual GPU evidence | Planned extent |
|---|---:|
| Historical real counts/maps, per slot layout | 48 |
| Distinct encoded Q2 weight banks | 48 |
| Synthetic corner cases | 7 |
| Changed-input graph replays | 3 |
| Complete native/candidate output pairs | 106 |
| Encoded FP64 witnesses | 3,392 |
| Timed full-array references | 1,536 |
| Actual graphs / nodes / edges | 5 / 291 / 286 |
| Explicit arguments checked | 3,492 |
| Invalid device-binding refusals | 11 |
| Timing pairs, including all warm pairs | 32 |

Two timing routes are deliberately separate. `prepare_upload_eager_wall`
includes the common original map preparation and full-map upload in both arms,
the candidate's additional partition, numerical dispatches and stream completion.
`prepared_graph_wall` uses prebuilt device maps and captured graph replay; it
excludes preparation and transfer. Neither can be reported as the other. Each
layout/route has two declared warm pairs and six alternating measured pairs,
three complete48-operator passes per arm. All slow samples remain.

The original source capture is historical PP2048 metadata. Weights, activations
and both slot layouts are synthetic; this is not whole-model throughput or
task-quality evidence. The existing native48 already skips dead WMMA fragments.
No new precision reduction, weight mirror, model selector/default or PP/TG gain
is admitted. Actual arrays, graph/module/argument binding, independent frozen
review, full operator costs and external closure are next. A fresh read-only
.157 lookup finds the R380 release, empty KFD and enough RAM/storage for the
prospective scope; that lookup is not admission, a lease or a reservation.

[Source/binary hashes, failures and remaining gates](../../../../../development/validation/qwen-q2-native-tail16-qualifier-2026-10-25.json).
