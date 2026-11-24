<!-- SPDX-License-Identifier: MIT -->
# Original and fresh Qwen frontier data

This is an offline data reader for the existing248320-entry F32 Qwen diagnostic
contract. It runs no model, GPU, task or original command. It is not a core,
server or bench inference path and supplies no admission or quality verdict.

`row_math.py` is the owned qualified R1110 scalar helper without changes.
`pair.py` is its owned capsule reader, with only the relative import changed.
The immutable historical helpers remain in evidence. New consumers import this
package instead of adding another active comparison implementation. A different
model/vocabulary/encoding needs a separately qualified contract.

`review_original_pair()` first checks a PRIVATE binding: original source plan
and prefix digests, exact case digest, row digest, vocabulary, prompt/output
counts, position, context/chunk and terminal. Position equals prompt plus all
committed outputs; the separate terminal is not appended or removed from them.
The original row must be a private, regular, singly linked owner file inside an
owner-only directory. Fixed geometry, finite values, digests and read-time file
stability are checked. Source hashes are integrity bindings, not authentication.

The existing reader validates the fresh LIE/reference capsule byte inventories
and fresh-repeat metadata. The wrapper then compares original/fresh/reference
rows using unchanged scalar functions. It retains F32 bit differences, max/RMS,
mean offset and centered RMS. No tolerance hides a difference or turns a changed
row into equivalence. A fresh-repeat mismatch remains visible. A second LIE
metadata/row read must still match the metadata digest already reviewed.

The original/fresh wrapper output ALWAYS says `OFFLINE-DATA-REVIEW-NOT-INFERENCE`. It does not verify
the original final inventory, source producer/final I/O, actual GPU execution,
model/runtime identity, original state restoration or task quality. The frozen
outer reviewer must separately reconcile the actual original prefix/witnesses
and final strong inventory; bind the fresh GPU plan, executables, same-case argv,
actual exits and runtime; and establish fresh-repeat stability. No binding flag
can bypass these external gates or make this helper assert them. Never log the
private terminal ID, raw binding, rows, history or RNG words.

The standalone CTest in `tests/original_frontier_review` uses synthetic HOST
capsules only. It checks row roles/direction, offsets and signed-zero bits,
source/case/frontier mismatches, nonfinite/short/corrupt rows, privacy/links,
mid-review changes and visible fresh-repeat failure. Synthetic schema fields
are not process receipts or GPU/source proof. No native code is changed or
sanitizer result implied by these Python tests.

## Bounded first-target full traces

`initial.py` reuses the existing full-wire and physical-witness readers for
one-token, seed42 captures. `read_initial_rows()` requires caller-bound exact
physical prompts, request hashes, labels and expected RAM-cache counts. It
checks one initial TARGET decision per retired request, original sampler/DRY
controls, the caller-bound compiled DRY records, prompt-history tails, full finite F32 rows, actual output/terminal
binding, successful recorded server exit and final writer I/O. Selected,
deferred, forced, incomplete, changed or mismatched data are refused. No model,
tokenizer, HTTP call or GPU executes in this reader.

The required `compiled_breakers` argument binds the exact ordered token records,
including tails, compiled independently from the original tokenizer metadata
and configured strings. Three strings can expand to thousands of records.
The reader does not infer this count from the number of CLI strings, accept
an arbitrary recorded list, or weaken other sampler checks. Frozen historical
readers and failed reviews remain unchanged; corrected replay uses separate
outputs and preserves the original exit status.

The bound `min_keep` is the actually recorded scope value0, matching retained
original decisions and the server's default. Sampling later enforces an
effective minimum of1. The reader must not replace recorded0with normalized1:
that would reject the intended unmodified server before comparing any rows.

The returned owner holds private token/RNG/row data. Never print or serialize
its private entries. `public_summary()` and `compare_initial()` expose only
counts, digests, equality observations and the existing unchanged row math.
Comparisons require identical physical case and sampling inputs; changed rows,
selected tokens or RNG-after states remain observations. They are not hidden
by a tolerance or made into task-quality vetoes. Source/GPU/final-inventory
authentication always remains false; synthetic authority fields cannot change
that contract. First-target equality does not prove a later generated-prefix
or terminal state correct.

The standalone `tests/initial_target_review` uses the unchanged C17 trace
writer with synthetic data. Seventeen Python cases run normally and under
ASan/UBSan/default LeakSanitizer, in one CTest per mode. These qualify HOST data
handling only. The separately prepared two-server/four-call HTTP diagnostic
must acquire fresh runtime admission after the original suite releases; passing
these tests grants no GPU window or inference/quality claim.
