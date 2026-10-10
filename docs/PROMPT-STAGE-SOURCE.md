<!-- SPDX-License-Identifier: MIT -->
# Selected text prompt staging: source correspondence

Scope: pinned, recipe-patched TensorFold v0.6.1 at `17c73e18`, one-GPU
affine4/group32 text path with one PLE layer, SSD PLE, and admitted immutable
prompts. This is a source-only operation ledger. No build, test, GPU run or
numerical parity is claimed while the conversion gate is open.

| Pinned Python operation | C17/CUDA operation and correspondence |
| --- | --- |
| `multi.py::_pieces` supplies ordered `(stream, start, rows)`; `forward.py::stage` appends each segment at the preceding segment's end. | `lie_cuda_qwen_collective_prompt_select` supplies ordered pieces; `begin` appends `lie_qcol_segment{slot, b->rows, rows, logits}` then increments `b->rows`. Both decode and prompt buffers have independent offsets. Mixed immutable-text prompt IDs are deferred until after decode staging and read-ahead. |
| `forward.py::stage` synchronizes the previous `Buffers.staged`, fills `ids_host[:R]`, then copies IDs to DEVICE. | `staged_copies_ready` checks the selected role's prior event before any HOST ID overwrite. `begin`/the mixed IO continuation fill `LIE_QWB_IDS_HOST` in segment order; `gather` queues one contiguous ID copy and marks `ids_staged`. The mixed path checks prompt readiness after decode staging and read-ahead. |
| For each PLE layer and segment, `ngram.ids(st.ple_history, toks)` creates `rows × heads` table IDs; patched `SSDTable.gather` sorts unique global IDs, reads adjacent runs up to 1 MiB with up to 64 native participants (caller plus at most 63 helpers) and restores original ID order. | The selected checkpoint has one PLE layer. `gather` uses the committed State history and the segment's IDs; `lie_qwen_ple_ssd_gather` maps global IDs to shards and `lie_row_read` preserves the sorted-unique, component-major bounded-read and inverse-order flow. One shared SSD pool dynamically claims the bounded runs and publishes each batch only after helper creation; `LIE_ROW_READ_MAX_BYTES` is 1 MiB. Explicit 16 selects the Python-fallback comparison profile. It publishes raw words and BF16 scale/bias bits without numerical conversion. |
| `stage_ple_rows` fills HOST words, scales, biases at `a0 × heads`, then queues DEVICE copies in that plane order; one `Buffers.staged` event follows all segments. | `stage` uses `s.at × ni.heads` for each plane, fills `LIE_QWB_PLE_HW/HS/HB` from the gather loan, queues `PLE_W/S/B` copies in that order, releases the loan, advances the segment, then records one `staged_event` after the last segment. Word/scale/bias row widths are `head_dim/2`, `head_dim/16`, `head_dim/16` bytes. The selected table is affine4; the BF16-table branch is separate. |
| `multi.py::_end_rows` records `a1 - 1` for each prompt piece ending the original prompt, in selected-piece order. `forward.py::finish` projects those rows only; zero endings still run readout on the last row. | `begin` appends `b->rows - 1` when `logits` is set; `finish_batch` selects one, several, or the last row in that order and projects only `ends_count` prompt rows. C queues the small ending-index transfer with staging so its pinned HOST lifetime is covered by the existing event; Python materializes it at `finish`. This is a scheduling/lifetime difference for identical integer indices, not a changed row-selection algorithm. |

In the selected no-draft profile, `_point` returns `None` and `_cuts` is empty;
the C path correspondingly does not run MTP absorb or kept-point snapshot work.
Those cut/snapshot operations and the numerical GDN suffix belong to the
separate MTP path, outside this source gate. The operation and precision ledger
for the rest of the model remains open.
