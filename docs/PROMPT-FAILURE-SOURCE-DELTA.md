<!-- SPDX-License-Identifier: MIT -->
# Selected prompt-stage failure delta

Pinned patched source: `third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/multi.py`
at source pin `17c73e18`, recipe `4c0dea8e`. This is a confirmed caller/control
difference for the selected five-stream MLX AR path, not a GPU observation.

In `MultiDecoder._pass`, `_note_passed` precedes `_read_ahead`, `stage`,
`compute` and `_absorb`. An exception in that group calls `_failed(pieces,
exc)`: **all selected prompt pieces** end with the error, are removed from
`filling`/`fills`, and the other streams remain available for later rounds.
In a converged `round`, a prompt `stage`/cut exception likewise fails only
selected pieces; the live decode window continues through `compute` without
the prompt pass. The caller subsequently retires the failed requests' slots.

The current native `src/cuda_qwen_collective.c::stage` processes each PLE
segment in order. If `lie_qwen_ple_pipeline_observe` reports a failed or
cancelled read, it returns `LIE_BACKEND_FAILED`. `lie_cuda_qwen_collective_step`
then sets `LIE_QCOL_FAILED`; `lie_qcol_owner` rejects further ordinary
progress. Thus a single selected prompt read error stops unrelated decode
and filling streams. Native sticky GPU faults and checked close are deliberate
additional safeguards, but this HOST prompt-I/O failure scope is a concrete
algorithmic control mismatch.

The source correction must preserve the original boundary:

1. Snapshot the current selected prompt slots and `_note_passed` decision
   before stage, keeping unselected filling requests and live decode intact.
2. On a selected prompt PLE/read-ahead stage failure, cancel and retire every
   owned prompt I/O loan and staged copy before pinned-buffer reuse; report the
   same failure to **all** selected prompt pieces, not merely the segment that
   read unsuccessfully.
3. Remove those prompt windows from the pending batch without committing their
   State/KV/PLE history. Keep the already selected decode windows and their
   original order; launch decode-only work when the failure arose in a mixed
   round. A prompt-only round returns the failed requests without poisoning
   the owner.
4. Let the client retire failed slots and continue admission/round selection.
   Preserve the existing terminal collective behavior for a shared GPU
   numerical fault, which is a different failure class.

No checkbox closes until the complete C17 owner/client path above is wired.
No build or test is authorized before the source-conversion gate closes.
