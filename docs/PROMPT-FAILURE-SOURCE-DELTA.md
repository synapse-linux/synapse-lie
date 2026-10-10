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

Before this correction, `src/cuda_qwen_collective.c::stage` returned a failed
PLE read to `lie_cuda_qwen_collective_step`, which set `LIE_QCOL_FAILED` and
stopped unrelated streams. The selected no-MTP source path now routes HOST
PLE gather, forecast and completed-read failures through `prompt_fail`.
`LIE_QCOL_PROMPT_CANCEL` retires the active read loan;
`LIE_QCOL_PROMPT_DRAIN` waits on the existing CUDA queue before the pinned
prompt buffer can be reused. It marks all selected prompt slots retired,
discards their batch without State/KV/PLE publication and either resumes the
already staged decode batch or returns idle. The additive
`lie_cuda_qwen_collective_prompt_failure_snapshot` exposes the failed mask
and captured status/error until each failed slot is reset, without changing
the existing collective status layout. Both C
benchmark clients consume that mask, mark the associated requests failed,
skip their prompt rows/sampling, and reset their slots after the surviving
decode round retires. The original-request client also marks its `Stream`
failed. No new inference queue, worker or HTTP-specific recovery is added.

The source correction follows this boundary:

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
   A CUDA submission, numerical, or completion error still poisons the owner:
   its completion is uncertain and cannot be treated as a HOST read error.

This checks only the named HOST PLE source substep in
`SOURCE-CONVERSION-GATE.md`. Prompt compute/absorb, grammar and shared GPU
fault correspondence remain open. No build or test is authorized before the
whole source-conversion gate closes; this new code has not been compiled or
run.
