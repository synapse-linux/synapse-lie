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
stopped unrelated streams. The selected no-MTP source path now routes
request-local prompt read-ahead and staging errors through `prompt_fail`,
including prompt-stage errors after decode staging. Prompt-only errors from
the native compute/absorb phases use the same path when the owner has not
already reported a structural or CUDA completion failure.
`LIE_QCOL_PROMPT_CANCEL` retires the active read loan;
`LIE_QCOL_PROMPT_DRAIN` waits on the existing CUDA queue before the pinned
prompt buffer can be reused. It marks all selected prompt slots retired,
discards their batch and either resumes the already staged decode batch or
returns idle. The clients then reset each failed State before slot reuse, so
any partial request-local publication is cleared after the drain. The additive
`lie_cuda_qwen_collective_prompt_failure_snapshot` exposes the failed mask
and captured status/error until each failed slot is reset, without changing
the existing collective status layout. Both C
benchmark clients consume that mask, mark the associated requests failed,
skip their prompt rows/sampling, and reset their slots after the surviving
decode round retires. The original-request client also marks its `Stream`
failed. A mixed-forward failure remains owner-fatal as in the source; an
undrainable CUDA completion or a structural owner failure also stays fatal
under the C17 safety boundary. No new inference queue, worker or HTTP-specific
recovery is added.

The source correction follows this boundary:

1. Snapshot the current selected prompt slots and `_note_passed` decision
   before stage, keeping unselected filling requests and live decode intact.
2. On a selected prompt read-ahead, stage, compute or absorb failure, cancel
   and retire every owned prompt I/O loan and staged copy before pinned-buffer
   reuse; report the same failure to **all** selected prompt pieces, not merely
   the segment that failed.
3. Remove those prompt windows from the pending batch and prevent sampling or
   joining them. Drain queued work, then reset each failed State before reuse.
   Keep the already selected decode windows and their original order; launch
   decode-only work when the failure arose in a mixed round. A prompt-only
   round returns the failed requests without poisoning the owner.
4. Let the client retire failed slots and continue admission/round selection.
   Shared-forward errors, structural owner failures and CUDA completions that
   cannot be drained still poison the owner.

This closes selected no-MTP prompt-stage plus prompt-only compute/absorb error
correspondence for `multi.py`. Grammar failure and shared GPU fault mapping
remain open under the broader failure-path item. No build or test is authorized
before the whole source-conversion gate closes; this change has not been
compiled or run.
