<!-- SPDX-License-Identifier: MIT -->
# Selected collective staging lifetime

Pinned source: `third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/forward.py`, `stage` at source pin `17c73e18`. Before assigning new `ids_host` and PLE HOST planes, it synchronizes `Buffers.staged`. It then enqueues IDs first, each segment's PLE HOST-to-DEVICE copies in layer/segment order, and records the event. `multi.py::_read_ahead` runs before `stage`; the later read-ahead ordering is a separate open source task.

Native owner: `src/cuda_qwen_collective.c::begin` previously assigned each new cohort's IDs directly into `LIE_QWB_IDS_HOST` before checking the previous role's `staged_event`. `finish_commit` may publish idle while an accepted GDN generation still owns queued work, so idle alone is not the pinned-buffer lifetime frontier. The existing `stage` records each role event after IDs, PLE planes and ending-row copies, matching the event's lifetime scope.

`lie_cuda_qwen_collective_stage_ready` now queries both existing events without waiting for the whole forward. `begin` repeats the same check before replay preparation or any HOST staging mutation and returns a pre-mutation resource refusal while a copy is pending. The two benchmark clients keep their selected windows and poll their existing wake/collective FD with a bounded timeout before retrying. `src/cuda_qwen_warm.c` leaves its fill/decode phase intact until readiness; the original warm client polls the same way. A CUDA event-query fault remains terminal to the owner. No new queue, event, worker or buffer is introduced.

This closes only the source-level staging-reuse substep. It does not establish the complete prompt-preparation order: the native read-ahead submission still needs to be aligned before the staging wait and compared across every selected segment. No build, test or GPU run is permitted before the complete source-conversion gate closes, and none was run for this change.
