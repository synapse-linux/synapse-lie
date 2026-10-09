/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_COMMIT_H
#define LIE_CUDA_MODELOPT_COMMIT_H
#include "lie/cuda_modelopt_compute.h"
#include "lie/cuda_qwen_slots.h"
#include "lie/cuda_scalar.h"
#include "lie/cuda_window_shift.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MODELOPT_COMMIT_ABI 1u
/* Pinned forward.py::commit for one already-enqueued TP1 text segment.
 * Decode replays a short accepted GDN prefix, flips its State banks, shifts
 * all convolution windows, then shifts PLE history/tail. Prompt GDN has
 * already shifted/flipped each layer during compute, so commit only handles
 * PLE history/tail and position. State/cache/fault retirement and owner
 * poisoning on partial enqueue failure belong to the caller. No HOST wait. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_cuda_modelopt_compute_args *compute;
    const lie_cuda_qwen_slot_layout *layout;
    const lie_cuda_qwen_slot_view *state;
    const lie_cuda_qwen_buffers_view *buffers;
    lie_cuda_window_shift_launch shift_launch;
    uint32_t *cur,*position;
    int64_t *history;
    const int32_t *tokens;
    uint32_t keep;
} lie_cuda_modelopt_commit_args;
lie_status lie_cuda_modelopt_serial_commit_validate(const lie_cuda_modelopt_commit_args *,lie_error *);
lie_status lie_cuda_modelopt_serial_commit_enqueue(const lie_cuda_modelopt_commit_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
