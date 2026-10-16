/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_EXECUTION_RESOURCES_H
#define LIE_GPU_EXECUTION_RESOURCES_H
#include "lie/gpu_resources.h"
#include "lie/gpu_scratch.h"
#include "lie/matrix_runtime.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Graphs, external queues and pinned row readers retire first. Validate creator
 * ownership, freeze/drain allocations, close matrix/scratch children, then
 * allocations/events/stream in explicit release order. Failure preserves all
 * remaining roots for retry. No legacy destructor release or upstream type. */
lie_status lie_gpu_execution_resources_close(lie_gpu_resources **,
    lie_matrix_runtime **, lie_gpu_scratch **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
