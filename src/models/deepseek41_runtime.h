/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_RUNTIME_INTERNAL_H
#define LIE_DEEPSEEK41_RUNTIME_INTERNAL_H
#include "lie/deepseek41_forward.h"

typedef struct {
    lie_deepseek41_session_layout session;
    lie_row_reader_options engram;
    size_t fixed_bytes, transfer_bytes, blas_workspace_bytes;
    uint64_t reserved_bytes;
} lie_deepseek41_runtime_plan;

/* Prices one sequence and one in-flight text operation before device access. */
lie_status lie_deepseek41_runtime_plan_make(const lie_deepseek41_config *,
    const lie_deepseek41_resident_plan *, uint32_t context, uint32_t chunk,
    lie_deepseek41_runtime_plan *, lie_error *);

typedef struct lie_deepseek41_gpu lie_deepseek41_gpu;
/* These operations are confined to one owner thread. The metadata/source
 * owner and fixed plan outlive the device and the common core's weight cache. */
lie_status lie_deepseek41_gpu_open(const lie_deepseek41_model_metadata *,
    const lie_deepseek41_model_metadata_info *, const lie_deepseek41_resident_plan *,
    const lie_deepseek41_runtime_plan *, lie_deepseek41_gpu **, lie_error *);
int lie_deepseek41_gpu_fd(const lie_deepseek41_gpu *);
lie_status lie_deepseek41_gpu_regions(lie_deepseek41_gpu *, lie_region_resources *, lie_error *);
/* Only after the core has allocated the streamed cache using resources.memory. */
lie_status lie_deepseek41_gpu_admit(lie_deepseek41_gpu *, lie_error *);
lie_status lie_deepseek41_gpu_progress(lie_deepseek41_gpu *, lie_error *);
lie_status lie_deepseek41_gpu_forward_begin(lie_deepseek41_gpu *, lie_deepseek41_frontier *,
    const int32_t *, uint32_t rows, bool prefill, lie_deepseek41_forward **, lie_error *);
/* Drain a live numerical call before closing it. Close the core cache before
 * device close. Successful device close retires every callback and buffer. */
lie_status lie_deepseek41_gpu_drain(lie_deepseek41_gpu *, lie_error *);
lie_status lie_deepseek41_gpu_close(lie_deepseek41_gpu **, lie_error *);
#endif
