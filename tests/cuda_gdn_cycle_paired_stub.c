/* SPDX-License-Identifier: MIT */
#include "lie/cuda_window_shift.h"

/* These host fixtures exercise metadata and events without model arithmetic. */
lie_status lie_cuda_window_shift_paired_enqueue(const lie_cuda_window_shift_args *args,
    lie_cuda_span table,lie_cuda_span loans,lie_error *error) {
    lie_cuda_window_shift_sizes sizes;
    return lie_cuda_window_shift_paired_validate(args,table,loans,&sizes,error);
}
