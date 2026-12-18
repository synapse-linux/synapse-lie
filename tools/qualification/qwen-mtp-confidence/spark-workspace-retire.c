/* SPDX-License-Identifier: MIT */
/* Private peer of spark-workspace-cap.c. Count only completed retirements,
 * never a busy return or an already closed handle. */
#include "lie/cuda_qwen4exp_runtime.h"
#include <stdio.h>

lie_status __real_lie_cuda_qwen4exp_runtime_close(lie_cuda_qwen4exp_runtime **, lie_error *);
lie_status __wrap_lie_cuda_qwen4exp_runtime_close(lie_cuda_qwen4exp_runtime **runtime,
                                                 lie_error *error) {
    const int live = runtime && *runtime;
    lie_status status = __real_lie_cuda_qwen4exp_runtime_close(runtime, error);
    if (live && status == LIE_OK && !*runtime) fputs("G01_RUNTIME retired\n", stderr);
    return status;
}
