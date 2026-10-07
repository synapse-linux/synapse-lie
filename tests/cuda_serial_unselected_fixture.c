/* SPDX-License-Identifier: MIT */
/* Existing collective HOST controls do not select a dedicated serial owner.
 * Refuse every serial numerical endpoint: never fabricate model arithmetic. */
#include "lie/cuda_qwen_serial_resources.h"
#include "lie/cuda_window_shift.h"
#include <stdio.h>
static lie_status unavailable(lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"Dedicated serial CUDA arithmetic is unselected in this HOST fixture");return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_qwen_serial_resources_gdn_chain(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_ticket t,
    uint32_t layer,uint32_t rows,const lie_cuda_gdn_launch *launch,lie_cuda_span guard,lie_error *e) {
    (void)p;(void)t;(void)layer;(void)rows;(void)launch;(void)guard;return unavailable(e);
}
lie_status lie_cuda_window_shift_serial_guard_enqueue(const lie_cuda_window_shift_serial_args *a,lie_cuda_span guard,lie_error *e) {
    (void)a;(void)guard;return unavailable(e);
}
