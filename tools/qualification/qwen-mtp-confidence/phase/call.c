/* SPDX-License-Identifier: MIT */
#include "lie/inference.h"
void g01_start(size_t);
void g01_end(int);
lie_status __real_lie_inference_run(lie_inference_batch *,lie_error *);
lie_status __wrap_lie_inference_run(lie_inference_batch *b,lie_error *e) {
    if (!b) return __real_lie_inference_run(b,e);
    g01_start(b->selected);
    lie_status status=__real_lie_inference_run(b,e);
    g01_end(status==LIE_OK);
    return status;
}
