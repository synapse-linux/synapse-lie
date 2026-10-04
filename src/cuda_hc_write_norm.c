/* SPDX-License-Identifier: MIT */
#include "lie/cuda_hc_write_norm.h"
#include "cuda_hc_internal.h"
lie_status lie_cuda_hc_write_norm_released_guard_enqueue(const lie_cuda_hc_write_norm_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status r=lie_cuda_hc_write_norm_validate(a,guard,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_writeback_args w=a->writeback;if(w.mode==4)w.mode=3;
    r=lie_cuda_hc_writeback_guard_enqueue(&w,guard,e);if(r!=LIE_OK)return r;
    lie_cuda_hc_args h={.rows=w.rows,.dims=w.dims,.streams=w.streams,.epsilon=a->epsilon,.stream=w.stream};
    h.buffers[LIE_HC_H]=w.hout;h.buffers[LIE_HC_PSS]=w.pss;h.buffers[LIE_HC_SCALE]=a->scale;
    h.buffers[LIE_HC_NORMED]=a->normed;h.buffers[LIE_HC_NORM_SUMS]=a->sums;
    return lie_cuda_hc_norm_guard(&h,guard,e);
}
