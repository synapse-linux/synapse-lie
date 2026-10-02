/* SPDX-License-Identifier: MIT */
#include "cuda_gdn_internal.h"
lie_status lie_cuda_gdn_enqueue(const lie_cuda_gdn_args *a,lie_error *e) {
    lie_cuda_gdn_sizes sizes;lie_status s=lie_cuda_gdn_validate(a,&sizes,e);
    if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(a,e);if (s!=LIE_OK) return s;
    if (a->mode==LIE_GDN_DECODE) s=lie_cuda_gdn_decode(a,e);
    else if (a->mode==LIE_GDN_REPLAY) s=lie_cuda_gdn_replay(a,e);
    else {
        s=lie_cuda_gdn_front(a,e);if (s!=LIE_OK) return s;
        s=lie_cuda_gdn_prefill(a,e);if (s!=LIE_OK) return s;
        s=lie_cuda_gdn_back(a,e);
    }
    return s==LIE_OK?lie_cuda_gdn_tail(a,e):s;
}
