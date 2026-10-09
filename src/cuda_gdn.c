/* SPDX-License-Identifier: MIT */
#include "cuda_gdn_internal.h"
static lie_status enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_gdn_sizes sizes;lie_status s=guard.data?lie_cuda_gdn_guard_validate(a,guard,e):lie_cuda_gdn_validate(a,&sizes,e);
    if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(a,e);if (s!=LIE_OK) return s;
    if (a->mode==LIE_GDN_DECODE) s=lie_cuda_gdn_decode(a,guard,e);
    else if (a->mode==LIE_GDN_REPLAY) s=lie_cuda_gdn_replay(a,guard,e);
    else {
        s=lie_cuda_gdn_front(a,guard,e);if (s!=LIE_OK) return s;
        s=lie_cuda_gdn_prefill(a,guard,e);if (s!=LIE_OK) return s;
        s=lie_cuda_gdn_back(a,guard,e);
    }
    return s==LIE_OK?lie_cuda_gdn_tail(a,guard,e):s;
}
lie_status lie_cuda_gdn_enqueue(const lie_cuda_gdn_args *a,lie_error *e) { return enqueue(a,(lie_cuda_span){0},e); }
lie_status lie_cuda_gdn_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span g,lie_error *e) {
    lie_status s=lie_cuda_gdn_guard_validate(a,g,e);return s==LIE_OK?enqueue(a,g,e):s;
}
lie_status lie_cuda_gdn_serial_prefill_enqueue(const lie_cuda_gdn_args *a,lie_error *e) {
    lie_cuda_gdn_sizes z;
    lie_status r=lie_cuda_gdn_serial_prefill_validate(a,&z,e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_device(a,e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_front(a,(lie_cuda_span){0},e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_prefill(a,(lie_cuda_span){0},e);if(r!=LIE_OK)return r;
    return lie_cuda_gdn_back(a,(lie_cuda_span){0},e);
}
static lie_status serial_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_gdn_sizes z;lie_status r=guard.data?lie_cuda_gdn_serial_guard_validate(a,guard,e):lie_cuda_gdn_serial_validate(a,&z,e);
    if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_device(a,e);if(r!=LIE_OK)return r;
    /* Original gdn.chain and gdn.replay have no convolution-tail kernel;
     * forward.commit owns the later shift after its accepted prefix. */
    return a->mode==LIE_GDN_DECODE?lie_cuda_gdn_decode(a,guard,e):lie_cuda_gdn_replay(a,guard,e);
}
lie_status lie_cuda_gdn_serial_enqueue(const lie_cuda_gdn_args *a,lie_error *e) {return serial_enqueue(a,(lie_cuda_span){0},e);}
lie_status lie_cuda_gdn_serial_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status r=lie_cuda_gdn_serial_guard_validate(a,guard,e);return r==LIE_OK?serial_enqueue(a,guard,e):r;
}
