/* SPDX-License-Identifier: MIT */
#include "cuda_gdn_internal.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status backend(lie_error *e,cudaError_t code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s: %s",message,cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static lie_cuda_span rows(lie_cuda_span span,uint64_t pitch,uint32_t at,uint32_t count) {
    uint64_t begin=(uint64_t)at*pitch,bytes=(uint64_t)count*pitch;
    if(!span.data || begin>span.bytes || bytes>span.bytes-begin ||
       begin>UINTPTR_MAX-(uintptr_t)span.data)return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)span.data+begin,bytes};
}
static int overlaps(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    if(!x || !y || !a.bytes || !b.bytes)return 0;
    return x<=y?y-x<a.bytes:x-y<b.bytes;
}
static lie_cuda_gdn_args cut_part(const lie_cuda_gdn_args *a,
    const lie_cuda_gdn_sizes *sizes,uint32_t at,uint32_t count,
    lie_cuda_span in,lie_cuda_span out) {
    lie_cuda_gdn_args part=*a;part.rows=count;
    const unsigned fields[]={LIE_GDN_Q,LIE_GDN_K,LIE_GDN_V,
        LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_Y,LIE_GDN_PROJECTION,
        LIE_GDN_OUTPUT,LIE_GDN_SUMS};
    for(unsigned i=0;i<sizeof(fields)/sizeof(*fields);++i) {
        unsigned f=fields[i];
        part.buffers[f]=rows(a->buffers[f],sizes->bytes[f]/a->rows,at,count);
    }
    part.buffers[LIE_GDN_STATE_IN]=in;
    part.buffers[LIE_GDN_STATE_OUT]=out;
    return part;
}
lie_status lie_cuda_gdn_serial_prefill_cut_validate(const lie_cuda_gdn_args *a,
    const lie_cuda_gdn_serial_cut *cut,lie_error *e) {
    lie_cuda_gdn_sizes sizes;
    lie_status s=lie_cuda_gdn_serial_prefill_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    if(!cut || cut->abi_version!=LIE_CUDA_GDN_ABI ||
       cut->struct_bytes!=sizeof(*cut) || !cut->row || cut->row>=a->rows ||
       !cut->recurrent.data || !cut->convolution.data ||
       (uintptr_t)cut->recurrent.data%16 ||
       (uintptr_t)cut->convolution.data%16 ||
       cut->recurrent.bytes<sizes.bytes[LIE_GDN_STATE_IN] ||
       cut->convolution.bytes<sizes.bytes[LIE_GDN_CONV_IN])
        return invalid(e,"Invalid original serial GDN interior cut storage");
    lie_cuda_span rec={cut->recurrent.data,sizes.bytes[LIE_GDN_STATE_IN]};
    lie_cuda_span conv={cut->convolution.data,sizes.bytes[LIE_GDN_CONV_IN]};
    if(overlaps(rec,conv))
        return invalid(e,"Original serial GDN cut snapshots overlap");
    for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
        if(sizes.bytes[i] && (overlaps(rec,(lie_cuda_span){a->buffers[i].data,sizes.bytes[i]}) ||
                              overlaps(conv,(lie_cuda_span){a->buffers[i].data,sizes.bytes[i]})))
            return invalid(e,"Original serial GDN cut aliases a numerical operand");
    }
    lie_cuda_window_shift_serial_args shift={
        .abi_version=LIE_CUDA_WINDOW_SHIFT_ABI,.struct_bytes=sizeof(shift),
        .layers=1,.rows=cut->row,.max_rows=cut->row,.keep=cut->row,
        .channels=sizes.channels,.taps=3,
        .row_stride=sizes.projection_width,
        .layer_stride=(uint64_t)cut->row*sizes.projection_width,
        .launch=cut->shift,.stream=a->stream,
        .old=conv,.new_rows=rows(a->buffers[LIE_GDN_PROJECTION],
            (uint64_t)sizes.projection_width*2,0,cut->row)};
    lie_cuda_window_shift_sizes shift_sizes;
    return lie_cuda_window_shift_serial_validate(&shift,&shift_sizes,e);
}
lie_status lie_cuda_gdn_serial_prefill_cut_enqueue(const lie_cuda_gdn_args *a,
    const lie_cuda_gdn_serial_cut *cut,lie_error *e) {
    lie_status s=lie_cuda_gdn_serial_prefill_cut_validate(a,cut,e);
    if(s!=LIE_OK)return s;
    lie_cuda_gdn_sizes sizes;
    s=lie_cuda_gdn_serial_prefill_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_device(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_front(a,(lie_cuda_span){0},e);if(s!=LIE_OK)return s;
    lie_cuda_gdn_args prefix=cut_part(a,&sizes,0,cut->row,
        a->buffers[LIE_GDN_STATE_IN],a->buffers[LIE_GDN_STATE_OUT]);
    s=lie_cuda_gdn_prefill(&prefix,(lie_cuda_span){0},e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_back(&prefix,(lie_cuda_span){0},e);if(s!=LIE_OK)return s;
    cudaError_t code=cudaMemcpyAsync(cut->recurrent.data,
        a->buffers[LIE_GDN_STATE_OUT].data,
        (size_t)sizes.bytes[LIE_GDN_STATE_IN],cudaMemcpyDeviceToDevice,
        (cudaStream_t)a->stream);
    if(code!=cudaSuccess)return backend(e,code,"Original serial GDN recurrent cut copy failed");
    code=cudaMemcpyAsync(cut->convolution.data,
        a->buffers[LIE_GDN_CONV_IN].data,
        (size_t)sizes.bytes[LIE_GDN_CONV_IN],cudaMemcpyDeviceToDevice,
        (cudaStream_t)a->stream);
    if(code!=cudaSuccess)return backend(e,code,"Original serial GDN convolution cut copy failed");
    lie_cuda_window_shift_serial_args shift={
        .abi_version=LIE_CUDA_WINDOW_SHIFT_ABI,.struct_bytes=sizeof(shift),
        .layers=1,.rows=cut->row,.max_rows=cut->row,.keep=cut->row,
        .channels=sizes.channels,.taps=3,
        .row_stride=sizes.projection_width,
        .layer_stride=(uint64_t)cut->row*sizes.projection_width,
        .launch=cut->shift,.stream=a->stream,
        .old={cut->convolution.data,sizes.bytes[LIE_GDN_CONV_IN]},
        .new_rows=rows(a->buffers[LIE_GDN_PROJECTION],
            (uint64_t)sizes.projection_width*2,0,cut->row)};
    s=lie_cuda_window_shift_serial_enqueue(&shift,e);if(s!=LIE_OK)return s;
    lie_cuda_gdn_args suffix=cut_part(a,&sizes,cut->row,a->rows-cut->row,
        a->buffers[LIE_GDN_STATE_OUT],a->buffers[LIE_GDN_STATE_IN]);
    s=lie_cuda_gdn_prefill(&suffix,(lie_cuda_span){0},e);if(s!=LIE_OK)return s;
    return lie_cuda_gdn_back(&suffix,(lie_cuda_span){0},e);
}
static lie_status enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_gdn_sizes sizes;lie_status s=guard.data?lie_cuda_gdn_guard_validate(a,guard,e):lie_cuda_gdn_validate(a,&sizes,e);
    if (s!=LIE_OK) return s;
    s=lie_cuda_gdn_device(a,e);if (s!=LIE_OK) return s;
    if (a->mode==LIE_GDN_DECODE) s=lie_cuda_gdn_decode(a,guard,0,e);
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
#ifdef LIE_SPARK_GDN_TYPED_PREFILL
lie_status lie_cuda_gdn_typed_prefill_enqueue(const lie_cuda_gdn_args *a,
    lie_cuda_span guard,lie_error *e) {
    if(!a || a->mode!=LIE_GDN_PREFILL || a->convention!=LIE_GDN_GGUF_TILED ||
       a->rows!=LIE_GDN_TYPED_PREFILL_ROWS || a->nk!=16u || a->nv!=48u ||
       ((guard.data==NULL)!=(guard.bytes==0u)))
        return invalid(e,"Invalid typed GDN prefill geometry or guard");
    lie_cuda_gdn_sizes sizes;
    lie_status s=guard.data?lie_cuda_gdn_guard_validate(a,guard,e):lie_cuda_gdn_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_device(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_front_typed_prefill(a,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_prefill(a,guard,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_back_typed_prefill(a,guard,e);if(s!=LIE_OK)return s;
    return lie_cuda_gdn_tail_typed_prefill(a,guard,e);
}
#endif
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
    return a->mode==LIE_GDN_DECODE?lie_cuda_gdn_decode(a,guard,guard.data!=NULL,e):lie_cuda_gdn_replay(a,guard,e);
}
lie_status lie_cuda_gdn_serial_enqueue(const lie_cuda_gdn_args *a,lie_error *e) {return serial_enqueue(a,(lie_cuda_span){0},e);}
lie_status lie_cuda_gdn_serial_guard_enqueue(const lie_cuda_gdn_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status r=lie_cuda_gdn_serial_guard_validate(a,guard,e);return r==LIE_OK?serial_enqueue(a,guard,e):r;
}
