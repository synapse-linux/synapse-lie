// SPDX-License-Identifier: MIT
// Host-only HIP adapter. The original numerical call and launch are forwarded
// exactly once; observation failure never becomes numerical refusal/fallback.
#include "attention-mask-observer.h"
#include "lie/hip_qwen_attention.h"
#include <hip/hip_runtime_api.h>
#include <cstring>

extern "C" bool __real_lie_hip_qwen_attention_wmma(const float*,const float*,
    const void*,const void*,const uint32_t*,uint32_t,float*,uint32_t,uint32_t,
    uint32_t,uint32_t,uint32_t,uint32_t,void*,bool,lie_attention_refusal*);
extern "C" hipError_t __real_hipLaunchKernel(const void*,dim3,dim3,void**,size_t,hipStream_t);

namespace {
constexpr const char *Early=
    "_ZN3lie8qwen_hip9attention25WmmaCausalAttentionKernelILj4ELj16ELb1ELb0ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj";
constexpr const char *Late=
    "_ZN3lie8qwen_hip9attention25WmmaCausalAttentionKernelILj4ELj16ELb1ELb1ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj";
constexpr const char *Counter=
    "_Z31LieAttentionMaskUnionDiagnosticPKjP31lie_diag_attention_union_counts29lie_diag_attention_union_plan";
template<class T> T argument(void **args,unsigned index) {
    T value{};std::memcpy(&value,args[index],sizeof(value));return value;
}
bool arguments(void **args,unsigned count) {
    if(!args)return false;
    for(unsigned i=0;i<count;++i)if(!args[i])return false;
    return true;
}
void observe(lie_attn_mask_ticket t,hipStream_t stream) {
    uint32_t *device=nullptr;
    hipError_t status=hipMalloc(reinterpret_cast<void**>(&device),t.count_entries*4);
    if(status!=hipSuccess||!device) {
        (void)lie_attn_mask_complete(t.sequence,1);
        return;
    }
    const auto keep=[&](hipError_t next) {if(status==hipSuccess)status=next;};
    keep(hipMemcpyAsync(device,t.counts,t.count_entries*4,hipMemcpyHostToDevice,stream));
    if(status==hipSuccess)
        keep(hipMemcpyAsync(t.before,reinterpret_cast<const void*>(t.view.mask),
                            t.mask_bytes,hipMemcpyDeviceToHost,stream));
    if(status==hipSuccess&&lie_attn_mask_expect_counter(t.sequence,
                                                       reinterpret_cast<uintptr_t>(device+1))) {
        const lie_diag_attention_union_view view={reinterpret_cast<const uint32_t*>(t.view.mask),
            t.mask_bytes,t.view.rows,t.view.start,t.view.mask_words};
        const int submitted=lie_diag_attention_union_submit(&view,
            reinterpret_cast<lie_diag_attention_union_counts*>(device+1),
            (t.count_entries-2)*4,stream);
        if(submitted)status=hipErrorInvalidValue;
    }
    if(status==hipSuccess)
        keep(hipMemcpyAsync(t.after,reinterpret_cast<const void*>(t.view.mask),
                            t.mask_bytes,hipMemcpyDeviceToHost,stream));
    if(status==hipSuccess)
        keep(hipMemcpyAsync(t.counts,device,t.count_entries*4,hipMemcpyDeviceToHost,stream));
    const hipError_t retired=hipStreamSynchronize(stream);
    if(retired!=hipSuccess) {
        // Retirement is unproven: retain all borrowed host/device storage until
        // process exit. finish refuses the outstanding ticket and cannot free it.
        lie_attn_mask_fail(LIE_ATTN_MASK_TRANSPORT);
        return;
    }
    keep(hipFree(device));
    (void)lie_attn_mask_complete(t.sequence,static_cast<int>(status));
}
}

extern "C" bool __wrap_lie_hip_qwen_attention_wmma(const float *q,const float *gate,
    const void *k,const void *v,const uint32_t *mask,uint32_t words,float *out,
    uint32_t rows,uint32_t start,uint32_t heads,uint32_t kv_heads,uint32_t dim,
    uint32_t ratio,void *stream,bool last_only,lie_attention_refusal *refusal) {
    const lie_attn_mask_view view={reinterpret_cast<uintptr_t>(q),reinterpret_cast<uintptr_t>(gate),
        reinterpret_cast<uintptr_t>(k),reinterpret_cast<uintptr_t>(v),reinterpret_cast<uintptr_t>(mask),
        reinterpret_cast<uintptr_t>(out),reinterpret_cast<uintptr_t>(stream),
        rows,start,words,heads,kv_heads,dim,ratio,last_only};
    lie_attn_mask_ticket ticket{};
    const bool selected=lie_attn_mask_begin(view,&ticket);
    hipStreamCaptureStatus capture=hipStreamCaptureStatusNone;
    const hipError_t capture_status=selected?hipStreamIsCapturing(static_cast<hipStream_t>(stream),&capture):hipSuccess;
    const bool actual=__real_lie_hip_qwen_attention_wmma(q,gate,k,v,mask,words,out,
        rows,start,heads,kv_heads,dim,ratio,stream,last_only,refusal);
    if(!selected)return actual;
    if(!actual||capture_status!=hipSuccess||capture!=hipStreamCaptureStatusNone||lie_attn_mask_error()) {
        lie_attn_mask_fail(LIE_ATTN_MASK_LAUNCH);
        (void)lie_attn_mask_complete(ticket.sequence,1);
        return actual;
    }
    observe(ticket,static_cast<hipStream_t>(stream));
    return actual;
}

extern "C" hipError_t __wrap_hipLaunchKernel(const void *function,dim3 grid,dim3 block,
    void **args,size_t lds,hipStream_t stream) {
    // Always return the actual launch status. No last-error clearing, retry,
    // changed argument, injected numerical fallback or suppressed launch.
    const hipError_t status=__real_hipLaunchKernel(function,grid,block,args,lds,stream);
    lie_attn_mask_ticket ticket{};unsigned phase=0;
    if(!lie_attn_mask_current(&ticket,&phase))return status;
    const unsigned g[]={grid.x,grid.y,grid.z},b[]={block.x,block.y,block.z};
    const char *symbol=hipKernelNameRefByPtr(function,stream);
    if(phase==LIE_ATTN_MASK_WAIT_ORIGINAL&&arguments(args,10)) {
        auto actual=ticket.view;
        actual.q=argument<uintptr_t>(args,0);actual.gate=argument<uintptr_t>(args,1);
        actual.k=argument<uintptr_t>(args,2);actual.v=argument<uintptr_t>(args,3);
        actual.mask=argument<uintptr_t>(args,4);actual.mask_words=argument<uint32_t>(args,5);
        actual.out=argument<uintptr_t>(args,6);actual.start=argument<uint32_t>(args,7);
        actual.rows=argument<uint32_t>(args,8);actual.stream=reinterpret_cast<uintptr_t>(stream);
        const char *expected=ticket.view.start>=65536?Late:Early;
        (void)lie_attn_mask_original(ticket.sequence,reinterpret_cast<uintptr_t>(function),actual,
            argument<uint32_t>(args,9),g,b,lds,symbol&&!std::strcmp(symbol,expected),static_cast<int>(status));
    } else if(phase==LIE_ATTN_MASK_WAIT_COUNTER&&arguments(args,3)&&
              reinterpret_cast<uintptr_t>(stream)==ticket.view.stream) {
        (void)lie_attn_mask_counter(ticket.sequence,reinterpret_cast<uintptr_t>(function),
            argument<uintptr_t>(args,0),argument<uintptr_t>(args,1),
            argument<lie_diag_attention_union_plan>(args,2),g,b,lds,
            symbol&&!std::strcmp(symbol,Counter),static_cast<int>(status));
    } else lie_attn_mask_fail(LIE_ATTN_MASK_LAUNCH);
    return status;
}
