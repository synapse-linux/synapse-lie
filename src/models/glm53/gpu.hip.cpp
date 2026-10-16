/* SPDX-License-Identifier: MIT */
#include "gpu_internal.h"
#include "lie/release_plan.h"
#include "qwen_quant_internal.h"
#include "index_plan.h"
#include <hipcub/hipcub.hpp>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#if LIE_GLM53_Q8_RECON_HGEMM
#include <hipblas/hipblas.h>
#endif

struct lie_glm53_gpu_buffer {
    lie_glm53_gpu *owner;
    lie_glm53_gpu_buffer *next;
    float *data;
    size_t bytes;
    unsigned kind; /* 0=allocation, 1=registered host, 2=view */
    const void *host;
    bool readonly;
};
struct lie_glm53_gpu {
    lie_release_plan retirement;
    hipStream_t stream;
#if LIE_GLM53_Q8_RECON_HGEMM
    hipblasHandle_t q8_hgemm;
#endif
    pthread_t owner;
    lie_glm53_gpu_buffer *buffers;
    bool failed;
    bool submission_scope;
    uint64_t routes_epoch;
    lie_glm53_mmq_routes routes_plan;
    lie_glm53_gpu_buffer *routes_buffer;
};
static lie_status fail(lie_error *e, lie_status status, const char *message) {
    if (e) std::snprintf(e->message,sizeof(e->message),"%s",message);
    return status;
}
static lie_status owned(lie_glm53_gpu *g, lie_error *e) {
    if (!g) return fail(e,LIE_INVALID,"Missing GLM GPU context");
    if (!pthread_equal(g->owner,pthread_self())) return fail(e,LIE_WRONG_OWNER,"Wrong GLM GPU calling thread");
    return g->failed ? fail(e,LIE_BACKEND_FAILED,"GLM GPU context is poisoned") : LIE_OK;
}
static lie_status checked(lie_glm53_gpu *g, hipError_t rc, lie_error *e) {
    if (rc==hipSuccess) return LIE_OK;
    if (g) g->failed=true;
    return fail(e,LIE_BACKEND_FAILED,hipGetErrorString(rc));
}
static lie_status complete(lie_glm53_gpu *,lie_error *);
static bool gpu_buffer_has(lie_glm53_gpu *g,const lie_glm53_gpu_buffer *b,
    size_t bytes,bool writable=false) {
    return b && b->owner==g && bytes && b->bytes>=bytes &&
        (!writable || (!b->readonly && !(reinterpret_cast<uintptr_t>(b->data)&3)));
}
static bool gpu_buffer_overlaps(const lie_glm53_gpu_buffer *a,
    const lie_glm53_gpu_buffer *b) {
    return a && b && reinterpret_cast<uintptr_t>(a->data)<
        reinterpret_cast<uintptr_t>(b->data)+b->bytes &&
        reinterpret_cast<uintptr_t>(b->data)<
        reinterpret_cast<uintptr_t>(a->data)+a->bytes;
}
extern "C" lie_status lie_glm53_gpu_scope_begin(lie_glm53_gpu *g,lie_error *e) {
    lie_status status=owned(g,e);if(status!=LIE_OK)return status;
    if(g->submission_scope)return fail(e,LIE_INVALID,"GLM GPU submission scope already active");
    g->submission_scope=true;return LIE_OK;
}
extern "C" lie_status lie_glm53_gpu_scope_end(lie_glm53_gpu *g,lie_error *e) {
    if(!g)return fail(e,LIE_INVALID,"Missing GLM GPU context");
    if(!pthread_equal(g->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Wrong GLM GPU calling thread");
    if(!g->submission_scope)return fail(e,LIE_INVALID,"No active GLM GPU submission scope");
    /* Drain even when an earlier launch poisoned the context. All buffers and
     * the original mapped weights remain owned until this wait or close. */
    hipError_t rc=hipStreamSynchronize(g->stream);g->submission_scope=false;
    g->routes_buffer=nullptr;
    lie_status status=checked(g,rc,e);if(status!=LIE_OK)return status;
    return g->failed?fail(e,LIE_BACKEND_FAILED,"GLM GPU context is poisoned"):LIE_OK;
}
/* C17 owns close progress. Each leaf keeps a failed handle/node linked;
 * no later stage can destroy the queue or registered mapping on failure. */
static lie_status release_drain(void *object,lie_error *e) {
    auto *g=static_cast<lie_glm53_gpu*>(object);
    auto status=g->stream?checked(g,hipStreamSynchronize(g->stream),e):LIE_OK;
    if(status==LIE_OK){g->submission_scope=false;g->routes_buffer=nullptr;}
    return status;
}
static lie_status release_buffers(void *object,lie_error *e) {
    auto *g=static_cast<lie_glm53_gpu*>(object);
    while(g->buffers) {
        auto *b=g->buffers;
        auto rc=b->kind==1?hipHostUnregister(const_cast<void*>(b->host)):
            b->kind==2?hipSuccess:hipFree(b->data);
        auto status=checked(g,rc,e);if(status!=LIE_OK)return status;
        g->buffers=b->next;std::free(b);
    }
    return LIE_OK;
}
static lie_status release_blas(void *object,lie_error *e) {
#if LIE_GLM53_Q8_RECON_HGEMM
    auto *g=static_cast<lie_glm53_gpu*>(object);
    if(g->q8_hgemm) {
        if(hipblasDestroy(g->q8_hgemm)!=HIPBLAS_STATUS_SUCCESS) {
            g->failed=true;return fail(e,LIE_BACKEND_FAILED,"Cannot close original-Q8 GEMM handle");
        }
        g->q8_hgemm=nullptr;
    }
#else
    (void)object;(void)e;
#endif
    return LIE_OK;
}
static lie_status release_stream(void *object,lie_error *e) {
    auto *g=static_cast<lie_glm53_gpu*>(object);
    if(!g->stream)return LIE_OK;
    auto status=checked(g,hipStreamDestroy(g->stream),e);
    if(status==LIE_OK)g->stream=nullptr;
    return status;
}
extern "C" lie_status lie_glm53_gpu_open(lie_glm53_gpu **out, lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing GLM GPU output");
    *out=nullptr;
    hipDeviceProp_t prop{};
    hipError_t rc=hipGetDeviceProperties(&prop,0);
    if (rc!=hipSuccess) return checked(nullptr,rc,e);
    if (prop.warpSize!=32) return fail(e,LIE_UNSUPPORTED,"GLM KDA port requires a 32-lane GPU");
    auto *g=static_cast<lie_glm53_gpu *>(std::calloc(1,sizeof(lie_glm53_gpu)));
    if (!g) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GPU context");
    g->owner=pthread_self();
    static const lie_release_step steps[]={release_drain,release_buffers,release_blas,release_stream};
    lie_status bound=lie_release_plan_init(&g->retirement,steps,4,g,e);
    if(bound!=LIE_OK){std::free(g);return bound;}
    rc=hipSetDevice(0);
    if (rc==hipSuccess) rc=hipStreamCreateWithFlags(&g->stream,hipStreamNonBlocking);
    if(rc!=hipSuccess){*out=g;return checked(g,rc,e);}
#if LIE_GLM53_Q8_RECON_HGEMM
    hipblasStatus_t blas=hipblasCreate(&g->q8_hgemm);
    if(blas==HIPBLAS_STATUS_SUCCESS)blas=hipblasSetStream(g->q8_hgemm,g->stream);
    if(blas!=HIPBLAS_STATUS_SUCCESS) {
        g->failed=true;*out=g;
        return fail(e,LIE_BACKEND_FAILED,"Cannot initialize original-Q8 GEMM handle");
    }
#endif
    *out=g; return LIE_OK;
}
extern "C" lie_status lie_glm53_gpu_close(lie_glm53_gpu **ptr, lie_error *e) {
    if(!ptr||!*ptr)return LIE_OK;
    auto *g=*ptr;
    if(!pthread_equal(g->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Wrong GLM GPU calling thread");
    g->failed=true; /* Freeze new work through the existing hot-path latch. */
    auto status=lie_release_plan_run(&g->retirement,e);
    if(status!=LIE_OK)return status;
    std::free(g);*ptr=nullptr;return LIE_OK;
}
extern "C" lie_status lie_glm53_gpu_alloc(lie_glm53_gpu *g, size_t bytes, lie_glm53_gpu_buffer **out, lie_error *e) {
    if (!out) return fail(e,LIE_INVALID,"Missing GPU buffer output");
    *out=nullptr; lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!bytes || bytes>UINT64_C(2147483648)) return fail(e,LIE_RESOURCE_LIMIT,"GPU operator buffer size exceeds limit");
    auto *b=static_cast<lie_glm53_gpu_buffer *>(std::calloc(1,sizeof(lie_glm53_gpu_buffer)));
    if (!b) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GPU buffer handle");
    hipError_t rc=hipMalloc(reinterpret_cast<void **>(&b->data),bytes);
    if (rc!=hipSuccess) { std::free(b); return checked(g,rc,e); }
    b->owner=g; b->bytes=bytes; b->next=g->buffers; g->buffers=b;
    rc=hipMemsetAsync(b->data,0,bytes,g->stream);
    if (rc==hipSuccess) rc=hipStreamSynchronize(g->stream);
    s=checked(g,rc,e); if (s==LIE_OK) *out=b; return s;
}
static lie_status transfer(lie_glm53_gpu *g, const lie_glm53_gpu_buffer *b, void *host, size_t bytes, bool upload, lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!b || b->owner!=g || !host || !bytes || bytes>b->bytes || (upload && b->readonly)) return fail(e,LIE_INVALID,"Invalid GPU buffer transfer");
    hipError_t rc=upload ? hipMemcpyAsync(b->data,host,bytes,hipMemcpyHostToDevice,g->stream) :
                         hipMemcpyAsync(host,b->data,bytes,hipMemcpyDeviceToHost,g->stream);
    if (rc==hipSuccess) rc=hipStreamSynchronize(g->stream);
    return checked(g,rc,e);
}
extern "C" lie_status lie_glm53_gpu_write(lie_glm53_gpu *g, lie_glm53_gpu_buffer *b, const void *p, size_t n, lie_error *e) {
    return transfer(g,b,const_cast<void *>(p),n,true,e);
}
extern "C" lie_status lie_glm53_gpu_read(lie_glm53_gpu *g, const lie_glm53_gpu_buffer *b, void *p, size_t n, lie_error *e) {
    return transfer(g,b,p,n,false,e);
}
extern "C" lie_status lie_glm53_gpu_read_deferred(lie_glm53_gpu *g,
    const lie_glm53_gpu_buffer *b,void *p,size_t n,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!g->submission_scope || !b || b->owner!=g || !p || !n || n>b->bytes)
        return fail(e,LIE_INVALID,"Invalid deferred GLM GPU read or inactive scope");
    hipError_t rc=hipMemcpyAsync(p,b->data,n,hipMemcpyDeviceToHost,g->stream);
    return checked(g,rc,e);
}
/* Same explicit four-product association and 32-lane descending sum as the
 * upstream numerical helper dependencies; no fast-math compiler flags. */
__device__ static float dot4_f32(float4 a, float4 b) {
    return a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
}
__device__ static float warp_sum_f32(float x) {
    for (int offset=16; offset>0; offset>>=1) x+=__shfl_down(x,offset,32);
    return x;
}
#include "kda_kernel.hip.inc"
#include "kda_prefill_kernel.hip.inc"
extern "C" lie_status lie_glm53_gpu_kda(lie_glm53_gpu *g, lie_glm53_gpu_buffer *const *b, uint32_t heads, lie_error *e) {
    lie_status s=owned(g,e); if (s!=LIE_OK) return s;
    if (!b || !heads || heads>64) return fail(e,LIE_INVALID,"Invalid KDA head count or buffers");
    size_t p=(size_t)heads*128;
    const size_t count[GLM_KDA_BUFFERS]={p,9*p,128*p,p,p,p,p,heads,p,4*p,4*p,4*p,heads,p,128};
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        if (!b[i] || b[i]->owner!=g || b[i]->bytes!=count[i]*sizeof(float) || (reinterpret_cast<uintptr_t>(b[i]->data)&15)) return fail(e,LIE_INVALID,"Invalid KDA buffer extent or owner");
        if (i<3 && b[i]->readonly) return fail(e,LIE_INVALID,"Read-only KDA output");
        for (unsigned j=0;j<i;++j) if (reinterpret_cast<uintptr_t>(b[j]->data)<reinterpret_cast<uintptr_t>(b[i]->data)+b[i]->bytes &&
            reinterpret_cast<uintptr_t>(b[i]->data)<reinterpret_cast<uintptr_t>(b[j]->data)+b[j]->bytes) return fail(e,LIE_INVALID,"Aliased KDA buffers");
    }
    hipLaunchKernelGGL(glm53_rocm_kda_decode_kernel,dim3(1,heads),dim3(128),0,g->stream,
        b[0]->data,b[1]->data,b[2]->data,b[3]->data,b[4]->data,b[5]->data,b[6]->data,b[7]->data,
        b[8]->data,b[9]->data,b[10]->data,b[11]->data,b[12]->data,b[13]->data,b[14]->data,
        heads,1,-5.0f,1.0e-5f);
    return complete(g,e);
}

extern "C" lie_status lie_glm53_gpu_kda_prefill(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *const *b,lie_glm53_gpu_buffer *conv_history,
    lie_glm53_gpu_buffer *state_history,uint32_t heads,uint32_t tokens,
    lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    if(!b || !heads || heads>64 || !tokens || tokens>4096)
        return fail(e,LIE_INVALID,"Invalid Flash KDA prefill geometry");
    const size_t p=(size_t)heads*128,a=p*tokens;
    const size_t count[GLM_KDA_BUFFERS]={a,9*p,128*p,a,a,a,a,(size_t)heads*tokens,a,
        4*p,4*p,4*p,heads,p,128};
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        if(!b[i] || b[i]->owner!=g || b[i]->bytes<count[i]*sizeof(float) ||
           (reinterpret_cast<uintptr_t>(b[i]->data)&15) || (i<=GLM_KDA_GATE && b[i]->readonly))
            return fail(e,LIE_INVALID,"Invalid Flash KDA prefill buffer");
        for(unsigned j=0;j<i;++j) {
            if(reinterpret_cast<uintptr_t>(b[j]->data)<reinterpret_cast<uintptr_t>(b[i]->data)+b[i]->bytes &&
               reinterpret_cast<uintptr_t>(b[i]->data)<reinterpret_cast<uintptr_t>(b[j]->data)+b[j]->bytes)
                return fail(e,LIE_INVALID,"Aliased Flash KDA prefill buffers");
        }
    }
    if((conv_history==nullptr)!=(state_history==nullptr) ||
       (conv_history && (tokens>3 ||
        !gpu_buffer_has(g,conv_history,(size_t)tokens*9*p*sizeof(float),true) ||
        !gpu_buffer_has(g,state_history,(size_t)tokens*128*p*sizeof(float),true) ||
        gpu_buffer_overlaps(conv_history,state_history))))
        return fail(e,LIE_INVALID,"Invalid Flash KDA state-history buffers");
    if(conv_history)for(unsigned i=0;i<GLM_KDA_BUFFERS;++i)
        if(gpu_buffer_overlaps(conv_history,b[i]) || gpu_buffer_overlaps(state_history,b[i]))
            return fail(e,LIE_INVALID,"Aliased Flash KDA state-history buffer");
    hipLaunchKernelGGL(glm53_rocm_kda_prefill_prepare_kernel,dim3(heads),dim3(128),0,g->stream,
        b[GLM_KDA_Q]->data,b[GLM_KDA_K]->data,b[GLM_KDA_V]->data,b[GLM_KDA_GATE]->data,
        b[GLM_KDA_CONV]->data,conv_history?conv_history->data:nullptr,
        b[GLM_KDA_Q_CONV]->data,b[GLM_KDA_K_CONV]->data,
        b[GLM_KDA_V_CONV]->data,b[GLM_KDA_A_LOG]->data,b[GLM_KDA_DT_BIAS]->data,
        heads,tokens,-5.0f);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    hipLaunchKernelGGL((glm53_rocm_kda_prefill_recurrence_kernel<16>),dim3(heads,8),dim3(512),0,g->stream,
        b[GLM_KDA_OUT]->data,b[GLM_KDA_STATE]->data,b[GLM_KDA_Q]->data,b[GLM_KDA_K]->data,
        b[GLM_KDA_V]->data,b[GLM_KDA_GATE]->data,b[GLM_KDA_BETA]->data,
        state_history?state_history->data:nullptr,heads,tokens);
    s=checked(g,hipGetLastError(),e);if(s!=LIE_OK)return s;
    hipLaunchKernelGGL(glm53_rocm_kda_prefill_output_kernel,dim3(tokens,heads),dim3(128),0,g->stream,
        b[GLM_KDA_OUT]->data,b[GLM_KDA_OUT_GATE]->data,b[GLM_KDA_OUT_NORM]->data,
        heads,tokens,1e-5f);
    return complete(g,e);
}

#include "numeric.hip.inc"
#include "kda_chunk_wrapper.hip.inc"
#include "hc_decode.hip.inc"
#include "qwen_quant_wrapper.hip.inc"
#include "qwen_mmq_wrapper.hip.inc"
#include "qwen_routed_wrapper.hip.inc"
#include "qwen_dense_wrapper.hip.inc"
#if LIE_GLM53_Q8_RECON_HGEMM
#include "q8_recon_wrapper.hip.inc"
#endif

#include "index_scores_prefill.hip.inc"
#include "dsa.hip.inc"
#include "index_select_batch.hip.inc"
#include "batch.hip.inc"
#include "decode_experts.hip.inc"
#include "decode_heads.hip.inc"
#include "dsa_batch.hip.inc"
