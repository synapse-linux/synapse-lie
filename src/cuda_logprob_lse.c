/* SPDX-License-Identifier: MIT */
/* C17 ownership/launch of unchanged original TensorFold17c73e18 raw LSE
 * compiled artifacts. MIT notice: third_party/TensorFold-LICENSE. */
#include "lie/cuda_logprob_lse.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_cuda_logprob_lse {
    lie_cuda_memory *memory;
    const lie_cuda_logprob_lse_bundle *bundle;
    void *stream;
    pthread_t creator;
    int device;
    CUcontext context;
    CUmodule modules[2];CUfunction functions[2];
    uint32_t pinned,failed;
    uint64_t submissions;
};
size_t lie_cuda_logprob_lse_storage(void) {return sizeof(lie_cuda_logprob_lse);}
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status runtime(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static lie_status driver(CUresult r,lie_error *e) {
    if(r==CUDA_SUCCESS)return LIE_OK;
    const char *message=NULL;
    cuGetErrorString(r,&message);
    return fail(e,LIE_BACKEND_FAILED,message?message:"CUDA raw-logprob driver failure");
}
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status owner(lie_cuda_logprob_lse *p,uint32_t allow_failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing raw-logprob kernel owner");
    if(!pthread_equal(p->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Raw-logprob kernel belongs to another thread");
    int device;TRY(runtime(cudaGetDevice(&device),e));
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Raw-logprob owner device changed");
    if(p->context){CUcontext context;TRY(driver(cuCtxGetCurrent(&context),e));if(context!=p->context)return fail(e,LIE_WRONG_OWNER,"Raw-logprob owner context changed");}
    if(p->failed && !allow_failed)return fail(e,LIE_BACKEND_FAILED,"Raw-logprob kernel owner is poisoned");
    return LIE_OK;
}
static lie_status load(lie_cuda_logprob_lse *p,uint32_t which,const lie_cuda_logprob_lse_image *image,lie_error *e) {
    TRY(driver(cuModuleLoadData(p->modules+which,image->data),e));
    TRY(driver(cuModuleGetFunction(p->functions+which,p->modules[which],image->symbol),e));
    int maximum;TRY(driver(cuFuncGetAttribute(&maximum,CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,p->functions[which]),e));
    if(maximum<128)return fail(e,LIE_BACKEND_FAILED,"Original raw-logprob kernel cannot launch its four warps");
    if(image->shared_bytes>49152)TRY(driver(cuFuncSetAttribute(p->functions[which],CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,(int)image->shared_bytes),e));
    return LIE_OK;
}
lie_status lie_cuda_logprob_lse_create(lie_cuda_memory *memory,const lie_cuda_logprob_lse_bundle *b,uint64_t budget,lie_cuda_logprob_lse **out,lie_error *e) {
    if(!memory || !out || *out)return fail(e,LIE_INVALID,"Invalid raw-logprob kernel admission");
    lie_cuda_logprob_lse_sizes z;TRY(lie_cuda_logprob_lse_plan(b,1,&z,e));
    if(sizeof(lie_cuda_logprob_lse)>budget)return fail(e,LIE_RESOURCE_LIMIT,"Raw-logprob ownership exceeds metadata budget");
    int device;TRY(runtime(cudaGetDevice(&device),e));struct cudaDeviceProp prop;TRY(runtime(cudaGetDeviceProperties(&prop,device),e));
    if((uint32_t)(10*prop.major+prop.minor)!=b->sm)return fail(e,LIE_INVALID,"Original raw-logprob bundle targets a different CUDA architecture");
    lie_cuda_logprob_lse *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate raw-logprob kernel owner");
    p->memory=memory;p->bundle=b;p->creator=pthread_self();p->device=device;p->failed=1;*out=p;
    TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->pinned=1;
    TRY(driver(cuCtxGetCurrent(&p->context),e));if(!p->context)return fail(e,LIE_BACKEND_FAILED,"Raw-logprob queue has no current CUDA context");
    TRY(load(p,0,&b->parts,e));TRY(load(p,1,&b->finish,e));p->failed=0;return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t bytes) {
    uintptr_t at=(uintptr_t)s.data;return s.data && !(at%16) && bytes<=s.bytes && bytes<=SIZE_MAX && bytes<=UINTPTR_MAX-at;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return x<=y?y-x<n:x-y<m;
}
static lie_status launch(lie_cuda_logprob_lse *p,uint32_t which,uint32_t rows,uint32_t columns,lie_cuda_span a,lie_cuda_span b,lie_error *e) {
    const lie_cuda_logprob_lse_image *image=which?&p->bundle->finish:&p->bundle->parts;
    CUdeviceptr x=(CUdeviceptr)(uintptr_t)a.data,y=(CUdeviceptr)(uintptr_t)b.data,zero=0;
    void *args[]={&x,&y,&zero,&zero};
    TRY(driver(cuLaunchKernel(p->functions[which],rows,columns,1,128,1,1,image->shared_bytes,(CUstream)p->stream,args,NULL),e));
    ++p->submissions;return LIE_OK;
}
lie_status lie_cuda_logprob_lse_enqueue(lie_cuda_logprob_lse *p,uint32_t rows,lie_cuda_span input,lie_cuda_span parts,lie_cuda_span lse,lie_error *e) {
    TRY(owner(p,0,e));lie_cuda_logprob_lse_sizes z;TRY(lie_cuda_logprob_lse_plan(p->bundle,rows,&z,e));
    if(!span(input,z.input_bytes) || !span(parts,z.parts_bytes) || !span(lse,z.lse_bytes) ||
       overlap(input,z.input_bytes,parts,z.parts_bytes) || overlap(input,z.input_bytes,lse,z.lse_bytes) || overlap(parts,z.parts_bytes,lse,z.lse_bytes))
        return fail(e,LIE_INVALID,"Invalid or overlapping raw-logprob DEVICE loans");
    if(p->submissions>UINT64_MAX-2)return fail(e,LIE_RESOURCE_LIMIT,"Raw-logprob submission counter exhausted");
    p->failed=1;TRY(launch(p,0,rows,z.tiles,input,parts,e));TRY(launch(p,1,rows,1,parts,lse,e));p->failed=0;return LIE_OK;
}
lie_status lie_cuda_logprob_lse_snapshot(lie_cuda_logprob_lse *p,lie_cuda_logprob_lse_status *out,lie_error *e) {
    TRY(owner(p,1,e));
    if(!out || ((uintptr_t)out%_Alignof(lie_cuda_logprob_lse_status)) || sizeof(*out)>UINTPTR_MAX-(uintptr_t)out ||
       overlap((lie_cuda_span){out,sizeof(*out)},sizeof(*out),(lie_cuda_span){p,sizeof(*p)},sizeof(*p)))return fail(e,LIE_INVALID,"Invalid raw-logprob kernel status destination");
    *out=(lie_cuda_logprob_lse_status){sizeof(*p),p->bundle->parts.bytes+p->bundle->finish.bytes,p->submissions,p->bundle->columns,p->bundle->stride,p->bundle->sm,p->failed};return LIE_OK;
}
lie_status lie_cuda_logprob_lse_close(lie_cuda_logprob_lse **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing raw-logprob close destination");
    lie_cuda_logprob_lse *p=*out;
    if(!p)return LIE_OK;
    TRY(owner(p,1,e));if(p->pinned)TRY(runtime(cudaStreamSynchronize(p->stream),e));
    for(uint32_t i=0;i<2;++i)if(p->modules[i]){TRY(driver(cuModuleUnload(p->modules[i]),e));p->modules[i]=NULL;p->functions[i]=NULL;}
    if(p->pinned){TRY(lie_cuda_memory_unpin(p->memory,e));p->pinned=0;}free(p);*out=NULL;return LIE_OK;
}
