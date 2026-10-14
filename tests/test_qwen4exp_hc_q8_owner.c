/* SPDX-License-Identifier: MIT */
/* Host fault/lifetime checks of actual owner code; no GPU arithmetic. */
#include "../src/cuda_qwen4exp_weights.c"
#include <assert.h>
static unsigned stage_count,drains,retires;
static int allocation_error,stage_error,copy_error,nonfinite,retire_error;
static lie_gguf_tensor_info info={.type=LIE_GGUF_F16,.rank=2,.dimensions={32,1},.data_bytes=64};
static unsigned short raw[64];
const lie_gguf_file *lie_qwen4exp_gguf_file(const lie_qwen4exp_gguf *m){(void)m;return (void *)4;}
const lie_gguf_tensor_info *lie_gguf_file_tensor_at(const lie_gguf_file *f,size_t n){(void)f;(void)n;return &info;}
void *lie_cuda_weight_source_stream(const lie_cuda_weight_source *s){(void)s;return (void *)5;}
lie_status lie_cuda_memory_allocate(lie_cuda_memory *m,uint64_t n,void **p,lie_error *e){
    (void)m;(void)e;if(allocation_error)return LIE_RESOURCE_LIMIT;*p=calloc(1,(size_t)n);return *p?LIE_OK:LIE_RESOURCE_LIMIT;
}
lie_status lie_cuda_memory_retire(lie_cuda_memory *m,lie_cache_buffer b,lie_error *e){
    (void)m;(void)e;if(retire_error)return LIE_BACKEND_FAILED;
    ++retires;free(b.data);return LIE_OK;
}
lie_status lie_cuda_weight_source_close(lie_cuda_weight_source **s,lie_error *e){(void)e;*s=0;return LIE_OK;}
lie_status lie_cuda_weight_tensor_retire(lie_cuda_weight_tensor **s,lie_error *e){(void)e;*s=0;return LIE_OK;}
const char *cudaGetErrorString(cudaError_t c){(void)c;return "injected CUDA failure";}
cudaError_t cudaMemsetAsync(void *p,int v,size_t n,cudaStream_t s){(void)s;memset(p,v,n);return 0;}
cudaError_t cudaMemcpyAsync(void *p,const void *q,size_t n,int k,cudaStream_t s){
    (void)k;(void)s;if(copy_error)return 1;memcpy(p,q,n);return 0;
}
cudaError_t cudaStreamSynchronize(cudaStream_t s){(void)s;++drains;return 0;}
lie_status lie_cuda_ds4_retype_q8_enqueue(const lie_cuda_ds4_retype_q8_args *a,lie_error *e){
    lie_cuda_ds4_retype_q8_sizes z;
    lie_status s=lie_cuda_ds4_retype_q8_validate(a,&z,e);assert(s==LIE_OK);
    ++stage_count;if(stage_error&&stage_count==2)return LIE_BACKEND_FAILED;
    if(nonfinite)*(uint32_t *)a->fault.data=1u;
    return LIE_OK;
}
static lie_cuda_qwen4exp_weights *fixture(void){
    lie_cuda_qwen4exp_weights *w=calloc(1,sizeof(*w));assert(w);
    w->owner=pthread_self();w->model=(void *)3;w->memory=(void *)2;w->source=(void *)1;
    w->tensor_count=2;w->spans=calloc(2,sizeof(*w->spans));assert(w->spans);
    w->fp8_prefill=calloc(2,sizeof(*w->fp8_prefill));assert(w->fp8_prefill);
    w->spans[0]=(lie_cuda_span){raw,64};w->spans[1]=(lie_cuda_span){raw+32,64};
    w->hc_q8=(hc_q8_plan){.entries={{0,0,34},{1,34,34}},.count=2,.bytes=72};
    stage_count=drains=retires=0;return w;
}
int main(void){
    hc_q8_plan plan={0};lie_qwen4exp_tensor t={.index=0,.info=&info};
    assert(hc_q8_add(&plan,&t,0)==LIE_OK&&plan.count==1&&plan.bytes==34);
    assert(hc_q8_add(&plan,&t,0)==LIE_OK&&plan.count==1);
    for(unsigned failure=0;failure<5;++failure){
        allocation_error=failure==1;stage_error=failure==2;copy_error=failure==3;nonfinite=failure==4;
        lie_cuda_qwen4exp_weights *w=fixture();
        lie_status s=prepare_hc_q8(w,0);
        assert((s==LIE_OK)==(failure==0));assert(w->hc_q8_ready==(failure==0));
        assert(drains==(allocation_error?0u:1u));
        if(!allocation_error)assert(w->resident_bytes==72&&w->loaded_bytes==72);
        assert(lie_cuda_qwen4exp_weights_close(&w,0)==LIE_OK&&!w);
        assert(retires==(allocation_error?0u:1u));
    }
    allocation_error=stage_error=copy_error=nonfinite=0;
    lie_cuda_qwen4exp_weights *w=fixture();assert(prepare_hc_q8(w,0)==LIE_OK);
    retire_error=1;
    assert(lie_cuda_qwen4exp_weights_close(&w,0)==LIE_BACKEND_FAILED&&w&&w->hc_q8_arena.data);
    retire_error=0;
    assert(lie_cuda_qwen4exp_weights_close(&w,0)==LIE_OK&&!w&&retires==1);
    return 0;
}

lie_status lie_cuda_ds4_dense_handle_close(void **handle,lie_error *e) {
    (void)e;assert(handle);*handle=NULL;return LIE_OK;
}
