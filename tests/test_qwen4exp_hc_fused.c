/* SPDX-License-Identifier: MIT */
/* GPU numerical comparison for the small-row Antirez Q8_0 HC fusion. */
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {HIDDEN=2560,STREAMS=4,WIDE=HIDDEN*STREAMS,LOW=320,Q8_BLOCK=34};
typedef struct {void *data;size_t bytes;} allocation;
typedef struct {
    allocation h,pss,norm,down,up,inject;
    allocation normed,down_logits,inject_logits,activations,up_output,mixed,gates;
} buffers;

static int cuda_ok(cudaError_t s,const char *where) {
    if(s==cudaSuccess)return 1;
    fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(s));return 0;
}
static int device_alloc(allocation *a,size_t bytes,const void *host) {
    a->bytes=bytes;
    if(!bytes)return host==NULL;
    if(!cuda_ok(cudaMalloc(&a->data,bytes),"cudaMalloc"))return 0;
    return !host||cuda_ok(cudaMemcpy(a->data,host,bytes,cudaMemcpyHostToDevice),"H2D");
}
static void device_free(allocation *a) {
    if(a->data)cudaFree(a->data);
    *a=(allocation){0};
}
static uint16_t bf16(float x) {
    uint32_t bits;memcpy(&bits,&x,sizeof(bits));
    bits+=UINT32_C(0x7fff)+((bits>>16)&1u);return (uint16_t)(bits>>16);
}
static void fill_q8(uint8_t *p,uint32_t rows,uint32_t k,uint32_t salt) {
    const uint32_t groups=k/32u;
    for(uint32_t r=0;r<rows;++r)for(uint32_t g=0;g<groups;++g) {
        uint8_t *block=p+((size_t)r*groups+g)*Q8_BLOCK;
        block[0]=0;block[1]=0x3c; /* FP16 scale 1.0 */
        for(uint32_t i=0;i<32u;++i)
            ((int8_t *)(block+2u))[i]=(int8_t)((int32_t)((r*7u+g*3u+i*5u+salt)%15u)-7);
    }
}
static int inputs(buffers *b,uint32_t rows,uint32_t inject) {
    uint8_t *down=malloc((size_t)LOW*(WIDE/32u)*Q8_BLOCK);
    uint8_t *up=malloc((size_t)WIDE*(LOW/32u)*Q8_BLOCK);
    uint16_t *norm=malloc((size_t)WIDE*sizeof(*norm));
    uint16_t *inj=inject?malloc((size_t)WIDE*STREAMS*sizeof(*inj)):NULL;
    uint16_t *h=malloc((size_t)rows*WIDE*sizeof(*h));
    float *pss=malloc((size_t)rows*(HIDDEN/256u)*STREAMS*sizeof(*pss));
    if(!down||!up||!norm||(inject&&!inj)||!h||!pss)goto bad;
    fill_q8(down,LOW,WIDE,1u);fill_q8(up,WIDE,LOW,7u);
    for(uint32_t i=0;i<WIDE;++i)norm[i]=0x3f80u;
    if(inject)for(uint64_t i=0;i<(uint64_t)WIDE*STREAMS;++i)inj[i]=0x3400u;
    for(uint64_t i=0;i<(uint64_t)rows*WIDE;++i)
        h[i]=bf16((float)((int)(i%23u)-11)*0.0078125f);
    for(uint32_t r=0;r<rows;++r)for(uint32_t c=0;c<HIDDEN/256u;++c)
        for(uint32_t s=0;s<STREAMS;++s)
            pss[((size_t)r*(HIDDEN/256u)+c)*STREAMS+s]=0.125f+0.00390625f*(float)(c+s);
    int ok=device_alloc(&b->down,(size_t)LOW*(WIDE/32u)*Q8_BLOCK,down)&&
        device_alloc(&b->up,(size_t)WIDE*(LOW/32u)*Q8_BLOCK,up)&&
        device_alloc(&b->norm,(size_t)WIDE*sizeof(*norm),norm)&&
        device_alloc(&b->inject,inject?(size_t)WIDE*STREAMS*sizeof(*inj):0,inj)&&
        device_alloc(&b->h,(size_t)rows*WIDE*sizeof(*h),h)&&
        device_alloc(&b->pss,(size_t)rows*(HIDDEN/256u)*STREAMS*sizeof(*pss),pss);
    free(down);free(up);free(norm);free(inj);free(h);free(pss);return ok;
bad:
    free(down);free(up);free(norm);free(inj);free(h);free(pss);return 0;
}
static int outputs(buffers *b,uint32_t rows,uint32_t inject,uint32_t separate) {
    return device_alloc(&b->normed,(size_t)rows*WIDE*2u,NULL)&&
        device_alloc(&b->down_logits,(size_t)rows*LOW*sizeof(float),NULL)&&
        device_alloc(&b->inject_logits,inject?(size_t)rows*STREAMS*sizeof(float):0,NULL)&&
        device_alloc(&b->activations,(size_t)rows*LOW*2u,NULL)&&
        device_alloc(&b->up_output,separate?(size_t)rows*WIDE*2u:0,NULL)&&
        device_alloc(&b->mixed,(size_t)rows*HIDDEN*2u,NULL)&&
        device_alloc(&b->gates,inject?(size_t)rows*STREAMS*2u:0,NULL);
}
static void release(buffers *b) {
    device_free(&b->h);device_free(&b->pss);device_free(&b->norm);
    device_free(&b->down);device_free(&b->up);device_free(&b->inject);
    device_free(&b->normed);device_free(&b->down_logits);
    device_free(&b->inject_logits);device_free(&b->activations);
    device_free(&b->up_output);device_free(&b->mixed);device_free(&b->gates);
}
static void release_outputs(buffers *b) {
    device_free(&b->normed);device_free(&b->down_logits);
    device_free(&b->inject_logits);device_free(&b->activations);
    device_free(&b->up_output);device_free(&b->mixed);device_free(&b->gates);
}
static lie_cuda_span span(allocation a) {return (lie_cuda_span){a.data,a.bytes};}
static int equal(allocation a,allocation b) {
    if(a.bytes!=b.bytes)return 0;
    if(!a.bytes)return 1;
    void *x=malloc(a.bytes),*y=malloc(b.bytes);
    if(!x||!y){free(x);free(y);return 0;}
    const int ok=cuda_ok(cudaMemcpy(x,a.data,a.bytes,cudaMemcpyDeviceToHost),"D2H fused")&&
        cuda_ok(cudaMemcpy(y,b.data,b.bytes,cudaMemcpyDeviceToHost),"D2H reference")&&
        memcmp(x,y,a.bytes)==0;
    free(x);free(y);return ok;
}
static lie_cuda_qwen4exp_tensor_view view(allocation a,uint32_t type,
    uint32_t k,uint32_t n) {
    return (lie_cuda_qwen4exp_tensor_view){.encoded=span(a),.type=type,
        .rank=2,.dimensions={k,n}};
}
static int run_case(uint32_t rows,uint32_t inject,cudaStream_t stream) {
    buffers fast={0},reference={0};int ok=0;
    if(!inputs(&fast,rows,inject))goto done;
    reference.down=fast.down;reference.up=fast.up;reference.norm=fast.norm;
    reference.inject=fast.inject;reference.h=fast.h;reference.pss=fast.pss;
    if(!outputs(&fast,rows,inject,0)||!outputs(&reference,rows,inject,1))goto done;
    lie_cuda_qwen4exp_hc_readout_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
        .struct_bytes=sizeof(a),.rows=rows,.has_inject=inject,
        .epsilon=1.0e-6f,.stream=stream,
        .norm=view(fast.norm,LIE_GGUF_BF16,HIDDEN,STREAMS),
        .down=view(fast.down,LIE_GGUF_Q8_0,WIDE,LOW),
        .up=view(fast.up,LIE_GGUF_Q8_0,LOW,WIDE),
        .h=span(fast.h),.pss=span(fast.pss),.normed=span(fast.normed),
        .down_logits=span(fast.down_logits),.inject_logits=span(fast.inject_logits),
        .activations=span(fast.activations),.mixed=span(fast.mixed),
        .injection=span(fast.gates)};
    if(inject)a.inject_weight=view(fast.inject,LIE_GGUF_F16,WIDE,STREAMS);
    lie_cuda_qwen4exp_hc_readout_args b=a;
    b.norm=view(reference.norm,LIE_GGUF_BF16,HIDDEN,STREAMS);
    b.down=view(reference.down,LIE_GGUF_Q8_0,WIDE,LOW);
    b.up=view(reference.up,LIE_GGUF_Q8_0,LOW,WIDE);
    b.h=span(reference.h);b.pss=span(reference.pss);b.normed=span(reference.normed);
    b.down_logits=span(reference.down_logits);b.inject_logits=span(reference.inject_logits);
    b.activations=span(reference.activations);b.up_output=span(reference.up_output);
    b.mixed=span(reference.mixed);b.injection=span(reference.gates);
    if(!lie_cuda_qwen4exp_hc_readout_fused_eligible(&a))goto done;
    lie_error error={0};lie_status s=lie_cuda_qwen4exp_hc_fused_norm_down(&a,&error);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_readout_act_kernel(&a,&error);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_fused_up_mix(&a,&error);
    if(s!=LIE_OK){fprintf(stderr,"fused enqueue: %s\n",error.message);goto done;}
    s=lie_cuda_qwen4exp_hc_readout_normed_kernel(&b,&error);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_dense_mm_enqueue(&b.down,rows,WIDE,
        b.normed,b.down_logits,1u,stream,&error);
    if(s==LIE_OK&&inject)s=lie_cuda_qwen4exp_dense_mm_enqueue(&b.inject_weight,
        rows,WIDE,b.normed,b.inject_logits,1u,stream,&error);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_readout_act_kernel(&b,&error);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_dense_mm_enqueue(&b.up,rows,LOW,
        b.activations,b.up_output,0u,stream,&error);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_hc_readout_mix_kernel(&b,&error);
    if(s!=LIE_OK){fprintf(stderr,"reference enqueue: %s\n",error.message);goto done;}
    if(!cuda_ok(cudaStreamSynchronize(stream),"CUDA synchronize"))goto done;
    ok=equal(fast.normed,reference.normed)&&equal(fast.down_logits,reference.down_logits)&&
       equal(fast.inject_logits,reference.inject_logits)&&
       equal(fast.activations,reference.activations)&&equal(fast.gates,reference.gates)&&
       equal(fast.mixed,reference.mixed);
    if(!ok)fprintf(stderr,"fused HC mismatch (rows=%u inject=%u)\n",rows,inject);
done:
    /* Shared input/weight allocations are retired once through `fast`. */
    cudaStreamSynchronize(stream);release_outputs(&reference);release(&fast);return ok;
}
int main(void) {
    int devices=0;cudaError_t s=cudaGetDeviceCount(&devices);
    if(s!=cudaSuccess){fprintf(stderr,"CUDA device query: %s\n",cudaGetErrorString(s));return 77;}
    if(!devices)return 77;
    cudaStream_t stream=NULL;
    if(!cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create stream"))return 1;
    const int ok=run_case(1,0,stream)&&run_case(5,1,stream);
    const int sync_ok=cuda_ok(cudaStreamSynchronize(stream),"final synchronize");
    const int destroy_ok=cuda_ok(cudaStreamDestroy(stream),"destroy stream");
    return ok&&sync_ok&&destroy_ok?0:1;
}
