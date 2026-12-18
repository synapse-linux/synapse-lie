/* SPDX-License-Identifier: MIT */
/* Fixed2048 layout/state oracle adapted from LIE 7382bac210. Synthetic GPU data. */
#include "cuda_gdn_internal.h"
#include "cuda_qwen4exp_gdn_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned cases,comparisons,corruptions,suppressed;
static const unsigned outputs[]={LIE_GDN_OUTPUT,LIE_GDN_SUMS,LIE_GDN_STATE_OUT,LIE_GDN_CONV_OUT,
    LIE_GDN_Q,LIE_GDN_K,LIE_GDN_V,LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_Y};
typedef struct {lie_cuda_gdn_args *a;lie_cuda_span guard;} context;
static lie_status enqueue(void *ptr,unsigned candidate,lie_error *e) {
    context *c=ptr;
    if(candidate)return lie_cuda_gdn_typed_prefill_enqueue(&c->a[1],c->guard,e);
    lie_status s=lie_cuda_qwen4exp_gdn_pack_typed_enqueue(c->a[0].rows,
        c->a[1].buffers[LIE_GDN_PROJECTION],c->a[0].buffers[LIE_GDN_PROJECTION],c->a[0].stream,e);
    if(s!=LIE_OK)return s;
    return c->guard.data?lie_cuda_gdn_guard_enqueue(&c->a[0],c->guard,e):
        lie_cuda_gdn_enqueue(&c->a[0],e);
}
static uint16_t bf(float f) {
    uint32_t b;memcpy(&b,&f,4);return (uint16_t)((b+0x7fffu+((b>>16u)&1u))>>16u);
}
static int equal(lie_cuda_span a,lie_cuda_span b,unsigned f32,unsigned id) {
    uint8_t *x=malloc(a.bytes),*y=malloc(b.bytes);assert(x&&y&&a.bytes==b.bytes);
    assert(cudaMemcpy(x,a.data,a.bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
    assert(cudaMemcpy(y,b.data,b.bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
    int ok=!memcmp(x,y,a.bytes);
    if(!ok)fprintf(stderr,"Typed GDN frontier%u mismatch (%zu bytes)\n",id,(size_t)a.bytes);
    if(ok&&f32)for(size_t i=0;i<a.bytes/4u;++i)if(!isfinite(((float *)x)[i]))ok=0;
    if(ok) {
        x[0]^=1u;assert(memcmp(x,y,a.bytes));x[0]^=1u;++corruptions;
        size_t peer=2u;while(peer+2u<=a.bytes&&!memcmp(x,x+peer,2u))peer+=2u;
        assert(peer+2u<=a.bytes);uint8_t tmp[2];memcpy(tmp,x,2u);memcpy(x,x+peer,2u);memcpy(x+peer,tmp,2u);
        assert(memcmp(x,y,a.bytes));++corruptions;
        memset(x,0,a.bytes);assert(memcmp(x,y,a.bytes));++corruptions;++comparisons;
    }
    free(x);free(y);return ok;
}
static int run(unsigned guarded,cudaStream_t stream,
    lie_cuda_gdn_launch launch,void *fault) {
    const unsigned rows=LIE_GDN_TYPED_PREFILL_ROWS;
    lie_cuda_gdn_args a[2]={{.abi_version=LIE_CUDA_GDN_ABI,.struct_bytes=sizeof(a[0]),
        .mode=LIE_GDN_PREFILL,.rows=rows,.nk=16,.nv=48,.epsilon=1e-6f,.launch=launch,.stream=stream,
        .convention=LIE_GDN_GGUF_TILED}};a[1]=a[0];
    lie_error e={0};lie_cuda_gdn_sizes z;assert(lie_cuda_gdn_layout(a,&z,&e)==LIE_OK);
    assert(z.bytes[LIE_GDN_Q]&&z.bytes[LIE_GDN_Y]);
    for(unsigned arm=0;arm<2u;++arm)for(unsigned field=0;field<LIE_GDN_BUFFER_COUNT;++field) {
        const size_t bytes=(size_t)z.bytes[field];if(!bytes)continue;
        assert(cudaMalloc(&a[arm].buffers[field].data,bytes)==cudaSuccess);a[arm].buffers[field].bytes=bytes;
        void *data=malloc(bytes);assert(data);
        if(field==LIE_GDN_STATE_IN||field==LIE_GDN_A_LOG||field==LIE_GDN_DT_BIAS) {
            float *v=data;for(size_t i=0;i<bytes/4u;++i)v[i]=(float)((int)((i*73u+field*7u)%101u)-50)/4096.f;
            if(field==LIE_GDN_A_LOG)for(size_t i=0;i<bytes/4u;++i)v[i]=-.25f-(float)(i%17u)/64.f;
        } else {
            uint16_t *v=data;
            for(size_t i=0;i<bytes/2u;++i)v[i]=bf(field==LIE_GDN_NORM?.8f+(float)(i%13u)/64.f:
                (float)((int)((i*73u+field*7u)%101u)-50)/128.f);
            if(field==LIE_GDN_PROJECTION&&arm) {
                uint16_t *canonical=malloc(bytes);assert(canonical);memcpy(canonical,v,bytes);
                for(unsigned row=0;row<rows;++row) {
                    memcpy(v+(size_t)row*16384u,canonical+(size_t)row*16480u,16384u*2u);
                    memcpy(v+(size_t)rows*16384u+(size_t)row*96u,canonical+(size_t)row*16480u+16384u,96u*2u);
                }
                free(canonical);
            }
        }
        assert(cudaMemcpyAsync(a[arm].buffers[field].data,data,bytes,cudaMemcpyHostToDevice,stream)==cudaSuccess);
        assert(cudaStreamSynchronize(stream)==cudaSuccess);free(data);
    }
    assert(cudaMemsetAsync(fault,0,4u,stream)==cudaSuccess);
    context c={a,guarded?(lie_cuda_span){fault,4u}:(lie_cuda_span){0}};
    assert(enqueue(&c,0,&e)==LIE_OK&&enqueue(&c,1,&e)==LIE_OK);
    assert(cudaStreamSynchronize(stream)==cudaSuccess);
    for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i) {
        const unsigned f=outputs[i];const unsigned f32=f!=LIE_GDN_OUTPUT&&f!=LIE_GDN_CONV_OUT&&f!=LIE_GDN_V&&f!=LIE_GDN_Y;
        if(!equal(a[0].buffers[f],a[1].buffers[f],f32,f))return 0;
    }
    /* Compare canonical pack to the CPU-generated canonical row too; the
     * scalar GPU pack is part of the timed control, not an unchecked oracle. */
    uint16_t *pack=malloc(z.bytes[LIE_GDN_PROJECTION]);assert(pack);
    assert(cudaMemcpy(pack,a[0].buffers[LIE_GDN_PROJECTION].data,z.bytes[LIE_GDN_PROJECTION],cudaMemcpyDeviceToHost)==cudaSuccess);
    for(size_t i=0;i<z.bytes[LIE_GDN_PROJECTION]/2u;++i)
        assert(pack[i]==bf((float)((int)((i*73u+LIE_GDN_PROJECTION*7u)%101u)-50)/128.f));
    free(pack);
    /* A failed upstream guard must suppress every state/scratch/output write. */
    assert(cudaMemsetAsync(fault,1,4u,stream)==cudaSuccess);
    for(unsigned arm=0;arm<2u;++arm) {
        for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i)
            assert(cudaMemsetAsync(a[arm].buffers[outputs[i]].data,0xa5,z.bytes[outputs[i]],stream)==cudaSuccess);
        const lie_status s=arm?lie_cuda_gdn_typed_prefill_enqueue(&a[arm],(lie_cuda_span){fault,4u},&e):
            lie_cuda_gdn_guard_enqueue(&a[arm],(lie_cuda_span){fault,4u},&e);
        assert(s==LIE_OK&&cudaStreamSynchronize(stream)==cudaSuccess);
        for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i) {
            const lie_cuda_span b=a[arm].buffers[outputs[i]];uint8_t *v=malloc(b.bytes);assert(v);
            assert(cudaMemcpy(v,b.data,b.bytes,cudaMemcpyDeviceToHost)==cudaSuccess);
            for(size_t j=0;j<b.bytes;++j)assert(v[j]==0xa5u);
            free(v);++suppressed;
        }
    }
    for(unsigned arm=0;arm<2u;++arm)for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)
        if(a[arm].buffers[i].data)assert(cudaFree(a[arm].buffers[i].data)==cudaSuccess);
    ++cases;return 1;
}
int main(void) {
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    cudaStream_t stream=NULL;void *fault=NULL;
    assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess&&cudaMalloc(&fault,4u)==cudaSuccess);
    lie_cuda_gdn_launch launch;lie_error e={0};assert(lie_cuda_gdn_prepare(&launch,&e)==LIE_OK);
    for(unsigned guarded=0;guarded<2u;++guarded)assert(run(guarded,stream,launch,fault));
    assert(cudaFree(fault)==cudaSuccess&&cudaStreamDestroy(stream)==cudaSuccess);
    assert(cases==2u&&comparisons==20u&&corruptions==60u&&suppressed==40u);
    printf("{\"event\":\"complete\",\"exit_code\":0,\"cases\":%u,\"frontier_comparisons\":%u,\"corruption_rejects\":%u,\"fault_suppressions\":%u}\n",
        cases,comparisons,corruptions,suppressed);
    return 0;
}
