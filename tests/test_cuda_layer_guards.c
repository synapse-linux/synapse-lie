/* SPDX-License-Identifier: MIT */
/* Uninitialized numerical operands deliberately remain unread on upstream fault.
 * Only control frontier, guard, status/bookkeeping and sentinels are initialized.
 * This fixture is not original-weight inference or a performance benchmark. */
#include "attn_layer_fixture.h"
#include "lie/cuda_linear_layer.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"Check %d: %s\n",__LINE__,#x);exit(2); } } while(0)
#define CUDA(x) do { cudaError_t cuda_result_=(x);if(cuda_result_!=cudaSuccess) { fprintf(stderr,"CUDA %d: %s\n",__LINE__,cudaGetErrorString(cuda_result_));exit(3); } } while(0)
static lie_error error;static cudaStream_t stream;static void *allocations[256];static unsigned count;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static lie_cuda_span alloc(size_t n) { if(!n)return (lie_cuda_span){0};CHECK(count<256);void *p=NULL;CUDA(cudaMalloc(&p,n));allocations[count++]=p;return (lie_cuda_span){p,n}; }
static void upload(lie_cuda_span to,unsigned value) { CUDA(cudaMemcpyAsync(to.data,&value,4,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static unsigned read_u32(lie_cuda_span s) { unsigned v;CUDA(cudaMemcpyAsync(&v,s.data,4,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return v; }
static void sentinel(lie_cuda_span s) {
    unsigned char bytes[4096];for(size_t at=0;at<s.bytes;) { size_t n=s.bytes-at;if(n>sizeof(bytes))n=sizeof(bytes);
        CUDA(cudaMemcpyAsync(bytes,(char*)s.data+at,n,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));for(size_t j=0;j<n;++j)CHECK(bytes[j]==0xa5);at+=n;
    }
}
static void projection(lie_cuda_qmm_args *a) {
    lie_cuda_qmm_sizes s;ok(lie_cuda_qmm_plan(a,&s,&error));a->words=alloc(s.words_bytes);a->scales=alloc(s.parameter_bytes);a->biases=alloc(s.parameter_bytes);
}
static void run(unsigned rows,unsigned mode,unsigned moe_mode,unsigned nv,unsigned bits,unsigned rope) {
    lie_cuda_attn_layer_args a=lie_test_attn_layer_make_modes(rows,4096,mode,moe_mode,bits,rope,stream,alloc);
    ok(lie_cuda_experts_prepare(&a.moe.launch,&error));upload(a.attention.prep.position,2051);
    lie_cuda_linear_layer_args l={.abi_version=1,.struct_bytes=sizeof(l),.attention_hc=a.attention_hc,.mlp_hc=a.mlp_hc,.moe=a.moe,
        .input=a.input,.output=alloc(a.output.bytes),.output_pss=alloc(a.output_pss.bytes),.status=alloc(4)};
    l.gdn=(lie_cuda_gdn_block_args){.abi_version=1,.struct_bytes=sizeof(l.gdn),.gdn={.abi_version=1,.struct_bytes=sizeof(lie_cuda_gdn_args),
        .mode=mode,.rows=rows,.nk=nv/3,.nv=nv,.epsilon=1e-6f,.stream=stream}};ok(lie_cuda_gdn_prepare(&l.gdn.gdn.launch,&error));
    lie_cuda_gdn_sizes gs;ok(lie_cuda_gdn_layout(&l.gdn.gdn,&gs,&error));for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)l.gdn.gdn.buffers[i]=alloc(gs.bytes[i]);
    l.gdn.input=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_qmm_args),.m=rows,.n=gs.projection_width,.k=2560,.input_stride=2560,.mode=mode,.stream=stream,
        .x=l.attention_hc.buffers[LIE_HC_MIXED],.sums=l.attention_hc.buffers[LIE_HC_MIX_SUMS],.output=l.gdn.gdn.buffers[LIE_GDN_PROJECTION]};projection(&l.gdn.input);
    l.gdn.output=l.gdn.input;l.gdn.output.n=2560;l.gdn.output.k=l.gdn.output.input_stride=nv*128;l.gdn.output.x=l.gdn.gdn.buffers[LIE_GDN_OUTPUT];l.gdn.output.sums=l.gdn.gdn.buffers[LIE_GDN_SUMS];l.gdn.output.output=alloc(rows*2560u*2);projection(&l.gdn.output);
    /* Linear -> attention consumes the preceding status on the same stream.
     * Shared scratch is legal across completed/ordered layers, never within one. */
    a.input=l.output;lie_cuda_span guard=alloc(4);upload(guard,0x80000000u);
    lie_cuda_span outputs[]={l.output,l.output_pss,l.gdn.gdn.buffers[LIE_GDN_STATE_OUT],l.gdn.gdn.buffers[LIE_GDN_CONV_OUT],
        a.output,a.output_pss,a.attention.prep.q,a.attention.prep.k,a.attention.prep.v,a.attention.prep.k_scales,a.attention.prep.v_scales,
        a.attention.prep.iq,a.attention.prep.index_keys,a.attention.index.pooled};
    for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i)if(outputs[i].bytes)CUDA(cudaMemsetAsync(outputs[i].data,0xa5,outputs[i].bytes,stream));
    CUDA(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;
    CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_linear_layer_guard_enqueue(&l,guard,&error));ok(lie_cuda_attn_layer_guard_enqueue(&a,l.status,&error));
    CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    for(unsigned replay=0;replay<2;++replay) { CUDA(cudaGraphLaunch(exec,stream));CHECK(read_u32(l.status)==LIE_LINEAR_UPSTREAM && read_u32(a.status)==LIE_ATTN_LAYER_UPSTREAM);
        for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i)if(outputs[i].bytes)sentinel(outputs[i]);
    }
    CHECK(read_u32(guard)==0x80000000u);CHECK(read_u32(a.attention.prep.status)==LIE_ATTN_PREP_UPSTREAM);
    ok(lie_cuda_gdn_block_guard_enqueue(&l.gdn,guard,&error));ok(lie_cuda_attn_block_guard_enqueue(&a.attention,guard,&error));CUDA(cudaStreamSynchronize(stream));
    for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i)if(outputs[i].bytes)sentinel(outputs[i]);
    /* Replay must skip even an uninitialized recurrent state and saved K/V/G/B. */
    for(unsigned keep=0;keep<2;++keep) {
        lie_cuda_gdn_args r=l.gdn.gdn;r.mode=LIE_GDN_REPLAY;r.rows=keep?rows:0;lie_cuda_gdn_sizes sizes;ok(lie_cuda_gdn_layout(&r,&sizes,&error));
        for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)if(!sizes.bytes[i])r.buffers[i]=(lie_cuda_span){0};
        ok(lie_cuda_gdn_guard_enqueue(&r,guard,&error));CUDA(cudaStreamSynchronize(stream));sentinel(r.buffers[LIE_GDN_STATE_OUT]);sentinel(r.buffers[LIE_GDN_CONV_OUT]);
    }
    /* Standalone preparation also protects an uninitialized control position. */
    lie_cuda_attn_prep_args prep=a.attention.prep;prep.position=alloc(4);ok(lie_cuda_attn_prep_guard_enqueue(&prep,guard,&error));CHECK(read_u32(prep.status)==LIE_ATTN_PREP_UPSTREAM);
    lie_cuda_span *spans[96];lie_test_attn_layer_spans(&a,spans);CHECK(spans[95]->data==a.status.data);
    printf("{\"scope\":\"uninitialized-linear-attention-chain\",\"rows\":%u,\"prefill\":%u,\"expert_prefill\":%u,\"nv\":%u,\"bits\":%u,\"rope\":%u,\"graph_replays\":2,\"all_outputs_preserved\":true,\"upstream_immutable\":true,\"replay_zero_and_all\":true}\n",rows,mode,moe_mode,nv,bits,rope);fflush(stdout);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));CUDA(cudaStreamSynchronize(stream));while(count)CUDA(cudaFree(allocations[--count]));
}
int main(void) {
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    for(unsigned mode=0;mode<2;++mode)for(unsigned moe_mode=0;moe_mode<2;++moe_mode)for(unsigned shape=0;shape<2;++shape)for(unsigned rope=0;rope<3;++rope)run(shape?33:1,mode,moe_mode,shape?48:24,shape?8:0,rope);
    CUDA(cudaStreamDestroy(stream));return 0;
}
