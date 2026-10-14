/* SPDX-License-Identifier: MIT */
/* Nonzero guards must skip even uninitialized numerical operands. */
#include "lie/cuda_hc.h"
#include "lie/cuda_moe.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while(0)
#define CUDA(x) do { cudaError_t r=(x);if(r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while(0)
static cudaStream_t stream;static void *allocations[80];static unsigned allocated;static lie_error error;
static lie_cuda_span device(size_t n) { if(!n)return (lie_cuda_span){0};CHECK(allocated<80);void *p;CUDA(cudaMalloc(&p,n));allocations[allocated++]=p;return (lie_cuda_span){p,n}; }
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static void fill(lie_cuda_span a,int value) { if(a.bytes)CUDA(cudaMemsetAsync(a.data,value,a.bytes,stream)); }
static void sentinel(lie_cuda_span a) { if(!a.bytes)return;unsigned char *p=malloc(a.bytes);CHECK(p);CUDA(cudaMemcpy(p,a.data,a.bytes,cudaMemcpyDeviceToHost));for(size_t i=0;i<a.bytes;++i)CHECK(p[i]==0xa5);free(p); }
static void run(unsigned rows,unsigned mode,unsigned inject) {
    lie_cuda_span guard=device(4);unsigned value=1;CUDA(cudaMemcpy(guard.data,&value,4,cudaMemcpyHostToDevice));
    lie_cuda_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.dims=2560,.streams=4,.low=320,.has_inject=inject,.prefill=mode,.epsilon=1e-6f,.stream=stream};
    lie_cuda_hc_sizes s;ok(lie_cuda_hc_layout(&a,&s,&error));for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)a.buffers[i]=device(s.bytes[i]);
    for(unsigned i=LIE_HC_NORMED;i<LIE_HC_DOWN_WORDS;++i)fill(a.buffers[i],0xa5);
    lie_cuda_moe_args m={.abi_version=1,.struct_bytes=sizeof(m),.dims=32,.width=64,.input_stride=32,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=4,.experts=17,.prefill=mode,.stream=stream}};
    ok(lie_cuda_experts_prepare(&m.launch,&error));lie_cuda_moe_sizes ms;ok(lie_cuda_moe_pairs_layout(&m,&ms,&error));
    m.x=device(ms.x);m.router=device(ms.router);m.gate_up=device(ms.gate_up);m.down=device(ms.down);m.logits=device(ms.logits);m.weights=device(ms.weights);m.act=device(ms.act);m.pair_output=device(ms.pair_output);
    m.plan.picks=device(ms.plan.picks_bytes);m.plan.members=device(ms.plan.members_bytes);m.plan.items=device(ms.plan.items_bytes);m.plan.counts=device(ms.plan.counts_bytes);m.plan.rank=device(ms.plan.rank_bytes);m.plan.hist=device(ms.plan.hist_bytes);
    fill(m.logits,0xa5);fill(m.act,0xa5);fill(m.pair_output,0xa5);
    CUDA(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_hc_guard_enqueue(&a,guard,&error));ok(lie_cuda_moe_pairs_guard_enqueue(&m,guard,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));
    for(unsigned i=LIE_HC_NORMED;i<LIE_HC_DOWN_WORDS;++i)sentinel(a.buffers[i]);
    sentinel(m.logits);sentinel(m.act);sentinel(m.pair_output);
    int counts[3];CUDA(cudaMemcpy(counts,m.plan.counts.data,sizeof(counts),cudaMemcpyDeviceToHost));CHECK(counts[2]==1);
    int *picks=malloc(ms.plan.picks_bytes);float *weights=malloc(ms.weights);CHECK(picks&&weights);
    CUDA(cudaMemcpy(picks,m.plan.picks.data,ms.plan.picks_bytes,cudaMemcpyDeviceToHost));CUDA(cudaMemcpy(weights,m.weights.data,ms.weights,cudaMemcpyDeviceToHost));
    for(unsigned i=0;i<ms.plan.pairs;++i)CHECK(picks[i]==-1&&weights[i]==0);
    CUDA(cudaMemcpy(&value,guard.data,4,cudaMemcpyDeviceToHost));CHECK(value==1);
    printf("{\"scope\":\"uninitialized-hc-moe-guard-fixture\",\"rows\":%u,\"prefill\":%u,\"inject\":%u,\"hc_parts\":%u,\"outputs_untouched\":true,\"guard_immutable\":true,\"plan_invalidated\":true,\"graph_replays\":2}\n",rows,mode,inject,s.down_parts);
    free(picks);free(weights);CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));while(allocated)CUDA(cudaFree(allocations[--allocated]));
}
int main(void) { CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));unsigned rows[]={1,17,33,129};for(unsigned mode=0;mode<2;++mode)for(unsigned i=0;i<4;++i)for(unsigned inject=0;inject<2;++inject)run(rows[i],mode,inject);CUDA(cudaStreamDestroy(stream));puts("CUDA HC/MoE guards: 16 cases PASS (NO MODEL INFERENCE)");return 0; }
