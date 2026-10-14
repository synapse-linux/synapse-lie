/* SPDX-License-Identifier: MIT */
/* Eager runtime launch diagnostic. Synthetic logits, not model inference. */
#include "lie/cuda_sampling.h"
#include "cuda_attn_multi_diag.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int lie_test_qwen_multi_trace_begin(void *);
int lie_test_qwen_multi_trace_end(void *,lie_test_multi_trace *,char *);
static void check(int pass) { if(!pass)exit(90); }

int main(void) {
    lie_error e={0};lie_cuda_sampling_sizes p;
    check(lie_cuda_sampling_plan(32,&p,&e)==LIE_OK);
    cudaStream_t stream=NULL;void *logits=NULL,*scratch=NULL,*output=NULL;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    check(cudaMalloc(&logits,64)==cudaSuccess);
    check(cudaMalloc(&scratch,(size_t)p.scratch_bytes)==cudaSuccess);
    check(cudaMalloc(&output,(size_t)p.output_bytes)==cudaSuccess);
    uint16_t values[32]={0};values[7]=0x3f80;
    check(cudaMemcpyAsync(logits,values,sizeof(values),cudaMemcpyHostToDevice,stream)==cudaSuccess);
    lie_cuda_sampling_args a={.abi_version=LIE_CUDA_SAMPLING_ABI,.struct_bytes=sizeof(a),
        .vocab=32,.position=1,.sampling={.temperature=0,.top_k=20,.top_p=.95,.seed=1234},
        .stream=stream,.logits={logits,64},.scratch={scratch,p.scratch_bytes},.output={output,p.output_bytes}};
    check(lie_cuda_sampling_enqueue(&a,&e)==LIE_OK);
    check(cudaStreamSynchronize(stream)==cudaSuccess);
    check(!lie_test_qwen_multi_trace_begin(stream));
    check(lie_cuda_sampling_enqueue(&a,&e)==LIE_OK);
    lie_test_multi_trace t;char error[256]={0};int r=lie_test_qwen_multi_trace_end(stream,&t,error);
    if(r)fprintf(stderr,"Runtime trace: %d/%s\n",r,error);
    check(!r && t.count>0 && t.count<=64);
    lie_cuda_sampling_result result={0};
    check(cudaMemcpyAsync(&result,output,sizeof(result),cudaMemcpyDeviceToHost,stream)==cudaSuccess);
    check(cudaStreamSynchronize(stream)==cudaSuccess && result.token==7 && !result.status);
    check(fputs("{\"scope\":\"Synthetic eager native runtime launch control\",\"nodes\":[",stdout)!=EOF);
    for(unsigned i=0;i<t.count;++i) {
        const lie_test_multi_node *n=&t.nodes[i];
        check(n->kind==0 && n->name[0] && !strchr(n->name,'"') && !strchr(n->name,'\\'));
        check(printf("%s{\"name\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u]}",
              i?",":"",n->name,n->grid_x,n->grid_y,n->grid_z,n->block_x,n->block_y,n->block_z)>0);
    }
    check(cudaFree(output)==cudaSuccess && cudaFree(scratch)==cudaSuccess && cudaFree(logits)==cudaSuccess);
    check(cudaStreamDestroy(stream)==cudaSuccess);
    check(fputs("],\"token\":7,\"status\":0,\"cuda_graph_replay\":false,\"stream_reassigned\":false,\"timings_usable\":false,\"exit_code\":0}\n",stdout)!=EOF);
    return 0;
}
