/* SPDX-License-Identifier: MIT */
/* Private CUDA graph witness: own captured graphs, borrowed owner stream.
 * Actual node order/geometry and two replays; diagnostic waits exclude timing. */
#include "cuda_attn_multi_diag.h"
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <stdio.h>
#include <string.h>

int lie_test_multi_capture_begin(void *stream) {
    cudaError_t r=cudaStreamSynchronize((cudaStream_t)stream);
    return r==cudaSuccess?(int)cudaStreamBeginCapture((cudaStream_t)stream,cudaStreamCaptureModeThreadLocal):(int)r;
}
int lie_test_multi_capture_end(void *stream,lie_test_multi_trace *out,char *error) {
    cudaGraph_t graph=NULL;cudaGraphExec_t exec=NULL;cudaError_t cr=cudaStreamEndCapture((cudaStream_t)stream,&graph);
    int result=0;
    if(cr!=cudaSuccess) { snprintf(error,256,"Capture end: %s",cudaGetErrorString(cr));return (int)cr; }
    CUgraphNode nodes[64],deps[64];unsigned used[64]={0};size_t n=64;
    CUresult dr=cuGraphGetNodes((CUgraph)graph,nodes,&n);
    if(dr!=CUDA_SUCCESS || n>64) { snprintf(error,256,"Graph node count: %d/%zu",(int)dr,n);result=125;goto end; }
    memset(out,0,sizeof(*out));out->count=(uint32_t)n;
    for(size_t at=0;at<n;++at) {
        size_t chosen=n;
        for(size_t i=0;i<n;++i)if(!used[i]) {
            size_t count=64;dr=cuGraphNodeGetDependencies(nodes[i],deps,NULL,&count);
            if(dr!=CUDA_SUCCESS || count>64) { snprintf(error,256,"Graph dependencies: %d/%zu",(int)dr,count);result=125;goto end; }
            int ready=1;
            for(size_t j=0;j<count;++j) {
                size_t parent=0;while(parent<n && nodes[parent]!=deps[j])++parent;
                if(parent==n) { snprintf(error,256,"Graph dependency outside owned graph");result=125;goto end; }
                if(!used[parent])ready=0;
            }
            if(ready) { chosen=i;break; }
        }
        if(chosen==n) { snprintf(error,256,"Graph cannot be topologically ordered");result=125;goto end; }
        used[chosen]=1;CUgraphNodeType type;
        dr=cuGraphNodeGetType(nodes[chosen],&type);
        if(dr!=CUDA_SUCCESS) { snprintf(error,256,"Graph node type: %d",(int)dr);result=125;goto end; }
        lie_test_multi_node *item=&out->nodes[at];item->kind=(uint32_t)type;
        if(type==CU_GRAPH_NODE_TYPE_KERNEL) {
            CUDA_KERNEL_NODE_PARAMS p;const char *name=NULL;
            dr=cuGraphKernelNodeGetParams(nodes[chosen],&p);
            if(dr==CUDA_SUCCESS)dr=cuFuncGetName(&name,p.func);
            if(dr!=CUDA_SUCCESS || !name || strlen(name)>=sizeof(item->name)) {
                snprintf(error,256,"Graph kernel query: %d",(int)dr);result=125;goto end;
            }
            memcpy(item->name,name,strlen(name)+1);item->grid_x=p.gridDimX;item->grid_y=p.gridDimY;item->grid_z=p.gridDimZ;
            item->block_x=p.blockDimX;item->block_y=p.blockDimY;item->block_z=p.blockDimZ;item->dynamic_shared_bytes=p.sharedMemBytes;
        }
    }
    cr=cudaGraphInstantiate(&exec,graph,0);
    for(unsigned i=0;cr==cudaSuccess && i<2;++i)cr=cudaGraphLaunch(exec,(cudaStream_t)stream);
    if(cr==cudaSuccess)cr=cudaStreamSynchronize((cudaStream_t)stream);
    if(cr!=cudaSuccess) { snprintf(error,256,"Graph replay: %s",cudaGetErrorString(cr));result=(int)cr; }
end:
    if(exec) { cr=cudaGraphExecDestroy(exec);if(!result && cr!=cudaSuccess)result=(int)cr; }
    cr=cudaGraphDestroy(graph);if(!result && cr!=cudaSuccess)result=(int)cr;
    return result;
}
