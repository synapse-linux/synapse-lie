/* SPDX-License-Identifier: MIT */
/* Byte-exact GPU replay of captured original logits, weights and picks. */
#include "cuda_moe_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static void check(int ok) { if(!ok) { fputs("Router equal-input replay failed\n",stderr);exit(90); } }
static void *read_field(const char *root,const char *field,size_t bytes) {
    char path[1024];int n=snprintf(path,sizeof(path),"%s/moe-083-%s.bin",root,field);
    check(n>0 && (size_t)n<sizeof(path));FILE *f=fopen(path,"rb");check(f!=NULL);
    void *p=malloc(bytes);check(p!=NULL);check(fread(p,1,bytes,f)==bytes && fgetc(f)==EOF && fclose(f)==0);return p;
}
int main(int argc,char **argv) {
    check(argc==2);const size_t lb=2048u*513u*4u,wb=2048u*11u*4u;
    void *logits=read_field(argv[1],"logits",lb),*weights=read_field(argv[1],"weights",wb),*picks=read_field(argv[1],"picks",wb);
    void *actual=malloc(wb);check(actual!=NULL);check(cudaSetDevice(0)==cudaSuccess);
    cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    void *dl=NULL,*dw=NULL,*dp=NULL;check(cudaMalloc(&dl,lb)==cudaSuccess && cudaMalloc(&dw,wb)==cudaSuccess && cudaMalloc(&dp,wb)==cudaSuccess);
    check(cudaMemcpyAsync(dl,logits,lb,cudaMemcpyHostToDevice,stream)==cudaSuccess);
    lie_cuda_moe_args a={.plan={.rows=2048,.experts=513,.slots=11,.stream=stream},.logits={dl,lb},.weights={dw,wb}};
    a.plan.picks=(lie_cuda_span){dp,wb};lie_error e={0};
    check(lie_cuda_moe_select(&a,&e)==LIE_OK);
    check(cudaMemcpyAsync(actual,dw,wb,cudaMemcpyDeviceToHost,stream)==cudaSuccess && cudaStreamSynchronize(stream)==cudaSuccess);
    check(memcmp(actual,weights,wb)==0);
    check(cudaMemcpyAsync(actual,dp,wb,cudaMemcpyDeviceToHost,stream)==cudaSuccess && cudaStreamSynchronize(stream)==cudaSuccess);
    check(memcmp(actual,picks,wb)==0);
    check(cudaFree(dp)==cudaSuccess && cudaFree(dw)==cudaSuccess && cudaFree(dl)==cudaSuccess && cudaStreamDestroy(stream)==cudaSuccess);
    free(actual);free(picks);free(weights);free(logits);
    puts("{\"exit_code\":0,\"rows\":2048,\"weights_compared\":22528,\"picks_compared\":22528,\"weights_exact\":true,\"picks_exact\":true,\"scope\":\"Actual-input GPU selection, no model forward or performance acceptance\"}");return 0;
}
