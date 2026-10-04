/* SPDX-License-Identifier: MIT */
/* Read-only original-weight diagnostic for the last row of each of the
 * twelve 128K prompt attention layers. Never linked into production. */
#include "lie/cuda_qsa_score.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned calls,score_captures,select_captures;
static unsigned selected;
static void check(int ok) { if(!ok) { fputs("QSA capture contract failed\n",stderr);exit(90); } }
static void snapshot(const char *field,unsigned layer,const void *device,size_t bytes,void *stream) {
    const char *root=getenv("LIE_QSA_CAPTURE_DIR");check(root && bytes);
    void *host=malloc(bytes);check(host!=NULL);
    check(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess);
    char name[1024];int n=snprintf(name,sizeof(name),"%s/layer-%02u-%s.bin",root,layer,field);
    check(n>0 && (size_t)n<sizeof(name));FILE *f=fopen(name,"wb");check(f!=NULL);
    check(fwrite(host,1,bytes,f)==bytes);check(fclose(f)==0);free(host);
}
static unsigned position(const void *device,void *stream) {
    unsigned p;check(cudaMemcpyAsync(&p,device,4,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess);return p;
}
lie_status __real_lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span g,lie_error *e) {
    unsigned call=calls++;selected=call/96==63 && call%8==7;
    lie_status st=__real_lie_cuda_qsa_score_guarded_enqueue(a,g,e);
    if(st!=LIE_OK || !selected)return st;
    unsigned layer=(call%96)/8,stride=(a->capacity+3)/4,p=position(a->position.data,a->stream);
    check(a->rows==256 && p==130816 && a->capacity==262144 && a->budget==2048 && layer==score_captures);
    snapshot("query",layer,(const char*)a->queries.data+(size_t)255*1024,1024,a->stream);
    snapshot("pooled",layer,a->pooled.data,(size_t)32768*128*2,a->stream);
    snapshot("scores",layer,(const char*)a->scores.data+(size_t)255*stride*4,32768*4,a->stream);
    snapshot("pool-status",layer,a->pool_status.data,4,a->stream);
    snapshot("row-status",layer,(const char*)a->row_status.data+255*4,4,a->stream);
    score_captures++;return st;
}
lie_status __real_lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *,lie_cuda_span,lie_cuda_span,lie_error *);
lie_status __wrap_lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span g,lie_cuda_span row,lie_error *e) {
    lie_status st=__real_lie_cuda_qsa_select_guarded_enqueue(a,g,row,e);
    if(st!=LIE_OK || !selected)return st;
    unsigned layer=select_captures;check(score_captures==layer+1 && a->rows==256);
    unsigned *host=malloc(4);check(host!=NULL);
    check(cudaMemcpyAsync(host,(const char*)a->counts.data+255*4,4,cudaMemcpyDeviceToHost,(cudaStream_t)a->stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)a->stream)==cudaSuccess);check(*host==2048);free(host);
    snapshot("ids",layer,(const char*)a->ids.data+(size_t)255*2052*4,2048*4,a->stream);
    snapshot("count",layer,(const char*)a->counts.data+255*4,4,a->stream);
    snapshot("sparse",layer,(const char*)a->sparse.data+255*4,4,a->stream);
    snapshot("select-status",layer,(const char*)a->status.data+255*4,4,a->stream);
    select_captures++;return st;
}
static void finish(void) {
    check(calls==6144 && score_captures==12 && select_captures==12);
    printf("{\"event\":\"qsa-capture-complete\",\"calls\":%u,\"layers\":%u}\n",calls,score_captures);
}
__attribute__((constructor)) static void start(void) { check(atexit(finish)==0); }
