/* SPDX-License-Identifier: MIT */
/* Actual original GPU query/pooled/score witnesses only: no model load or
 * CPU forward. Position131072 keeps the real row131071 complete-block count
 * while preventing the pool stage from touching the imported prefix. */
#include "lie/cuda_qsa_score.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while(0)
#define CUDA(x) CHECK((x)==cudaSuccess)
#define DRIVER(x) CHECK((x)==CUDA_SUCCESS)
static lie_cuda_span device(size_t n) { void *p=NULL;CUDA(cudaMalloc(&p,n));return (lie_cuda_span){p,n}; }
static void *file(const char *root,unsigned layer,const char *field,size_t n) {
    char path[1024];int z=snprintf(path,sizeof(path),"%s/layer-%02u-%s.bin",root,layer,field);CHECK(z>0 && (size_t)z<sizeof(path));
    FILE *f=fopen(path,"rb");CHECK(f);void *data=malloc(n);CHECK(data);CHECK(fread(data,1,n,f)==n && fgetc(f)==EOF && !ferror(f));CHECK(!fclose(f));return data;
}
static void exact(lie_cuda_span output,const void *expected,size_t n,cudaStream_t stream) {
    CHECK(n<=output.bytes);void *data=malloc(n);CHECK(data);CUDA(cudaMemcpyAsync(data,output.data,n,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));
    if(memcmp(data,expected,n)) { for(size_t i=0;i<n;++i)if(((unsigned char*)data)[i]!=((const unsigned char*)expected)[i]) { fprintf(stderr,"Mismatch at byte %zu\n",i);break; }CHECK(0); }free(data);
}
int main(int argc,char **argv) {
    CHECK(argc==3);cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    CUmodule module;CUfunction original;DRIVER(cuModuleLoad(&module,argv[2]));DRIVER(cuModuleGetFunction(&original,module,"_scores"));
    lie_cuda_qsa_score_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=1,.capacity=262144,.context=131073,.budget=2048,.epsilon=1e-6f,.stream=stream};
    lie_cuda_qsa_score_sizes z;lie_error error;CHECK(lie_cuda_qsa_score_layout(&a,&z,&error)==LIE_OK);
    lie_cuda_span *spans[]={&a.position,&a.keys,&a.pooled,&a.queries,&a.scale,&a.inv_freq,&a.scores,&a.pool_status,&a.row_status};
    size_t sizes[]={z.position,z.keys,z.pooled,z.queries,z.scale,z.inv_freq,z.scores,z.pool_status,z.row_status};
    for(unsigned i=0;i<9;++i)*spans[i]=device(sizes[i]);
    unsigned p=131072,zero=0,stride=65536;CUDA(cudaMemcpyAsync(a.position.data,&p,4,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream));
    lie_cuda_span reference=device(z.scores);
    lie_cuda_qsa_select_args q={.abi_version=1,.struct_bytes=sizeof(q),.rows=1,.capacity=262144,.context=131072,.budget=2048,.ratio=4,.stream=stream,.position=a.position,.scores=a.scores};
    lie_cuda_qsa_select_sizes qs;CHECK(lie_cuda_qsa_select_layout(&q,&qs,&error)==LIE_OK);
    q.ids=device(qs.ids);q.counts=device(qs.counts);q.sparse=device(qs.sparse);q.status=device(qs.status);
    for(unsigned layer=0;layer<12;++layer) {
        void *query=file(argv[1],layer,"query",1024),*pooled=file(argv[1],layer,"pooled",32768*128*2),*scores=file(argv[1],layer,"scores",32768*4);
        CUDA(cudaMemcpyAsync(a.position.data,&p,4,cudaMemcpyHostToDevice,stream));
        CUDA(cudaMemcpyAsync(a.queries.data,query,1024,cudaMemcpyHostToDevice,stream));CUDA(cudaMemcpyAsync(a.pooled.data,pooled,32768*128*2,cudaMemcpyHostToDevice,stream));
        CUDA(cudaMemsetAsync(a.scores.data,0,z.scores,stream));CUDA(cudaMemsetAsync(reference.data,0,z.scores,stream));
        CHECK(lie_cuda_qsa_score_enqueue(&a,&error)==LIE_OK);
        void *scratch=NULL;void *args[]={&a.queries.data,&a.pooled.data,&a.position.data,&reference.data,&stride,&scratch,&scratch};
        DRIVER(cuLaunchKernel(original,1,513,1,128,1,1,256,(CUstream)stream,args,NULL));
        exact(a.pool_status,&zero,4,stream);exact(a.row_status,&zero,4,stream);
        exact(a.scores,scores,32768*4,stream);exact(reference,scores,32768*4,stream);exact(a.pooled,pooled,32768*128*2,stream);
        unsigned selected_position=131071;
        CUDA(cudaMemcpyAsync(a.position.data,&selected_position,4,cudaMemcpyHostToDevice,stream));
        CHECK(lie_cuda_qsa_select_guarded_enqueue(&q,a.pool_status,a.row_status,&error)==LIE_OK);
        void *ids=file(argv[1],layer,"ids",2048*4),*count=file(argv[1],layer,"count",4),*sparse=file(argv[1],layer,"sparse",4);
        exact(q.ids,ids,2048*4,stream);exact(q.counts,count,4,stream);exact(q.sparse,sparse,4,stream);exact(q.status,&zero,4,stream);
        free(ids);free(count);free(sparse);
        printf("{\"scope\":\"original-model-equal-input-qsa\",\"layer\":%u,\"scores\":32768,\"native_matches_actual_original\":true,\"replayed_original_matches_actual_original\":true,\"pooled_input_unchanged\":true,\"selected_ids_match_actual_original\":true,\"count_sparse_match_actual_original\":true}\n",layer);fflush(stdout);
        free(query);free(pooled);free(scores);
    }
    CUDA(cudaStreamSynchronize(stream));CUDA(cudaFree(q.ids.data));CUDA(cudaFree(q.counts.data));CUDA(cudaFree(q.sparse.data));CUDA(cudaFree(q.status.data));for(unsigned i=0;i<9;++i)CUDA(cudaFree(spans[i]->data));CUDA(cudaFree(reference.data));DRIVER(cuModuleUnload(module));CUDA(cudaStreamDestroy(stream));return 0;
}
