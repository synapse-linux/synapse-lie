/* SPDX-License-Identifier: MIT */
/* GPU numerical qualification only. Raw fixture I/O and admission allocations
 * belong to this check executable, not to the engine's inference path. */
#include "lie/cuda_reduce.h"
#include "lie/cuda_topk.h"
#include <cuda_runtime_api.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static void *loans[10];
static uint32_t nloans;
static int cuda_ok(cudaError_t code) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"CUDA failure: %s\n",cudaGetErrorString(code));return 0;
}
static int number(const char *text,uint32_t *value) {
    if(!*text || *text<'0' || *text>'9')return 0;
    char *end=NULL;errno=0;unsigned long result=strtoul(text,&end,10);
    if(errno || *end || result>UINT32_MAX)return 0;
    *value=(uint32_t)result;return 1;
}
static int allocate(lie_cuda_span *out,uint64_t bytes) {
    if(!bytes) {*out=(lie_cuda_span){0};return 1;}
    if(nloans==10 || bytes>SIZE_MAX)return 0;
    void *p=NULL;if(!cuda_ok(cudaMalloc(&p,(size_t)bytes)))return 0;
    loans[nloans++]=p;*out=(lie_cuda_span){p,bytes};return 1;
}
static int output(const char *prefix,const char *name,lie_cuda_span span) {
    if(!span.bytes)return 1;
    char path[4096];int n=snprintf(path,sizeof(path),"%s.%s",prefix,name);
    if(n<0 || (size_t)n>=sizeof(path))return 0;
    void *host=malloc((size_t)span.bytes);if(!host)return 0;
    int ok=cuda_ok(cudaMemcpy(host,span.data,(size_t)span.bytes,cudaMemcpyDeviceToHost));
    FILE *file=ok?fopen(path,"wbx"):NULL;
    if(!file)ok=0;
    if(file) {ok=fwrite(host,1,(size_t)span.bytes,file)==span.bytes;if(fclose(file))ok=0;}
    free(host);return ok;
}
int main(int argc,char **argv) {
    uint32_t family,rows,columns,k,largest,sorted,guard;
    if(argc!=10 || !number(argv[1],&family) || !number(argv[2],&rows) ||
       !number(argv[3],&columns) || !number(argv[4],&k) ||
       !number(argv[5],&largest) || !number(argv[6],&sorted) || !number(argv[7],&guard) ||
       family>5 || !rows || rows>65535 || !columns || largest>1 || sorted>1 || guard>1) {
        fputs("Usage: check-cuda-sampling FAMILY ROWS COLUMNS K LARGEST SORTED GUARD INPUT OUTPUT_PREFIX\n",stderr);return 2;
    }
    int code=3;cudaStream_t stream=NULL;void *host=NULL;
    lie_error error={0};lie_status status=LIE_INVALID;
    lie_cuda_span input={0},values={0},indices={0},lse={0},scratch={0},scan={0},fault={0};
    lie_cuda_reduce_sizes typed={0};lie_cuda_row_reduce_sizes row={0};lie_cuda_topk_sizes topk={0};
    lie_cuda_topk_scan_plan scan_plan={0};
    int sm,threads,registers,blocks;
    if(!cuda_ok(cudaSetDevice(0)) || !cuda_ok(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0)) ||
       !cuda_ok(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,0)) ||
       !cuda_ok(cudaDeviceGetAttribute(&registers,cudaDevAttrMaxRegistersPerMultiprocessor,0)) ||
       !cuda_ok(cudaDeviceGetAttribute(&blocks,cudaDevAttrMaxBlocksPerMultiprocessor,0)))goto done;
    lie_cuda_row_reduce_device reduction_device={(uint32_t)sm,(uint32_t)threads};
    lie_cuda_topk_device selection_device={(uint32_t)sm,(uint32_t)registers,(uint32_t)blocks};
    uint64_t input_bytes,value_bytes,index_bytes,lse_bytes=0,scratch_bytes;
    if(family<3) {
        status=lie_cuda_reduce_plan(family,rows,columns,&reduction_device,&typed,&error);
        input_bytes=typed.input_bytes;value_bytes=typed.values_bytes;index_bytes=typed.indices_bytes;scratch_bytes=typed.scratch_bytes;
    } else if(family==3) {
        status=lie_cuda_row_reduce_plan(rows,columns,&reduction_device,&row,&error);
        input_bytes=row.input_bytes;value_bytes=row.max_bytes;index_bytes=row.index_bytes;lse_bytes=row.lse_bytes;scratch_bytes=row.scratch_bytes;
    } else {
        status=family==4?lie_cuda_topk_plan(rows,columns,k,largest,&selection_device,&topk,&error):
            lie_cuda_topk_f64_plan(rows,columns,k,largest,&selection_device,&topk,&error);
        input_bytes=topk.input_bytes;value_bytes=topk.values_bytes;index_bytes=topk.indices_bytes;scratch_bytes=topk.scratch_bytes;
    }
    if(status!=LIE_OK)goto model_error;
    if(input_bytes>128u*1024u*1024u || value_bytes>128u*1024u*1024u)goto done;
    FILE *file=fopen(argv[8],"rb");if(!file)goto done;
    struct stat file_stat;
    if(fstat(fileno(file),&file_stat) || !S_ISREG(file_stat.st_mode) ||
       file_stat.st_size<0 || (uint64_t)file_stat.st_size!=input_bytes) {fclose(file);goto done;}
    host=malloc((size_t)input_bytes);if(!host) {fclose(file);goto done;}
    int read_ok=fread(host,1,(size_t)input_bytes,file)==input_bytes;if(fclose(file))read_ok=0;
    if(!read_ok || !cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)) ||
       !allocate(&input,input_bytes) || !allocate(&values,value_bytes) || !allocate(&indices,index_bytes) ||
       !allocate(&lse,lse_bytes) || !allocate(&scratch,scratch_bytes) || !allocate(&fault,4))goto done;
    if(family>=4) {
        status=lie_cuda_topk_scan_prepare(&topk,stream,&scan_plan,&error);
        if(status!=LIE_OK)goto model_error;
        if(topk.multiblock && !allocate(&scan,scan_plan.bytes?scan_plan.bytes:1))goto done;
    }
    if(!cuda_ok(cudaMemcpyAsync(input.data,host,(size_t)input_bytes,cudaMemcpyHostToDevice,stream)) ||
       !cuda_ok(cudaMemcpyAsync(fault.data,&guard,4,cudaMemcpyHostToDevice,stream)))goto done;
    lie_cuda_span result_spans[]={values,indices,lse};
    for(uint32_t i=0;i<3;++i)if(result_spans[i].bytes &&
       !cuda_ok(cudaMemsetAsync(result_spans[i].data,0xa5,(size_t)result_spans[i].bytes,stream)))goto done;
    if(family<3) {
        lie_cuda_reduce_args a={.abi_version=1,.struct_bytes=sizeof(a),.op=family,.rows=rows,.columns=columns,
            .device=reduction_device,.stream=stream,.input=input,.values=values,.indices=indices,.scratch=scratch,.guard=fault};
        status=lie_cuda_reduce_enqueue(&a,&error);
    } else if(family==3) {
        lie_cuda_row_reduce_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.columns=columns,
            .device=reduction_device,.stream=stream,.input=input,.scratch=scratch,.maximum=values,
            .first_index=indices,.logsumexp=lse,.guard=fault};
        status=lie_cuda_row_reduce_enqueue(&a,&error);
    } else {
        lie_cuda_topk_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.columns=columns,.k=k,.largest=largest,
            .device=selection_device,.stream=stream,.input=input,.values=values,.indices=indices,.scratch=scratch,
            .scan_scratch=scan,.guard=fault,.scan=scan_plan};
        if(family==4)status=sorted?lie_cuda_topk_sorted_enqueue(&a,&error):lie_cuda_topk_enqueue(&a,&error);
        else status=sorted?lie_cuda_topk_f64_sorted_enqueue(&a,&error):lie_cuda_topk_f64_enqueue(&a,&error);
    }
    if(status!=LIE_OK)goto model_error;
    if(!cuda_ok(cudaStreamSynchronize(stream)) || !output(argv[9],"values",values) ||
       !output(argv[9],"indices",indices) || !output(argv[9],"lse",lse) || !output(argv[9],"guard",fault))goto done;
    printf("{\"family\":%u,\"rows\":%u,\"columns\":%u,\"k\":%u,\"sm\":%d,\"threads_per_sm\":%d,\"registers_per_sm\":%d,\"blocks_per_sm\":%d,\"multiblock\":%u,\"ctas_per_output\":%u,\"cub_version\":%u,\"scan_bytes\":%llu,\"guard\":%u,\"gpu_arithmetic\":%s,\"model_forward\":false}\n",
        family,rows,columns,k,sm,threads,registers,blocks,topk.multiblock,typed.config.ctas_per_output,
        scan_plan.cub_version,(unsigned long long)scan_plan.bytes,guard,guard?"false":"true");
    code=0;goto done;
model_error:
    fprintf(stderr,"Numerical component failure: status=%d %s\n",(int)status,error.message);
done:
    if(stream && !cuda_ok(cudaStreamSynchronize(stream)))code=3;
    for(uint32_t i=nloans;i>0;--i)if(!cuda_ok(cudaFree(loans[i-1])))code=3;
    if(stream && !cuda_ok(cudaStreamDestroy(stream)))code=3;
    free(host);return code;
}
