/* SPDX-License-Identifier: MIT */
#include "lie/cuda_ds4_retype_q8.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int ok(cudaError_t s){if(s==cudaSuccess)return 1;fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(s));return 0;}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    int count=0;if(cudaGetDeviceCount(&count)!=cudaSuccess||!count)return 77;
    FILE *f=fopen(argv[1],"rb");if(!f)return 2;
    uint64_t n=0;if(fread(&n,8,1,f)!=1||!n||n%32||n>16777216){fclose(f);return 2;}
    size_t in=(size_t)n*2,out=(size_t)(n/32)*34;
    unsigned char *input=malloc(in),*expected=malloc(out),*actual=malloc(out);
    if(!input||!expected||!actual){fclose(f);free(input);free(expected);free(actual);return 2;}
    int valid=fread(input,1,in,f)==in&&fread(expected,1,out,f)==out&&fgetc(f)==EOF&&!ferror(f);fclose(f);
    void *source=NULL,*dest=NULL,*fault=NULL;cudaStream_t stream=NULL;int result=1;
    if(!valid||!ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking))||
       !ok(cudaMalloc(&source,in))||!ok(cudaMalloc(&dest,out))||!ok(cudaMalloc(&fault,4)))goto done;
    if(!ok(cudaMemcpyAsync(source,input,in,cudaMemcpyHostToDevice,stream))||
       !ok(cudaMemsetAsync(fault,0,4,stream)))goto done;
    lie_cuda_ds4_retype_q8_args a={.abi_version=LIE_CUDA_DS4_RETYPE_Q8_ABI,
        .struct_bytes=sizeof(a),.rows=(uint32_t)(n/32),.columns=32,.stream=stream,
        .f16={source,in},.q8={dest,out},.fault={fault,4}};
    lie_error e={0};uint32_t bad=0;
    if(lie_cuda_ds4_retype_q8_enqueue(&a,&e)!=LIE_OK){fprintf(stderr,"%s\n",e.message);goto done;}
    if(!ok(cudaMemcpyAsync(actual,dest,out,cudaMemcpyDeviceToHost,stream))||
       !ok(cudaMemcpyAsync(&bad,fault,4,cudaMemcpyDeviceToHost,stream))||
       !ok(cudaStreamSynchronize(stream))||bad)goto done;
    if(memcmp(actual,expected,out)){
        for(size_t i=0;i<out;++i)if(actual[i]!=expected[i]){fprintf(stderr,"Q8 mismatch at byte %zu: %u != %u\n",i,actual[i],expected[i]);break;}
        goto done;
    }
    for(unsigned pattern=0;pattern<2;++pattern){
        uint16_t nonfinite=pattern?0x7c00:0x7e00;
        if(!ok(cudaMemcpyAsync(source,&nonfinite,2,cudaMemcpyHostToDevice,stream))||
           !ok(cudaMemsetAsync(fault,0,4,stream)))goto done;
        if(lie_cuda_ds4_retype_q8_enqueue(&a,&e)!=LIE_OK||
           !ok(cudaMemcpyAsync(&bad,fault,4,cudaMemcpyDeviceToHost,stream))||
           !ok(cudaStreamSynchronize(stream))||bad!=1)goto done;
    }
    printf("{\"scope\":\"ds4-original-quantizer-byte-oracle\",\"elements\":%llu,\"q8_bytes\":%zu,\"exact\":true,\"nan_inf_fault\":true}\n",(unsigned long long)n,out);
    result=0;
done:
    if(stream&&!ok(cudaStreamSynchronize(stream)))result=1;
    if(source&&!ok(cudaFree(source)))result=1;
    if(dest&&!ok(cudaFree(dest)))result=1;
    if(fault&&!ok(cudaFree(fault)))result=1;
    if(stream&&!ok(cudaStreamDestroy(stream)))result=1;
    free(input);free(expected);free(actual);return result;
}
