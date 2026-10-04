/* SPDX-License-Identifier: MIT */
/* Actual original self-check inputs, isolated primitive; no CPU model forward. */
#include "lie/cuda_hc_prefill.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int read_field(const char *root,unsigned rows,const char *field,void *out,size_t n) {
    char path[4096];int length=snprintf(path,sizeof(path),"%s/rows-%u-%s.bin",root,rows,field);
    if(length<0 || (size_t)length>=sizeof(path))return 0;
    struct stat st;if(stat(path,&st) || st.st_size<0 || (uint64_t)st.st_size!=n)return 0;
    FILE *f=fopen(path,"rb");if(!f)return 0;
    int ok=fread(out,1,n,f)==n && fgetc(f)==EOF && !ferror(f);
    if(fclose(f))ok=0;
    return ok;
}
#define CU(expr) do { cudaError_t code=(expr);if(code!=cudaSuccess) { \
    fprintf(stderr,"CUDA failed: %s at line %d\n",cudaGetErrorString(code),__LINE__);goto done; } } while(0)

static int run(const char *root,unsigned rows,unsigned store) {
    int rc=125;cudaStream_t stream=NULL;void *gpu[8]={0},*unused[5]={0},*guard=NULL,*host=NULL,*expected=NULL;
    size_t maximum=0;unsigned value=0;lie_error error={{0}};
    lie_cuda_hc_prefill_upmix_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .rows=rows,.dims=2560,.streams=4,.low=320,.store_up=store};
    lie_cuda_hc_prefill_upmix_sizes sizes;
    if(lie_cuda_hc_prefill_upmix_layout(&a,&sizes,&error)!=LIE_OK)goto done;
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));a.stream=stream;
    for(unsigned i=0;i<8;++i)if(sizes.bytes[i]) {
        CU(cudaMalloc(&gpu[i],sizes.bytes[i]));a.buffers[i]=(lie_cuda_span){gpu[i],sizes.bytes[i]};
        if(sizes.bytes[i]>maximum)maximum=sizes.bytes[i];
    }
    host=malloc(maximum);expected=malloc(maximum);if(!host || !expected)goto done;
    CU(cudaMalloc(&guard,4));lie_cuda_span g={guard,4};
    CU(cudaMemsetAsync(guard,0,4,stream));
    const char *names[]={"act","tiled-words","scales","biases","normed"};
    for(unsigned i=0;i<5;++i) {
        if(!read_field(root,rows,names[i],host,sizes.bytes[i]))goto done;
        CU(cudaMemcpyAsync(gpu[i],host,sizes.bytes[i],cudaMemcpyHostToDevice,stream));
        CU(cudaStreamSynchronize(stream));
    }
    for(unsigned i=5;i<8;++i)if(sizes.bytes[i])CU(cudaMemsetAsync(gpu[i],0x5a,sizes.bytes[i],stream));
    if(lie_cuda_hc_prefill_upmix_guard_enqueue(&a,g,&error)!=LIE_OK)goto done;
    CU(cudaStreamSynchronize(stream));
    const char *outputs[]={"original-up","original-mixed","original-sums"};
    for(unsigned i=5;i<8;++i)if(sizes.bytes[i]) {
        CU(cudaMemcpy(host,gpu[i],sizes.bytes[i],cudaMemcpyDeviceToHost));
        if(!read_field(root,rows,outputs[i-5],expected,sizes.bytes[i]))goto done;
        if(memcmp(host,expected,sizes.bytes[i])) {
            size_t at=0;while(at<sizes.bytes[i] && ((unsigned char*)host)[at]==((unsigned char*)expected)[at])at++;
            fprintf(stderr,"Original bytes differ: rows=%u store_up=%u output=%u byte=%zu\n",rows,store,i,at);goto done;
        }
    }
    /* Guard must suppress reads of deliberately uninitialized fresh allocations. */
    for(unsigned i=0;i<5;++i) { CU(cudaMalloc(&unused[i],sizes.bytes[i]));a.buffers[i].data=unused[i]; }
    const unsigned guards[]={1,8,UINT32_C(0x80000000)};
    for(unsigned test=0;test<3;++test) {
        value=guards[test];CU(cudaMemcpyAsync(guard,&value,4,cudaMemcpyHostToDevice,stream));
        for(unsigned i=5;i<8;++i)if(sizes.bytes[i])CU(cudaMemsetAsync(gpu[i],0x5a,sizes.bytes[i],stream));
        if(lie_cuda_hc_prefill_upmix_guard_enqueue(&a,g,&error)!=LIE_OK)goto done;
        CU(cudaStreamSynchronize(stream));
        for(unsigned i=5;i<8;++i)if(sizes.bytes[i]) {
            CU(cudaMemcpy(host,gpu[i],sizes.bytes[i],cudaMemcpyDeviceToHost));
            memset(expected,0x5a,sizes.bytes[i]);if(memcmp(host,expected,sizes.bytes[i]))goto done;
        }
        value=0;CU(cudaMemcpy(&value,guard,4,cudaMemcpyDeviceToHost));if(value!=guards[test])goto done;
    }
    /* Used original input buffers are never modified by the successful launch. */
    for(unsigned i=0;i<5;++i) {
        CU(cudaMemcpy(host,gpu[i],sizes.bytes[i],cudaMemcpyDeviceToHost));
        if(!read_field(root,rows,names[i],expected,sizes.bytes[i]) || memcmp(host,expected,sizes.bytes[i]))goto done;
    }
    rc=0;
done:
    /* Drain before retiring every borrowed allocation, including failed enqueue. */
    if(stream && cudaStreamSynchronize(stream)!=cudaSuccess)rc=125;
    for(unsigned i=0;i<8;++i)if(gpu[i] && cudaFree(gpu[i])!=cudaSuccess)rc=125;
    for(unsigned i=0;i<5;++i)if(unused[i] && cudaFree(unused[i])!=cudaSuccess)rc=125;
    if(guard && cudaFree(guard)!=cudaSuccess)rc=125;
    if(stream && cudaStreamDestroy(stream)!=cudaSuccess)rc=125;
    free(host);free(expected);
    if(rc)fprintf(stderr,"Primitive fixture failed: rows=%u store_up=%u %s\n",rows,store,error.message);
    printf("{\"rows\":%u,\"store_up\":%u,\"guards\":3,\"exit_code\":%d}\n",rows,store,rc);
    return rc;
}
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    const unsigned rows[]={17,32,511,512,513,2048};
    for(unsigned i=0;i<6;++i)for(unsigned store=0;store<2;++store) {
        int code=run(argv[1],rows[i],store);if(code)return code;
    }
    return 0;
}
