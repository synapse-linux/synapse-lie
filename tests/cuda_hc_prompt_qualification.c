/* SPDX-License-Identifier: MIT */
/* Independent diagnostic wrappers only; no production target or CPU forward. */
#include "lie/cuda_hc_prompt.h"
#include "lie/cuda_hc_check_rng.h"
#include <cuda_runtime_api.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static const char *frozen,*output;
static unsigned draws,comparisons,fields,unequal;
static uint32_t rows;
static lie_error error;
static void check(int ok) { if(!ok) { fprintf(stderr,"HC qualification diagnostic failed: %s\n",error.message);exit(125); } }
static void snapshot(lie_cuda_span span,uint64_t bytes,void *stream,unsigned r,const char *name,const char *reference) {
    check(bytes && bytes<=span.bytes && bytes<=SIZE_MAX);
    unsigned char *host=malloc((size_t)bytes),*expected=malloc((size_t)bytes);check(host && expected);
    check(cudaMemcpyAsync(host,span.data,(size_t)bytes,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess);
    char path[4096];int n=snprintf(path,sizeof(path),"%s/rows-%u-%s.bin",output,r,name);check(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wbx");check(f && fwrite(host,1,(size_t)bytes,f)==bytes && !fclose(f));
    n=snprintf(path,sizeof(path),"%s/rows-%u-%s.bin",frozen,r,reference);check(n>0 && (size_t)n<sizeof(path));
    struct stat st;check(!stat(path,&st) && st.st_size>=0 && (uint64_t)st.st_size==bytes);
    f=fopen(path,"rb");check(f && fread(expected,1,(size_t)bytes,f)==bytes && fgetc(f)==EOF && !ferror(f) && !fclose(f));
    uint64_t first=0;while(first<bytes && host[first]==expected[first])++first;
    unsigned exact=first==bytes;++fields;unequal+=!exact;
    printf("{\"event\":\"field\",\"rows\":%u,\"name\":\"%s\",\"reference\":\"%s\",\"bytes\":%" PRIu64 ",\"exact\":%s,\"first_mismatch\":%" PRIu64 "}\n",r,name,reference,bytes,exact?"true":"false",first);fflush(stdout);
    free(host);free(expected);
}
lie_status __real_lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *,lie_error *);
lie_status __wrap_lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *a,lie_error *e) {
    lie_status s=__real_lie_cuda_hc_check_rng_enqueue(a,e);if(s!=LIE_OK)return s;
    unsigned index=draws++;check(index<7 && a->seed==2639);
    if(index>=3) {
        unsigned r=index<5?17:32;const char *name=index%2?"act":"normed";
        lie_cuda_hc_check_rng_plan p;check(lie_cuda_hc_check_rng_layout(a,&p,e)==LIE_OK);
        snapshot(a->output,p.output_bytes,a->stream,r,name,name);rows=r;
    }
    return s;
}
lie_status __real_lie_cuda_hc_check_pack_enqueue(const lie_cuda_hc_check_pack_args *,lie_error *);
lie_status __wrap_lie_cuda_hc_check_pack_enqueue(const lie_cuda_hc_check_pack_args *a,lie_error *e) {
    lie_status s=__real_lie_cuda_hc_check_pack_enqueue(a,e);if(s!=LIE_OK)return s;
    const char *names[]={"tiled-words","scales","biases"};
    for(unsigned r=17;r<=32;r+=15)for(unsigned i=0;i<3;++i)snapshot(a->buffers[3+i],i?204800:1638400,a->stream,r,names[i],names[i]);
    return s;
}
lie_status __real_lie_cuda_hc_compare_bytes(const lie_cuda_span [3],const lie_cuda_span [3],const uint64_t [3],lie_cuda_span,void *,lie_error *);
lie_status __wrap_lie_cuda_hc_compare_bytes(const lie_cuda_span expected[3],const lie_cuda_span actual[3],const uint64_t bytes[3],lie_cuda_span flag,void *stream,lie_error *e) {
    check(comparisons<4 && rows==(comparisons<2?17u:32u));unsigned store=!(comparisons%2);++comparisons;
    const char *names[]={"up","mixed","sums"};
    for(unsigned i=0;i<3;++i)if(bytes[i]) {
        char field[128],reference[64];int n=snprintf(reference,sizeof(reference),"original-%s",names[i]);check(n>0 && (size_t)n<sizeof(reference));
        n=snprintf(field,sizeof(field),"store-%u-released-%s",store,names[i]);check(n>0 && (size_t)n<sizeof(field));
        snapshot(expected[i],bytes[i],stream,rows,field,reference);
        n=snprintf(field,sizeof(field),"store-%u-fused-%s",store,names[i]);check(n>0 && (size_t)n<sizeof(field));
        snapshot(actual[i],bytes[i],stream,rows,field,reference);
    }
    return __real_lie_cuda_hc_compare_bytes(expected,actual,bytes,flag,stream,e);
}

static void guards(cudaStream_t stream,unsigned r) {
    lie_cuda_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=r,.dims=2560,.streams=4,.low=320,.has_inject=1,.prefill=1,.epsilon=1e-6f,.stream=stream};
    lie_cuda_hc_sizes z;check(lie_cuda_hc_layout(&a,&z,&error)==LIE_OK);
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(z.bytes[i]) { check(cudaMalloc(&a.buffers[i].data,(size_t)z.bytes[i])==cudaSuccess);a.buffers[i].bytes=z.bytes[i]; }
    lie_cuda_hc_prompt_profile p={.abi_version=1,.struct_bytes=sizeof(p),.upmix=1};
    lie_cuda_span *tiled[]={&p.words,&p.scales,&p.biases};
    for(unsigned i=0;i<3;++i) { tiled[i]->bytes=i?204800:1638400;check(cudaMalloc(&tiled[i]->data,(size_t)tiled[i]->bytes)==cudaSuccess); }
    lie_cuda_span flag={NULL,4};check(cudaMalloc(&flag.data,4)==cudaSuccess);
    const unsigned outputs[]={LIE_HC_NORMED,LIE_HC_NORM_SUMS,LIE_HC_DOWN,LIE_HC_ACT,LIE_HC_ACT_SUMS,LIE_HC_INJECT,LIE_HC_UP,LIE_HC_MIXED,LIE_HC_MIX_SUMS};
    const uint32_t values[]={1,8,UINT32_C(0x80000000)};
    size_t maximum=0;for(unsigned i=0;i<9;++i)if(z.bytes[outputs[i]]>maximum)maximum=(size_t)z.bytes[outputs[i]];
    unsigned char *host=malloc(maximum);check(host!=NULL);
    for(unsigned v=0;v<3;++v) {
        check(cudaMemcpyAsync(flag.data,&values[v],4,cudaMemcpyHostToDevice,stream)==cudaSuccess);
        for(unsigned i=0;i<9;++i)check(cudaMemsetAsync(a.buffers[outputs[i]].data,0x5a,(size_t)z.bytes[outputs[i]],stream)==cudaSuccess);
        check(lie_cuda_hc_prompt_guard_enqueue(&a,&p,flag,&error)==LIE_OK);
        check(cudaStreamSynchronize(stream)==cudaSuccess);
        for(unsigned i=0;i<9;++i) {
            uint64_t n=z.bytes[outputs[i]];check(cudaMemcpy(host,a.buffers[outputs[i]].data,(size_t)n,cudaMemcpyDeviceToHost)==cudaSuccess);
            for(uint64_t j=0;j<n;++j)check(host[j]==0x5a);
        }
        uint32_t observed=0;check(cudaMemcpy(&observed,flag.data,4,cudaMemcpyDeviceToHost)==cudaSuccess && observed==values[v]);
        printf("{\"event\":\"guard\",\"rows\":%u,\"value\":%u,\"outputs_untouched\":9,\"operands_uninitialized\":true,\"guard_preserved\":true}\n",r,values[v]);fflush(stdout);
    }
    check(cudaStreamSynchronize(stream)==cudaSuccess);
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(a.buffers[i].data)check(cudaFree(a.buffers[i].data)==cudaSuccess);
    for(unsigned i=0;i<3;++i)check(cudaFree(tiled[i]->data)==cudaSuccess);
    check(cudaFree(flag.data)==cudaSuccess);free(host);
}
int main(int argc,char **argv) {
    if(argc!=3)return 2;
    frozen=argv[1];output=argv[2];
    int device,major,minor,sms,threads;check(cudaGetDevice(&device)==cudaSuccess);
#define ATTRIBUTE(out,kind) check(cudaDeviceGetAttribute(&(out),(kind),device)==cudaSuccess)
    ATTRIBUTE(major,cudaDevAttrComputeCapabilityMajor);ATTRIBUTE(minor,cudaDevAttrComputeCapabilityMinor);
    ATTRIBUTE(sms,cudaDevAttrMultiProcessorCount);ATTRIBUTE(threads,cudaDevAttrMaxThreadsPerMultiProcessor);
#undef ATTRIBUTE
    check(major==12 && minor==1 && sms==48 && threads==1536);
    cudaStream_t stream=NULL;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    lie_cuda_span scratch={NULL,lie_cuda_hc_upmix_scratch_bytes()};check(cudaMalloc(&scratch.data,(size_t)scratch.bytes)==cudaSuccess);
    lie_cuda_hc_upmix_qualification q={0};
    check(lie_cuda_hc_upmix_prepare(device,major,minor,(uint32_t)sms,(uint32_t)threads,stream,scratch,&q,&error)==LIE_OK);
    printf("{\"event\":\"qualification\",\"passed\":%u,\"checked\":%u,\"cached\":%u,\"mismatch\":%u,\"backend_failed\":%u,\"fields\":%u,\"unequal\":%u}\n",q.passed,q.checked,q.cached,q.mismatch,q.backend_failed,fields,unequal);fflush(stdout);
    check(q.passed && q.checked && !q.cached && !q.mismatch && !q.backend_failed && draws==7 && comparisons==4 && fields==30 && !unequal);
    check(lie_cuda_hc_upmix_prepare(device,major,minor,(uint32_t)sms,(uint32_t)threads,stream,scratch,&q,&error)==LIE_OK);
    check(q.passed && q.cached && draws==7 && comparisons==4);
    guards(stream,512);guards(stream,2048);
    check(cudaStreamSynchronize(stream)==cudaSuccess);check(cudaFree(scratch.data)==cudaSuccess);check(cudaStreamDestroy(stream)==cudaSuccess);
    puts("{\"event\":\"complete\",\"exit_code\":0,\"fields_exact\":30,\"private_draws\":7,\"comparison_rounds\":4,\"guard_cases\":6,\"device_decision_cached\":true}");return 0;
}
