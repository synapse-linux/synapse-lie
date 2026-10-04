/* SPDX-License-Identifier: MIT */
/* Actual private five-mode outputs against unchanged-original frozen bytes.
 * Diagnostic completion/copies only; no production or CPU model forward. */
#include "lie/cuda_hc_write_norm.h"
#include "lie/cuda_hc_check_rng.h"
#include <cuda_runtime_api.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

static const char *frozen,*output;
static unsigned draws,comparisons,fields,unequal;
static lie_error error;
static void check(int ok) { if(!ok) { fprintf(stderr,"Write/norm qualification failed: %s\n",error.message);exit(125); } }
static void snapshot(lie_cuda_span span,uint64_t bytes,void *stream,const char *name,const char *reference) {
    check(bytes && bytes<=span.bytes && bytes<=SIZE_MAX);
    unsigned char *host=malloc((size_t)bytes),*expected=malloc((size_t)bytes);check(host && expected);
    check(cudaMemcpyAsync(host,span.data,(size_t)bytes,cudaMemcpyDeviceToHost,(cudaStream_t)stream)==cudaSuccess);
    check(cudaStreamSynchronize((cudaStream_t)stream)==cudaSuccess);
    char path[4096];int n=snprintf(path,sizeof(path),"%s/%s.bin",output,name);check(n>0 && (size_t)n<sizeof(path));
    FILE *f=fopen(path,"wbx");check(f && fwrite(host,1,(size_t)bytes,f)==bytes && !fclose(f));
    n=snprintf(path,sizeof(path),"%s/%s.bin",frozen,reference);check(n>0 && (size_t)n<sizeof(path));
    struct stat st;check(!stat(path,&st) && st.st_size>=0 && (uint64_t)st.st_size==bytes);
    f=fopen(path,"rb");check(f && fread(expected,1,(size_t)bytes,f)==bytes && fgetc(f)==EOF && !ferror(f) && !fclose(f));
    uint64_t first=0;while(first<bytes && host[first]==expected[first])++first;
    unsigned exact=first==bytes;++fields;unequal+=!exact;
    printf("{\"event\":\"field\",\"name\":\"%s\",\"reference\":\"%s\",\"bytes\":%" PRIu64 ",\"exact\":%s,\"first_mismatch\":%" PRIu64 "}\n",name,reference,bytes,exact?"true":"false",first);fflush(stdout);
    free(host);free(expected);
}
lie_status __real_lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *,lie_error *);
lie_status __wrap_lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *a,lie_error *e) {
    lie_status s=__real_lie_cuda_hc_check_rng_enqueue(a,e);if(s!=LIE_OK)return s;
    const char *names[]={"source","scale","inject","branch","partial","y","wts"};
    unsigned i=draws++;check(i<7 && a->seed==1927);
    lie_cuda_hc_check_rng_plan p;check(lie_cuda_hc_check_rng_layout(a,&p,e)==LIE_OK);
    char name[64];int n=snprintf(name,sizeof(name),"input-%s",names[i]);check(n>0 && (size_t)n<sizeof(name));
    snapshot(a->output,p.output_bytes,a->stream,name,name);return s;
}
lie_status __real_lie_cuda_hc_compare_bytes(const lie_cuda_span [3],const lie_cuda_span [3],const uint64_t [3],lie_cuda_span,void *,lie_error *);
lie_status __wrap_lie_cuda_hc_compare_bytes(const lie_cuda_span expected[3],const lie_cuda_span actual[3],const uint64_t bytes[3],lie_cuda_span flag,void *stream,lie_error *e) {
    check(comparisons<10);unsigned mode=comparisons/2,sums=comparisons%2;++comparisons;
    const char *names[]={sums?"sums":"h","pss","normed"};
    for(unsigned i=0;i<3;++i)if(bytes[i]) {
        char name[128],reference[128];int n=snprintf(reference,sizeof(reference),"mode-%u-original-%s",mode,names[i]);check(n>0 && (size_t)n<sizeof(reference));
        n=snprintf(name,sizeof(name),"mode-%u-released-%s",mode,names[i]);check(n>0 && (size_t)n<sizeof(name));
        snapshot(expected[i],bytes[i],stream,name,reference);
        n=snprintf(name,sizeof(name),"mode-%u-fused-%s",mode,names[i]);check(n>0 && (size_t)n<sizeof(name));
        snapshot(actual[i],bytes[i],stream,name,reference);
    }
    return __real_lie_cuda_hc_compare_bytes(expected,actual,bytes,flag,stream,e);
}
static void guards(cudaStream_t stream,unsigned rows,unsigned mode) {
    lie_cuda_hc_write_norm_args a={.abi_version=1,.struct_bytes=sizeof(a),.epsilon=1e-6f};
    a.writeback=(lie_cuda_hc_writeback_args){.abi_version=1,.struct_bytes=sizeof(a.writeback),.rows=rows,.dims=2560,.streams=4,
        .mode=mode,.slots=mode==2?9:0,.parts=mode>=3?3:0,.stream=stream};
    lie_cuda_hc_write_norm_sizes z;check(lie_cuda_hc_write_norm_layout(&a,&z,&error)==LIE_OK);
    lie_cuda_span *loans[]={&a.writeback.h,&a.writeback.hout,&a.writeback.pss,&a.writeback.branch,&a.writeback.inject,
        &a.writeback.y,&a.writeback.weights,&a.scale,&a.normed,&a.sums};
    const uint64_t lengths[]={z.writeback.h,z.writeback.h,z.writeback.pss,z.writeback.branch,z.writeback.inject,
        z.writeback.y,z.writeback.weights,z.scale,z.normed,z.sums};
    for(unsigned i=0;i<10;++i)if(lengths[i]) { loans[i]->bytes=lengths[i];check(cudaMalloc(&loans[i]->data,(size_t)lengths[i])==cudaSuccess); }
    lie_cuda_span flag={NULL,4};check(cudaMalloc(&flag.data,4)==cudaSuccess);
    const unsigned outputs[]={1,2,8,9};const uint32_t values[]={1,8,UINT32_C(0x80000000)};
    unsigned char *host=malloc((size_t)z.normed);check(host!=NULL);
    for(unsigned released=0;released<2;++released)for(unsigned v=0;v<3;++v) {
        check(cudaMemcpyAsync(flag.data,&values[v],4,cudaMemcpyHostToDevice,stream)==cudaSuccess);
        for(unsigned i=0;i<4;++i)check(cudaMemsetAsync(loans[outputs[i]]->data,0x5a,(size_t)lengths[outputs[i]],stream)==cudaSuccess);
        lie_status s=released?lie_cuda_hc_write_norm_released_guard_enqueue(&a,flag,&error):lie_cuda_hc_write_norm_guard_enqueue(&a,flag,&error);
        check(s==LIE_OK && cudaStreamSynchronize(stream)==cudaSuccess);
        for(unsigned i=0;i<4;++i) {
            uint64_t n=lengths[outputs[i]];check(cudaMemcpy(host,loans[outputs[i]]->data,(size_t)n,cudaMemcpyDeviceToHost)==cudaSuccess);
            for(uint64_t j=0;j<n;++j)check(host[j]==0x5a);
        }
        uint32_t observed=0;check(cudaMemcpy(&observed,flag.data,4,cudaMemcpyDeviceToHost)==cudaSuccess && observed==values[v]);
        printf("{\"event\":\"guard\",\"rows\":%u,\"mode\":%u,\"released\":%u,\"value\":%u,\"outputs_untouched\":4,\"operands_uninitialized\":true,\"guard_preserved\":true}\n",rows,mode,released,values[v]);fflush(stdout);
    }
    for(unsigned i=0;i<10;++i)if(loans[i]->data)check(cudaFree(loans[i]->data)==cudaSuccess);
    check(cudaFree(flag.data)==cudaSuccess);free(host);
}
int main(int argc,char **argv) {
    if(argc!=3)return 2;
    frozen=argv[1];output=argv[2];int device,major,minor,sms,threads;
    check(cudaGetDevice(&device)==cudaSuccess);
#define ATTRIBUTE(out,kind) check(cudaDeviceGetAttribute(&(out),(kind),device)==cudaSuccess)
    ATTRIBUTE(major,cudaDevAttrComputeCapabilityMajor);ATTRIBUTE(minor,cudaDevAttrComputeCapabilityMinor);
    ATTRIBUTE(sms,cudaDevAttrMultiProcessorCount);ATTRIBUTE(threads,cudaDevAttrMaxThreadsPerMultiProcessor);
#undef ATTRIBUTE
    check(major==12 && minor==1 && sms==48 && threads==1536);
    cudaStream_t stream=NULL;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    lie_cuda_span scratch={NULL,lie_cuda_hc_write_norm_scratch_bytes()};check(cudaMalloc(&scratch.data,(size_t)scratch.bytes)==cudaSuccess);
    lie_cuda_hc_write_norm_qualification q={0};
    check(lie_cuda_hc_write_norm_prepare(device,major,minor,(uint32_t)sms,(uint32_t)threads,stream,scratch,&q,&error)==LIE_OK);
    printf("{\"event\":\"qualification\",\"passed\":%u,\"checked\":%u,\"cached\":%u,\"mismatch\":%u,\"backend_failed\":%u,\"fields\":%u,\"unequal\":%u}\n",q.passed,q.checked,q.cached,q.mismatch,q.backend_failed,fields,unequal);fflush(stdout);
    check(q.passed && q.checked && !q.cached && !q.mismatch && !q.backend_failed && draws==7 && comparisons==10 && fields==47 && !unequal);
    check(lie_cuda_hc_write_norm_prepare(device,major,minor,(uint32_t)sms,(uint32_t)threads,stream,scratch,&q,&error)==LIE_OK);
    check(q.passed && q.cached && draws==7 && comparisons==10);
    for(unsigned rows=512;rows<=2048;rows+=1536)for(unsigned mode=0;mode<5;++mode)guards(stream,rows,mode);
    check(cudaStreamSynchronize(stream)==cudaSuccess);check(cudaFree(scratch.data)==cudaSuccess);check(cudaStreamDestroy(stream)==cudaSuccess);
    puts("{\"event\":\"complete\",\"exit_code\":0,\"fields_exact\":47,\"private_draws\":7,\"comparison_rounds\":10,\"guard_cases\":60,\"device_decision_cached\":true}");return 0;
}
