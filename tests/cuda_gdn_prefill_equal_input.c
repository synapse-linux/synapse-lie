/* SPDX-License-Identifier: MIT */
/* Complete selected front/prefill/back comparison to unchanged-original GPU
 * witnesses. No CPU numerical oracle, model or throughput measurement. */
#include "lie/cuda_gdn.h"
#include <cuda_runtime_api.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { void *host,*expected;size_t bytes; } field;
static int cuda_ok(cudaError_t code,unsigned line) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"CUDA failed at line%u: %s\n",line,cudaGetErrorString(code));return 0;
}
#define CU(expr) do { if(!cuda_ok((expr),__LINE__))goto done; } while(0)
static uint64_t le(const unsigned char *p,unsigned n) {
    uint64_t out=0;for(unsigned i=0;i<n;++i)out|=(uint64_t)p[i]<<(8*i);return out;
}
static int path_for(char *out,size_t cap,const char *root,unsigned index,const char *suffix) {
    int n=snprintf(out,cap,"%s/case-%03u%s",root,index,suffix);return n>=0 && (size_t)n<cap;
}
static int read_case(const char *root,unsigned index,lie_cuda_gdn_args *a,field fields[17],lie_error *e) {
    char path[4096];unsigned char header[32],word[8];
    if(!path_for(path,sizeof(path),root,index,".bin"))return 0;
    FILE *in=fopen(path,"rb");if(!in)return 0;int ok=0;
    if(fread(header,1,32,in)!=32 || memcmp(header,"LIEGPF1\0",8) || le(header+8,4)!=1)goto done;
    a->rows=(uint32_t)le(header+12,4);a->nk=(uint32_t)le(header+16,4);a->nv=(uint32_t)le(header+20,4);
    uint32_t bits=(uint32_t)le(header+24,4);memcpy(&a->epsilon,&bits,4);
    if(a->rows>2048 || a->launch.sms!=le(header+28,4))goto done;
    lie_cuda_gdn_sizes sizes;
    if(lie_cuda_gdn_layout(a,&sizes,e)!=LIE_OK)goto done;
    for(unsigned i=0;i<17;++i) {
        if(fread(word,1,8,in)!=8 || le(word,8)!=sizes.bytes[i])goto done;
        size_t n=(size_t)sizes.bytes[i];fields[i].bytes=n;
        fields[i].host=malloc(n);if(!fields[i].host || fread(fields[i].host,1,n,in)!=n)goto done;
        if(i>=7) {
            fields[i].expected=malloc(n);if(!fields[i].expected || fread(fields[i].expected,1,n,in)!=n)goto done;
        } else fields[i].expected=fields[i].host;
    }
    ok=fgetc(in)==EOF && !ferror(in);
done:
    if(fclose(in))ok=0;
    return ok;
}
static int compare(lie_cuda_span gpu,const void *expected,FILE *out,uint64_t *fields,uint64_t *bytes) {
    void *actual=malloc((size_t)gpu.bytes);if(!actual)return 0;
    int ok=cuda_ok(cudaMemcpy(actual,gpu.data,(size_t)gpu.bytes,cudaMemcpyDeviceToHost),__LINE__);
    if(ok && memcmp(actual,expected,(size_t)gpu.bytes)) {
        size_t at=0;unsigned char *x=actual;const unsigned char *y=expected;
        while(at<gpu.bytes && x[at]==y[at])++at;
        fprintf(stderr,"Prefill byte mismatch at%zu of%" PRIu64 "\n",at,gpu.bytes);ok=0;
    }
    if(ok && out && fwrite(actual,1,(size_t)gpu.bytes,out)!=gpu.bytes)ok=0;
    if(ok){++*fields;*bytes+=gpu.bytes;}free(actual);return ok;
}
static int reset(lie_cuda_gdn_args *a,field fields[17],void *guard,unsigned failed,lie_error *e) {
    for(unsigned i=0;i<17;++i)CU(cudaMemcpyAsync(a->buffers[i].data,fields[i].host,fields[i].bytes,cudaMemcpyHostToDevice,a->stream));
    CU(cudaMemsetAsync(guard,failed?1:0,4,a->stream));CU(cudaStreamSynchronize(a->stream));
    lie_cuda_gdn_sizes sizes;return lie_cuda_gdn_validate(a,&sizes,e)==LIE_OK;
done:return 0;
}
int main(int argc,char **argv) {
    if(argc<2 || argc>3)return 2;
    unsigned corrupt=argc==3 && !strcmp(argv[2],"--corrupt-expected");
    const char *destination=argc==3 && !corrupt?argv[2]:NULL;
    int rc=125;unsigned completed=0;uint64_t passes=0,fields_exact=0,bytes=0;
    cudaStream_t stream=NULL;cudaGraph_t graph=NULL;cudaGraphExec_t exec=NULL;
    void *guard=NULL,*unused[7]={0},*primary[17]={0};
    lie_cuda_gdn_args a={.abi_version=1,.struct_bytes=sizeof(a),.mode=LIE_GDN_PREFILL};
    field fields[17]={0};lie_error error={{0}};FILE *output=NULL;
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));a.stream=stream;
    if(lie_cuda_gdn_prepare(&a.launch,&error)!=LIE_OK)goto done;
    CU(cudaMalloc(&guard,4));
    for(unsigned index=0;index<24;++index) {
        if(!read_case(argv[1],index,&a,fields,&error))goto done;
        for(unsigned i=0;i<17;++i) {
            CU(cudaMalloc(&primary[i],fields[i].bytes));
            a.buffers[i]=(lie_cuda_span){primary[i],fields[i].bytes};
        }
        if(corrupt)((unsigned char*)fields[7].expected)[0]^=1;
        for(unsigned mode=0;mode<7;++mode) {
            unsigned guarded=mode==1 || mode==2 || mode==3 || mode==5 || mode==6;
            unsigned suppressed=mode==2 || mode==3 || mode==6;
            if(!reset(&a,fields,guard,suppressed,&error))goto done;
            void *original[7]={0};
            if(mode==3)for(unsigned i=0;i<7;++i) {
                original[i]=a.buffers[i].data;CU(cudaMalloc(&unused[i],fields[i].bytes));a.buffers[i].data=unused[i];
            }
            if(mode>=4)CU(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
            lie_status status=guarded?lie_cuda_gdn_guard_enqueue(&a,(lie_cuda_span){guard,4},&error):lie_cuda_gdn_enqueue(&a,&error);
            if(status!=LIE_OK)goto done;
            if(mode>=4) {
                CU(cudaStreamEndCapture(stream,&graph));CU(cudaGraphInstantiateWithFlags(&exec,graph,0));
            }
            for(unsigned replay=0;replay<(mode>=4?2u:1u);++replay) {
                if(mode>=4) {
                    if(replay && !reset(&a,fields,guard,suppressed,&error))goto done;
                    CU(cudaGraphLaunch(exec,stream));
                }
                CU(cudaStreamSynchronize(stream));
                if(mode==0 && destination) {
                    char path[4096];if(!path_for(path,sizeof(path),destination,index,"-native.bin"))goto done;
                    output=fopen(path,"wb");if(!output)goto done;
                }
                for(unsigned i=mode==3?7:0;i<17;++i) {
                    const void *expected=suppressed?fields[i].host:fields[i].expected;
                    if(!compare(a.buffers[i],expected,i>=7?output:NULL,&fields_exact,&bytes)) {
                        fprintf(stderr,"Prefill differs: case%u mode%u replay%u field%u\n",index,mode,replay,i);rc=99;goto done;
                    }
                }
                uint32_t value=suppressed?0x01010101u:0;
                if(!compare((lie_cuda_span){guard,4},&value,NULL,&fields_exact,&bytes))goto done;
                if(output){int code=fclose(output);output=NULL;if(code)goto done;}
                ++passes;
            }
            if(mode==3)for(unsigned i=0;i<7;++i) {
                a.buffers[i].data=original[i];CU(cudaFree(unused[i]));unused[i]=NULL;
            }
            if(exec){CU(cudaGraphExecDestroy(exec));exec=NULL;}
            if(graph){CU(cudaGraphDestroy(graph));graph=NULL;}
        }
        printf("{\"case\":%u,\"rows\":%u,\"nk\":%u,\"nv\":%u,\"value_rows\":%u,\"passes\":10,\"all_bytes_exact\":true}\n",
               index,a.rows,a.nk,a.nv,a.nv>=a.launch.sms?128:64);fflush(stdout);
        for(unsigned i=0;i<17;++i) {
            CU(cudaFree(primary[i]));primary[i]=NULL;a.buffers[i]=(lie_cuda_span){0};
            if(i>=7)free(fields[i].expected);
            free(fields[i].host);fields[i]=(field){0};
        }
        ++completed;
    }
    if(completed==24 && passes==240)rc=0;
done:
    if(output && fclose(output))rc=125;
    if(stream && !cuda_ok(cudaStreamSynchronize(stream),__LINE__))rc=125;
    if(exec && !cuda_ok(cudaGraphExecDestroy(exec),__LINE__))rc=125;
    if(graph && !cuda_ok(cudaGraphDestroy(graph),__LINE__))rc=125;
    for(unsigned i=0;i<17;++i) {
        if(primary[i] && !cuda_ok(cudaFree(primary[i]),__LINE__))rc=125;
        if(i>=7)free(fields[i].expected);
        free(fields[i].host);
    }
    for(unsigned i=0;i<7;++i)if(unused[i] && !cuda_ok(cudaFree(unused[i]),__LINE__))rc=125;
    if(guard && !cuda_ok(cudaFree(guard),__LINE__))rc=125;
    if(stream && !cuda_ok(cudaStreamDestroy(stream),__LINE__))rc=125;
    if(rc)fprintf(stderr,"Prefill qualification failed: %s\n",error.message);
    printf("{\"exit_code\":%d,\"cases\":%u,\"passes\":%" PRIu64 ",\"fields_exact\":%" PRIu64 ",\"bytes_compared\":%" PRIu64 "}\n",rc,completed,passes,fields_exact,bytes);
    return rc;
}
