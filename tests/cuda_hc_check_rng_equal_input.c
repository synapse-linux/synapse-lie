/* SPDX-License-Identifier: MIT */
/* Private RNG/GPU byte-layout diagnostic; never a model or CPU forward. */
#include "lie/cuda_hc_check_rng.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
static int read_field(const char *root,const char *name,void *out,size_t n) {
    char path[4096];int len=snprintf(path,sizeof(path),"%s/%s",root,name);struct stat st;
    if(len<0 || (size_t)len>=sizeof(path) || stat(path,&st) || st.st_size<0 || (uint64_t)st.st_size!=n)return 0;
    FILE *f=fopen(path,"rb");if(!f)return 0;
    int ok=fread(out,1,n,f)==n && fgetc(f)==EOF && !ferror(f);if(fclose(f))ok=0;return ok;
}
static uint64_t little64(const unsigned char *p) {
    uint64_t x=0;for(unsigned i=0;i<8;++i)x|=(uint64_t)p[i]<<(i*8);return x;
}
#define CU(expr) do { cudaError_t code=(expr);if(code!=cudaSuccess) { \
    fprintf(stderr,"CUDA failed: %s at line%d\n",cudaGetErrorString(code),__LINE__);goto done; } } while(0)
int main(int argc,char **argv) {
    if(argc!=2)return 2;
    int rc=125,sms=0,threads=0;cudaStream_t stream=NULL;void *scratch=NULL,*gpu[9]={0},*actual=NULL,*expected=NULL;
    lie_error e={{0}};unsigned char offsets[64*16];
    if(!read_field(argv[1],"original-offsets.bin",offsets,sizeof(offsets)))goto done;
    CU(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
    CU(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,0));
    uint64_t limit=(uint64_t)sms*(threads/256)*256*4,maximum=(limit+1)*4;
    if(maximum<1638400)maximum=1638400;
    actual=malloc(maximum);expected=malloc(maximum);if(!actual || !expected)goto done;
    CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));CU(cudaMalloc(&scratch,maximum));
    lie_cuda_hc_check_pack_args pack={.abi_version=1,.struct_bytes=sizeof(pack),.stream=stream};
    for(unsigned i=0;i<9;++i) {
        size_t n=i%3?204800:1638400;CU(cudaMalloc(&gpu[i],n));pack.buffers[i]=(lie_cuda_span){gpu[i],n};
    }
    const unsigned kinds_up[]={0,3,4,2,2,2,2},kinds_write[]={2,1,2,2,1,2,1};
    const uint64_t counts_up[]={409600,102400,102400,5440,174080,10240,327680};
    const uint64_t counts_write[]={71680,10240,28,17920,53760,161280,63};
    const uint64_t counts_edge[]={1,255,256,257,1023,1024,1025,limit-1,limit,limit+1};
    unsigned at=0;
    for(unsigned group=0;group<3;++group) {
        uint64_t offset=0,seed=group==0?2639:group==1?1927:0;unsigned calls=group==2?50:7;
        for(unsigned i=0;i<calls;++i,++at) {
            unsigned kind=group==0?kinds_up[i]:group==1?kinds_write[i]:i/10;
            uint64_t count=group==0?counts_up[i]:group==1?counts_write[i]:counts_edge[i%10];
            void *destination=group==0 && i<3?gpu[i]:scratch;
            lie_cuda_hc_check_rng_args a={.abi_version=1,.struct_bytes=sizeof(a),.kind=kind,
                .multiprocessors=(uint32_t)sms,.max_threads_per_multiprocessor=(uint32_t)threads,
                .count=count,.seed=seed,.offset=offset,.stream=stream,.output={destination,count*(kind<=1?4:2)}};
            lie_cuda_hc_check_rng_plan p;
            if(lie_cuda_hc_check_rng_layout(&a,&p,&e)!=LIE_OK || offset!=little64(offsets+at*16) ||
               p.next_offset!=little64(offsets+at*16+8))goto done;
            if(lie_cuda_hc_check_rng_enqueue(&a,&e)!=LIE_OK)goto done;
            offset=p.next_offset;CU(cudaStreamSynchronize(stream));
            CU(cudaMemcpy(actual,destination,p.output_bytes,cudaMemcpyDeviceToHost));
            char file[128];
            if(group==2)snprintf(file,sizeof(file),"boundary-%u-%u-original.bin",kind,i%10);
            else snprintf(file,sizeof(file),"%s-%u-original.bin",group?"write-norm":"upmix",i);
            if(!read_field(argv[1],file,expected,p.output_bytes) || memcmp(actual,expected,p.output_bytes)) {
                fprintf(stderr,"Private RNG differs: %s\n",file);goto done;
            }
            printf("{\"case\":%u,\"count\":%llu,\"kind\":%u,\"next_offset\":%llu,\"bytes_exact\":true}\n",
                at,(unsigned long long)count,kind,(unsigned long long)offset);
        }
    }
    if(at!=64 || lie_cuda_hc_check_pack_enqueue(&pack,&e)!=LIE_OK)goto done;
    CU(cudaStreamSynchronize(stream));
    for(unsigned i=0;i<6;++i) {
        char file[64];snprintf(file,sizeof(file),"pack-%u-original.bin",i);size_t n=pack.buffers[i+3].bytes;
        CU(cudaMemcpy(actual,gpu[i+3],n,cudaMemcpyDeviceToHost));
        if(!read_field(argv[1],file,expected,n) || memcmp(actual,expected,n)) {
            fprintf(stderr,"HC layout differs: %s\n",file);goto done;
        }
    }
    for(unsigned i=0;i<3;++i) { /* packing must not mutate the generated source */
        char file[64];snprintf(file,sizeof(file),"upmix-%u-original.bin",i);size_t n=pack.buffers[i].bytes;
        CU(cudaMemcpy(actual,gpu[i],n,cudaMemcpyDeviceToHost));
        if(!read_field(argv[1],file,expected,n) || memcmp(actual,expected,n))goto done;
    }
    rc=0;
done:
    if(stream && cudaStreamSynchronize(stream)!=cudaSuccess)rc=125;
    if(scratch && cudaFree(scratch)!=cudaSuccess)rc=125;
    for(unsigned i=0;i<9;++i)if(gpu[i] && cudaFree(gpu[i])!=cudaSuccess)rc=125;
    if(stream && cudaStreamDestroy(stream)!=cudaSuccess)rc=125;
    free(actual);free(expected);
    if(rc)fprintf(stderr,"Private HC RNG qualification failed: %s\n",e.message);
    printf("{\"exit_code\":%d,\"cases\":64,\"packing\":6}\n",rc);return rc;
}
