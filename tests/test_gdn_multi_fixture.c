/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#ifdef NDEBUG
#undef NDEBUG
#endif
#define main lie_private_multi_gpu_main
#include "cuda_gdn_multi_equal_input.c"
#undef main
#include <assert.h>
#include <limits.h>
#include <unistd.h>

static unsigned cuda_calls;
#define REFUSE(...) do { __VA_ARGS__; ++cuda_calls; return cudaErrorUnknown; } while(0)
const char *cudaGetErrorString(cudaError_t code){(void)code;return "CPU fixture refuses CUDA";}
cudaError_t cudaMalloc(void **p,size_t n){REFUSE((void)p;(void)n);}
cudaError_t cudaFree(void *p){REFUSE((void)p);}
cudaError_t cudaMemcpy(void *d,const void *s,size_t n,int k){REFUSE((void)d;(void)s;(void)n;(void)k);}
cudaError_t cudaMemcpyAsync(void *d,const void *s,size_t n,int k,cudaStream_t st){REFUSE((void)d;(void)s;(void)n;(void)k;(void)st);}
cudaError_t cudaMemsetAsync(void *p,int v,size_t n,cudaStream_t st){REFUSE((void)p;(void)v;(void)n;(void)st);}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *p,unsigned v){REFUSE((void)p;(void)v);}
cudaError_t cudaStreamSynchronize(cudaStream_t p){REFUSE((void)p);}
cudaError_t cudaStreamDestroy(cudaStream_t p){REFUSE((void)p);}
cudaError_t cudaStreamBeginCapture(cudaStream_t p,int v){REFUSE((void)p;(void)v);}
cudaError_t cudaStreamEndCapture(cudaStream_t p,cudaGraph_t *g){REFUSE((void)p;(void)g);}
cudaError_t cudaGraphInstantiateWithFlags(cudaGraphExec_t *p,cudaGraph_t g,unsigned long long v){REFUSE((void)p;(void)g;(void)v);}
cudaError_t cudaGraphLaunch(cudaGraphExec_t p,cudaStream_t s){REFUSE((void)p;(void)s);}
cudaError_t cudaGraphDestroy(cudaGraph_t p){REFUSE((void)p);}
cudaError_t cudaGraphExecDestroy(cudaGraphExec_t p){REFUSE((void)p);}
lie_status lie_cuda_gdn_io_prepare(lie_cuda_gdn_tree_launch *p,lie_error *e){(void)p;(void)e;++cuda_calls;return LIE_BACKEND_FAILED;}
lie_status lie_cuda_gdn_io_enqueue(const lie_cuda_gdn_io_args *p,lie_error *e){(void)p;(void)e;++cuda_calls;return LIE_BACKEND_FAILED;}
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *p,lie_cuda_span g,lie_error *e){(void)p;(void)g;(void)e;++cuda_calls;return LIE_BACKEND_FAILED;}
lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args *p,lie_error *e){(void)p;(void)e;++cuda_calls;return LIE_BACKEND_FAILED;}
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *p,lie_cuda_span g,lie_error *e){(void)p;(void)g;(void)e;++cuda_calls;return LIE_BACKEND_FAILED;}
#undef REFUSE

static void word(FILE *out,uint64_t value,unsigned bytes) {
    for(unsigned i=0;i<bytes;++i)assert(fputc((int)((value>>(8u*i))&255u),out)!=EOF);
}
static void write_good(const char *path) {
    fixture f={0};uint32_t h[HEADER]={1,1,1,1,8,24,17,0,0x3727c5ac,1};
    memcpy(f.h,h,sizeof(h));assert(geometry(&f));
    FILE *out=fopen(path,"wb");assert(out);assert(fwrite("LIEGMU1\0",1,8,out)==8);
    for(unsigned i=0;i<HEADER;++i)word(out,h[i],4);
    for(unsigned i=0;i<FIELDS;++i) {
        word(out,f.sizes[i],8);void *data=calloc(1,(size_t)f.sizes[i]);assert(data);
        if(i==INTS){int32_t values[]={0,0,1,2,3,0,-1,-1,0,1,0,0};memcpy(data,values,sizeof(values));}
        if(i==SELECT){int32_t values[]={1,0};memcpy(data,values,sizeof(values));}
        assert(fwrite(data,1,(size_t)f.sizes[i],out)==f.sizes[i]);
        assert(fwrite(data,1,(size_t)f.sizes[i],out)==f.sizes[i]);free(data);
    }
    assert(!fclose(out));
}
static void mutate(const char *path,size_t at,uint64_t value,unsigned bytes) {
    FILE *out=fopen(path,"r+b");assert(out);assert(!fseek(out,(long)at,SEEK_SET));word(out,value,bytes);assert(!fclose(out));
}
static void fake_device(fixture *f) {
    for(unsigned i=0;i<FIELDS;++i)f->b[i].device=(void *)(uintptr_t)(UINT64_C(0x100000000)+(uint64_t)i*UINT64_C(0x40000000));
    f->table=(void *)(uintptr_t)UINT64_C(0xe00000000);f->guard=(void *)(uintptr_t)UINT64_C(0xf00000000);
    f->stream=(void *)1;
    f->launch=(lie_cuda_gdn_tree_launch){1,sizeof(f->launch),0,INT32_MAX,65535,65535,65536};
    f->ints=malloc(f->b[INTS].bytes);f->ptrs=malloc(16);assert(f->ints && f->ptrs);
}
static void cleanup_host(fixture *f) {
    for(unsigned i=0;i<FIELDS;++i)f->b[i].device=NULL;
    f->table=f->guard=NULL;assert(release(f));assert(!cuda_calls);
}
int main(void) {
    /* Actual complete original 48-head/2048-row field inventory exceeds the
     * first diagnostic parser cap. This metadata regression allocates no data. */
    fixture large={0};uint32_t large_h[HEADER]={1,2048,1,2,16,48,2048,1,897988541,2};
    memcpy(large.h,large_h,sizeof(large_h));assert(geometry(&large));
    uint64_t sum=0;for(unsigned i=0;i<FIELDS;++i)sum+=large.sizes[i];assert(sum==439444768u);
    large.h[2]=3;large.h[3]=36;assert(!geometry(&large));
    char root[]="/tmp/lie-gdn-multi-fixture-XXXXXX";assert(mkdtemp(root));
    char path[4096];assert(path_for(path,sizeof(path),root,0,".bin"));write_good(path);
    fixture f={0};assert(read_fixture(&f,root,0));fake_device(&f);lie_error error={{0}};
    assert(bind(&f,0,&error));assert(f.info.rows==1 && !f.info.folds && f.info.width==1);
    ((int32_t *)f.b[SELECT].host)[1]=2;assert(!bind(&f,0,&error));((int32_t *)f.b[SELECT].host)[1]=0;
    ((int32_t *)f.b[SELECT].host)[0]=0;assert(!bind(&f,0,&error));((int32_t *)f.b[SELECT].host)[0]=1;
    ((int32_t *)f.b[INTS].host)[11]=1;((int32_t *)f.b[INTS].host)[10]=17;assert(!bind(&f,0,&error));
    ((int32_t *)f.b[INTS].host)[11]=0;((int32_t *)f.b[INTS].host)[10]=0;
    ((int32_t *)f.b[INTS].host)[4]=4;assert(!bind(&f,0,&error));((int32_t *)f.b[INTS].host)[4]=3;
    void *table=f.table;f.table=f.b[OUT].device;assert(!bind(&f,0,&error));f.table=table;
    assert(bind(&f,0,&error));cleanup_host(&f);
    unsigned refused=0;
    const uint32_t invalid[][2]={{0,2},{1,0},{1,2049},{2,0},{2,4},{3,0},{3,37},
        {4,16},{5,47},{6,0},{6,2049},{7,2},{9,0},{9,9}};
    for(unsigned i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i) {
        write_good(path);mutate(path,8u+invalid[i][0]*4u,invalid[i][1],4);
        assert(!read_fixture(&f,root,0));cleanup_host(&f);++refused;
    }
    write_good(path);mutate(path,0,0,1);assert(!read_fixture(&f,root,0));cleanup_host(&f);++refused;
    write_good(path);mutate(path,48,0,8);assert(!read_fixture(&f,root,0));cleanup_host(&f);++refused;
    write_good(path);assert(!truncate(path,47));assert(!read_fixture(&f,root,0));cleanup_host(&f);++refused;
    write_good(path);assert(!truncate(path,56+123));assert(!read_fixture(&f,root,0));cleanup_host(&f);++refused;
    write_good(path);FILE *tail=fopen(path,"ab");assert(tail);assert(fputc(0,tail)!=EOF);assert(!fclose(tail));
    assert(!read_fixture(&f,root,0));cleanup_host(&f);++refused;
    assert(!unlink(path));assert(!rmdir(root));
    printf("CPU multi fixture parser: %u malformed packets refused, five seal refusals, zero CUDA calls; no inference\n",refused);
    return 0;
}
