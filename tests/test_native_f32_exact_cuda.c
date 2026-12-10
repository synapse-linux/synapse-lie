/* SPDX-License-Identifier: MIT */
/* GPU-to-GPU parent oracle; no CPU matrix/model forward. Synthetic exact
 * sources, full output frames, rejecting controls and reached execution routes. */
#include "cuda_native_f32_decode.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum {K=2560,G=256,NUMERIC_SLOTS=2,FRAME_MAGIC=0x46584531};
typedef struct {
    cudaStream_t stream;
    cudaGraph_t graph[2];cudaGraphExec_t exec[2];
    void *raw,*compact,*input,*output[2];
    unsigned char *host[2];
    unsigned n,f32,slots,capturing;
    size_t raw_bytes,compact_bytes,output_bytes;
    uint16_t x[K+8];int l2;
} fixture;
static int check(cudaError_t c) {
    if(c==cudaSuccess)return 1;
    fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(c));return 0;
}
#define REQUIRE(x) do {if(!(x)){fprintf(stderr,"Exact FP32 fixture line %d\n",__LINE__);goto done;}} while(0)
static int release(fixture *f) {
    int ok=1;
    if(f->capturing) {
        cudaGraph_t abandoned=NULL;
        if(!check(cudaStreamEndCapture(f->stream,&abandoned)))ok=0;
        if(abandoned&&!check(cudaGraphDestroy(abandoned)))ok=0;
    }
    if(f->stream&&!check(cudaStreamSynchronize(f->stream)))ok=0;
    for(unsigned a=0;a<2u;++a) {
        if(f->exec[a]&&!check(cudaGraphExecDestroy(f->exec[a])))ok=0;
        if(f->graph[a]&&!check(cudaGraphDestroy(f->graph[a])))ok=0;
    }
    void *buffers[]={f->raw,f->compact,f->input,f->output[0],f->output[1]};
    for(unsigned i=0;i<5u;++i)if(buffers[i]&&!check(cudaFree(buffers[i])))ok=0;
    if(f->stream&&!check(cudaStreamDestroy(f->stream)))ok=0;
    free(f->host[0]);free(f->host[1]);memset(f,0,sizeof(*f));return ok;
}
static uint16_t weight(unsigned row,unsigned col,unsigned slot,unsigned dataset) {
    const uint32_t salt=row*197u+col*37u+slot*71u;
    if(dataset==2u) {
        static const uint16_t tiny[]={0x0000u,0x8000u,0x0001u,0x8001u,0x0080u,0x8080u};
        return tiny[salt%6u];
    }
    if(dataset==1u) {
        static const uint16_t extreme[]={0x4780u,0xc780u,0x0080u,0x8080u,0x3f80u,0xbf80u,0x4381u};
        return extreme[salt%7u];
    }
    return (uint16_t)(((((salt>>3u)^(salt>>11u))&1u)?0x8000u:0u)|0x3b00u|((salt>>1u)&0x01ffu));
}
static int fill(fixture *f,unsigned dataset,unsigned generation) {
    int ok=0;const size_t elements=(size_t)f->n*K;
    uint32_t *raw=malloc(elements*4u);uint16_t *compact=malloc(elements*2u);
    REQUIRE(raw&&compact);
    for(unsigned slot=0;slot<f->slots;++slot) {
        for(unsigned row=0;row<f->n;++row)for(unsigned col=0;col<K;++col) {
            const size_t at=(size_t)row*K+col;
            compact[at]=weight(row,col,slot,dataset);raw[at]=(uint32_t)compact[at]<<16u;
        }
        REQUIRE(check(cudaMemcpy((char *)f->raw+4u+slot*f->raw_bytes,raw,f->raw_bytes,cudaMemcpyHostToDevice)));
        REQUIRE(check(cudaMemcpy((char *)f->compact+2u+slot*f->compact_bytes,compact,f->compact_bytes,cudaMemcpyHostToDevice)));
    }
    for(unsigned i=0;i<K+8u;++i) {
        const unsigned salt=i*13u+generation*29u;
        f->x[i]=(uint16_t)(((((salt>>2u)^i)&1u)?0x8000u:0u)|0x3e80u|(salt&0x007fu));
    }
    if(dataset==3u){f->x[0]=0x7fc1u;f->x[17]=0x7f80u;f->x[18]=0xff80u;}
    REQUIRE(check(cudaMemcpyAsync((char *)f->input+2u,f->x,sizeof(f->x),cudaMemcpyHostToDevice,f->stream)));
    ok=1;
done:
    free(raw);free(compact);return ok;
}
static int create(fixture *f,unsigned n,unsigned f32,unsigned timing) {
    int ok=0;
    f->n=n;f->f32=f32;f->slots=NUMERIC_SLOTS;
    f->raw_bytes=(size_t)n*K*4u;f->compact_bytes=f->raw_bytes/2u;
    f->output_bytes=(size_t)n*(f32?4u:2u);
    REQUIRE(check(cudaDeviceGetAttribute(&f->l2,cudaDevAttrL2CacheSize,0))&&f->l2>0);
    if(timing) {
        f->slots=(unsigned)((size_t)f->l2*2u/f->compact_bytes+1u);
        REQUIRE(f->slots>0u&&f->slots<=512u&&f->compact_bytes*f->slots>(size_t)f->l2*2u);
    }
    REQUIRE(check(cudaStreamCreateWithFlags(&f->stream,cudaStreamNonBlocking)));
    REQUIRE(check(cudaMalloc(&f->raw,f->raw_bytes*f->slots+8u)));
    REQUIRE(check(cudaMalloc(&f->compact,f->compact_bytes*f->slots+4u)));
    REQUIRE(check(cudaMalloc(&f->input,sizeof(f->x)+4u)));
    REQUIRE(check(cudaMemsetAsync(f->raw,0xff,f->raw_bytes*f->slots+8u,f->stream)));
    REQUIRE(check(cudaMemsetAsync(f->compact,0xff,f->compact_bytes*f->slots+4u,f->stream)));
    for(unsigned a=0;a<2u;++a) {
        REQUIRE(check(cudaMalloc(&f->output[a],(f->output_bytes+2u*G)*f->slots)));
        REQUIRE(check(cudaMemsetAsync(f->output[a],0xa5,(f->output_bytes+2u*G)*f->slots,f->stream)));
        f->host[a]=malloc(f->output_bytes*f->slots);REQUIRE(f->host[a]);
    }
    REQUIRE(fill(f,0u,0u));ok=1;
done:
    return ok;
}
static int submit(fixture *f,unsigned arm,unsigned slot) {
    lie_cuda_qwen4exp_scalar_mm_args a={.abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,
        .struct_bytes=sizeof(a),.m=1u,.n=f->n,.k=K,.input_stride=K+8u,.weight_type=LIE_GGUF_F32,
        .output_f32=f->f32,.stream=f->stream,
        .x={(char *)f->input+2u,K*2u},
        .weights={(char *)f->raw+4u+slot*f->raw_bytes,f->raw_bytes},
        .output={(char *)f->output[arm]+slot*(f->output_bytes+2u*G)+G,f->output_bytes}};
    const lie_cuda_span compact={(char *)f->compact+2u+slot*f->compact_bytes,f->compact_bytes};
    lie_error e={0};
    const lie_status s=arm?lie_cuda_native_f32_exact_enqueue(&a,compact,&e):
        lie_cuda_qwen4exp_scalar_mm_ds4_decode_enqueue(&a,&e);
    if(s==LIE_OK)return 1;
    fprintf(stderr,"Exact FP32 submit: %s\n",e.message);return 0;
}
static int graphs(fixture *f) {
    int ok=0;
    for(unsigned arm=0;arm<2u;++arm) {
        REQUIRE(check(cudaStreamBeginCapture(f->stream,cudaStreamCaptureModeGlobal)));f->capturing=1u;
        for(unsigned slot=0;slot<f->slots;++slot)REQUIRE(submit(f,arm,slot));
        REQUIRE(check(cudaStreamEndCapture(f->stream,&f->graph[arm])));f->capturing=0u;
        size_t count=0u;REQUIRE(check(cudaGraphGetNodes(f->graph[arm],NULL,&count))&&count==f->slots);
        cudaGraphNode_t *nodes=malloc(count*sizeof(*nodes));REQUIRE(nodes);
        const cudaError_t status=cudaGraphGetNodes(f->graph[arm],nodes,&count);
        struct cudaKernelNodeParams params={0};
        const cudaError_t info=status==cudaSuccess?cudaGraphKernelNodeGetParams(nodes[0],&params):status;
        free(nodes);REQUIRE(check(info));
        struct cudaFuncAttributes attr={0};int blocks=0;
        REQUIRE(check(cudaFuncGetAttributes(&attr,params.func))&&
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,params.func,128,0)));
        REQUIRE(params.blockDim.x==128u&&params.gridDim.x==f->n/4u&&attr.binaryVersion==121&&blocks>0&&attr.localSizeBytes==0u);
        printf("{\"resource\":true,\"arm\":%u,\"N\":%u,\"F32\":%u,\"registers\":%d,\"static_shared\":%zu,\"local\":%zu,\"driver_capacity\":%d,\"binary_version\":%d}\n",
            arm,f->n,f->f32,attr.numRegs,attr.sharedSizeBytes,attr.localSizeBytes,blocks,attr.binaryVersion);
        REQUIRE(check(cudaGraphInstantiateWithFlags(&f->exec[arm],f->graph[arm],0)));
    }
    ok=1;
done:
    return ok;
}
static int launch(fixture *f,unsigned arm,unsigned graph) {
    if(graph)return check(cudaGraphLaunch(f->exec[arm],f->stream));
    for(unsigned slot=0;slot<f->slots;++slot)if(!submit(f,arm,slot))return 0;
    return 1;
}
static int compare(fixture *f,unsigned nonfinite) {
    unsigned char guard[G];
    if(!check(cudaStreamSynchronize(f->stream)))return 0;
    for(unsigned arm=0;arm<2u;++arm)for(unsigned slot=0;slot<f->slots;++slot) {
        char *base=(char *)f->output[arm]+slot*(f->output_bytes+2u*G);
        if(!check(cudaMemcpy(f->host[arm]+slot*f->output_bytes,base+G,f->output_bytes,cudaMemcpyDeviceToHost)))return 0;
        for(unsigned tail=0;tail<2u;++tail) {
            if(!check(cudaMemcpy(guard,base+(tail?G+f->output_bytes:0u),G,cudaMemcpyDeviceToHost)))return 0;
            for(unsigned i=0;i<G;++i)if(guard[i]!=0xa5u)return 0;
        }
    }
    if(memcmp(f->host[0],f->host[1],f->output_bytes*f->slots))return 0;
    for(size_t i=0;i<(size_t)f->n*f->slots;++i) {
        uint32_t bits=0u;unsigned nan;
        if(f->f32){memcpy(&bits,f->host[0]+i*4u,4u);nan=(bits&0x7f800000u)==0x7f800000u;}
        else {uint16_t b;memcpy(&b,f->host[0]+i*2u,2u);bits=b;nan=(b&0x7f80u)==0x7f80u;}
        if(nan!=!!nonfinite)return 0;
        if(nonfinite&&!(bits&(f->f32?0x7fffffu:0x7fu)))return 0;
    }
    return 1;
}
static int numeric(const char *path) {
    FILE *file=fopen(path,"wbx");fixture f={0};int ok=0;
    unsigned frames=0,mutants=0,source_mutants=0,guard_mutants=0;
    if(!file)return 0;
    for(unsigned shape=0;shape<2u;++shape)for(unsigned f32=0;f32<2u;++f32) {
        REQUIRE(create(&f,shape?96u:512u,f32,0u)&&graphs(&f));
        for(unsigned dataset=0;dataset<4u;++dataset)for(unsigned generation=0;generation<3u;++generation) {
            REQUIRE(fill(&f,dataset,generation));
            for(unsigned a=0;a<2u;++a) {
                REQUIRE(check(cudaMemsetAsync(f.output[a],0xa5,(f.output_bytes+2u*G)*f.slots,f.stream)));
                REQUIRE(launch(&f,a,generation%2u));
            }
            REQUIRE(compare(&f,dataset==3u));
            const uint32_t header[]={FRAME_MAGIC,f.n,K,f.f32,f.slots,dataset,generation,(uint32_t)(f.output_bytes*f.slots)};
            REQUIRE(fwrite(header,sizeof(header),1,file)==1);
            for(unsigned a=0;a<2u;++a)REQUIRE(fwrite(f.host[a],f.output_bytes*f.slots,1,file)==1);
            ++frames;
            /* Corrupt each physical GPU output in turn; full readback must
             * reject it, then recomputation must restore the complete frame. */
            for(unsigned a=0;a<2u;++a) {
                unsigned char bad=(unsigned char)(f.host[a][0]^1u);
                REQUIRE(check(cudaMemcpyAsync((char *)f.output[a]+G,&bad,1u,cudaMemcpyHostToDevice,f.stream)));
                REQUIRE(!compare(&f,dataset==3u));++mutants;
                REQUIRE(launch(&f,a,generation%2u)&&compare(&f,dataset==3u));
            }
            if(!dataset&&!generation) {
                const uint16_t corrupt=0x7fc1u,original=weight(0u,0u,0u,0u);
                REQUIRE(check(cudaMemcpyAsync((char *)f.compact+2u,&corrupt,2u,cudaMemcpyHostToDevice,f.stream)));
                REQUIRE(launch(&f,1u,1u)&&!compare(&f,0u));++source_mutants;
                REQUIRE(check(cudaMemcpyAsync((char *)f.compact+2u,&original,2u,cudaMemcpyHostToDevice,f.stream)));
                REQUIRE(launch(&f,1u,1u)&&compare(&f,0u));
                for(unsigned a=0;a<2u;++a) {
                    const unsigned char bad=0u,good=0xa5u;
                    REQUIRE(check(cudaMemcpyAsync(f.output[a],&bad,1u,cudaMemcpyHostToDevice,f.stream)));
                    REQUIRE(!compare(&f,0u));++guard_mutants;
                    REQUIRE(check(cudaMemcpyAsync(f.output[a],&good,1u,cudaMemcpyHostToDevice,f.stream)));
                    REQUIRE(compare(&f,0u));
                }
            }
        }
        REQUIRE(release(&f));
    }
    REQUIRE(frames==48u&&mutants==96u&&source_mutants==4u&&guard_mutants==8u);ok=1;
done:
    if(!release(&f))ok=0;
    if(fclose(file))ok=0;
    printf("{\"numeric_frames\":%u,\"GPU_output_mutants_rejected\":%u,\"GPU_source_mutants_rejected\":%u,\"GPU_guard_mutants_rejected\":%u,\"exact\":%s}\n",frames,mutants,source_mutants,guard_mutants,ok?"true":"false");
    return ok;
}
static int timed(const char *path,unsigned witness) {
    FILE *csv=fopen(path,"wx");fixture f={0};cudaEvent_t start=NULL,end=NULL;int ok=0;
    if(!csv)return 0;
    REQUIRE(fprintf(csv,"n,f32,route,cycle,position,arm,replays,kernels_per_replay,total_ms,L2_bytes,raw_pool_bytes,compact_pool_bytes,witness\n")>0);
    for(unsigned shape=0;shape<2u;++shape) {
        REQUIRE(create(&f,shape?96u:512u,shape?0u:1u,!witness)&&graphs(&f));
        for(unsigned a=0;a<2u;++a)REQUIRE(launch(&f,a,1u));
        REQUIRE(compare(&f,0u));
        REQUIRE(check(cudaEventCreate(&start))&&check(cudaEventCreate(&end)));
        for(unsigned graph=0;graph<2u;++graph) {
            for(unsigned a=0;!witness&&a<2u;++a)for(unsigned warm=0;warm<4u;++warm)REQUIRE(launch(&f,a,graph));
            REQUIRE(check(cudaStreamSynchronize(f.stream)));
            const unsigned cycles=witness?1u:4u,replays=witness?1u:64u;
            for(unsigned cycle=0;cycle<cycles;++cycle)for(unsigned position=0;position<4u;++position) {
                const unsigned arm=position==1u||position==2u;float ms=0.f;
                REQUIRE(check(cudaEventRecord(start,f.stream)));
                for(unsigned j=0;j<replays;++j)REQUIRE(launch(&f,arm,graph));
                REQUIRE(check(cudaEventRecord(end,f.stream))&&check(cudaEventSynchronize(end))&&
                    check(cudaEventElapsedTime(&ms,start,end))&&isfinite(ms)&&ms>0.f);
                REQUIRE(fprintf(csv,"%u,%u,%s,%u,%u,%s,%u,%u,%.9g,%d,%zu,%zu,%u\n",f.n,f.f32,graph?"graph":"direct",cycle,position,
                    arm?"candidate":"control",replays,f.slots,(double)ms,f.l2,f.raw_bytes*f.slots,f.compact_bytes*f.slots,witness)>0);
            }
        }
        REQUIRE(compare(&f,0u));
        REQUIRE(check(cudaEventDestroy(start))&&check(cudaEventDestroy(end)));start=NULL;end=NULL;
        REQUIRE(release(&f));
    }
    ok=1;
done:
    if(f.stream&&!check(cudaStreamSynchronize(f.stream)))ok=0;
    if(start&&!check(cudaEventDestroy(start)))ok=0;
    if(end&&!check(cudaEventDestroy(end)))ok=0;
    if(!release(&f))ok=0;
    if(fclose(csv))ok=0;
    return ok;
}
int main(int argc,char **argv) {
    if(argc==2&&!strcmp(argv[1],"--build-info")) {
        puts("{\"fixture\":\"native-f32-exact\",\"scope\":\"GPU synthetic full-array operator comparison\"}");return 0;
    }
    if(argc!=3)return 2;
    if(lie_cuda_native_f32_exact_policy()!=1u)return 3;
    if(!strcmp(argv[1],"--numeric"))return numeric(argv[2])?0:1;
    if(!strcmp(argv[1],"--timing"))return timed(argv[2],0u)?0:1;
    if(!strcmp(argv[1],"--witness"))return timed(argv[2],1u)?0:1;
    return 2;
}
