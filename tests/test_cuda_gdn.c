/* SPDX-License-Identifier: MIT */
/* Synthetic GPU qualification; never CPU model inference or a throughput test. */
#include "lie/cuda_gdn.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
extern cudaError_t lie_test_gdn_reference(const lie_cuda_gdn_args *,lie_cuda_gdn_args *,cudaStream_t);
static uint16_t bf16(float x) { uint32_t u;memcpy(&u,&x,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static float f32(uint16_t u) { uint32_t bits=(uint32_t)u<<16;float f;memcpy(&f,&bits,4);return f; }
static void ok(lie_status r,lie_error *e) { if (r!=LIE_OK) fprintf(stderr,"LIE: %s\n",e->message);CHECK(r==LIE_OK); }
static lie_cuda_gdn_sizes layout(const lie_cuda_gdn_args *a) { lie_cuda_gdn_sizes s;lie_error e={0};ok(lie_cuda_gdn_layout(a,&s,&e),&e);return s; }
static void alloc(lie_cuda_gdn_args *a) {
    lie_cuda_gdn_sizes s=layout(a);
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
        a->buffers[i]=(lie_cuda_span){.bytes=s.bytes[i]};if (s.bytes[i]) CUDA(cudaMalloc(&a->buffers[i].data,s.bytes[i]));
    }
}
static void release(lie_cuda_gdn_args *a) { for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) if (a->buffers[i].data) CUDA(cudaFree(a->buffers[i].data)); }
static void *readback(lie_cuda_span a,size_t n) { void *p=malloc(n);CHECK(p);CUDA(cudaMemcpy(p,a.data,n,cudaMemcpyDeviceToHost));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b,size_t n) { void *x=readback(a,n),*y=readback(b,n);CHECK(!memcmp(x,y,n));free(x);free(y); }
static void submit(lie_cuda_gdn_args *a) { lie_error e={0};ok(lie_cuda_gdn_enqueue(a,&e),&e); }
static void guarded(lie_cuda_gdn_args *a) {
    lie_error e={0};lie_cuda_gdn_sizes s=layout(a);void *guard=NULL;CUDA(cudaMalloc(&guard,4));unsigned zero=0,failed=1;
    void *saved[LIE_GDN_BUFFER_COUNT]={0};
    for(unsigned i=LIE_GDN_OUTPUT;i<LIE_GDN_BUFFER_COUNT;++i)if(s.bytes[i])saved[i]=readback(a->buffers[i],s.bytes[i]);
    CUDA(cudaMemcpyAsync(guard,&failed,4,cudaMemcpyHostToDevice,a->stream));
    for(unsigned i=LIE_GDN_OUTPUT;i<LIE_GDN_BUFFER_COUNT;++i)if(s.bytes[i])CUDA(cudaMemsetAsync(a->buffers[i].data,0xa5,s.bytes[i],a->stream));
    CUDA(cudaStreamSynchronize(a->stream));ok(lie_cuda_gdn_guard_enqueue(a,(lie_cuda_span){guard,4},&e),&e);CUDA(cudaStreamSynchronize(a->stream));
    for(unsigned i=LIE_GDN_OUTPUT;i<LIE_GDN_BUFFER_COUNT;++i)if(s.bytes[i]) { unsigned char *p=readback(a->buffers[i],s.bytes[i]);for(size_t j=0;j<s.bytes[i];++j)CHECK(p[j]==0xa5);free(p); }
    /* Replay consumes saved K/V/G/B, so restore those inputs before zero guard. */
    if(a->mode==LIE_GDN_REPLAY)for(unsigned i=LIE_GDN_K;i<=LIE_GDN_BETA;++i)if(s.bytes[i])CUDA(cudaMemcpyAsync(a->buffers[i].data,saved[i],s.bytes[i],cudaMemcpyHostToDevice,a->stream));
    CUDA(cudaMemcpyAsync(guard,&zero,4,cudaMemcpyHostToDevice,a->stream));CUDA(cudaStreamSynchronize(a->stream));
    ok(lie_cuda_gdn_guard_enqueue(a,(lie_cuda_span){guard,4},&e),&e);CUDA(cudaStreamSynchronize(a->stream));
    for(unsigned i=LIE_GDN_OUTPUT;i<LIE_GDN_BUFFER_COUNT;++i)if(s.bytes[i]) { void *p=readback(a->buffers[i],s.bytes[i]);CHECK(!memcmp(p,saved[i],s.bytes[i]));free(p);free(saved[i]); }
    CUDA(cudaFree(guard));
}
static void fill(lie_cuda_gdn_args *a) {
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) if (a->buffers[i].bytes) {
        size_t n=a->buffers[i].bytes;void *p=malloc(n);CHECK(p);
        if (i==LIE_GDN_STATE_IN || i==LIE_GDN_A_LOG || i==LIE_GDN_DT_BIAS) {
            float *v=p;for (size_t j=0;j<n/4;++j) v[j]=((int)((j*73+i*7)%101)-50)/1024.0f;
            if(i==LIE_GDN_A_LOG && a->convention==LIE_GDN_GGUF_TILED)
                for(size_t j=0;j<n/4;++j)v[j]=-expf(v[j]);
        } else {
            uint16_t *v=p;
            for (size_t j=0;j<n/2;++j) v[j]=bf16(i==LIE_GDN_NORM?0.8f+(j%13)/64.0f:((int)((j*73+i*7)%101)-50)/128.0f);
        }
        CUDA(cudaMemcpyAsync(a->buffers[i].data,p,n,cudaMemcpyHostToDevice,a->stream));
        CUDA(cudaStreamSynchronize(a->stream));free(p);
    }
}
static lie_cuda_gdn_args view(const lie_cuda_gdn_args *src,unsigned mode,unsigned start,unsigned rows) {
    lie_cuda_gdn_args a=*src;a.mode=mode;a.rows=rows;lie_cuda_gdn_sizes s=layout(&a);
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) {
        if (!s.bytes[i]) a.buffers[i]=(lie_cuda_span){0};
        else if (i==LIE_GDN_PROJECTION || i==LIE_GDN_OUTPUT || i==LIE_GDN_SUMS || i>=LIE_GDN_Q) {
            size_t offset=(size_t)start*s.bytes[i]/rows;
            a.buffers[i].data=(char*)a.buffers[i].data+offset;a.buffers[i].bytes-=offset;
        }
    }
    return a;
}
static double compare(lie_cuda_span actual,lie_cuda_span oracle,unsigned bf) {
    size_t n=actual.bytes/(bf?2:4);void *x=readback(actual,actual.bytes),*y=readback(oracle,actual.bytes);double max_ratio=0;
    for (size_t i=0;i<n;++i) {
        double v=bf?f32(((uint16_t*)x)[i]):((float*)x)[i],w=bf?f32(((uint16_t*)y)[i]):((float*)y)[i];
        double tol=bf?0.0005+0.025*fabs(w):0.000002+0.00002*fabs(w),delta=fabs(v-w);
        if (!(isfinite(v)&&isfinite(w)&&delta<=tol)) fprintf(stderr,"Scalar GPU reference failed at %zu: %.9g vs %.9g (limit %.9g)\n",i,v,w,tol);
        CHECK(isfinite(v)&&isfinite(w)&&delta<=tol);if (delta/tol>max_ratio) max_ratio=delta/tol;
    }
    free(x);free(y);return max_ratio;
}
static void tail_check(const lie_cuda_gdn_args *a) {
    lie_cuda_gdn_sizes s=layout(a);uint16_t *p=readback(a->buffers[LIE_GDN_PROJECTION],a->buffers[LIE_GDN_PROJECTION].bytes);
    uint16_t *in=readback(a->buffers[LIE_GDN_CONV_IN],s.bytes[LIE_GDN_CONV_IN]),*out=readback(a->buffers[LIE_GDN_CONV_OUT],s.bytes[LIE_GDN_CONV_OUT]);
    for (unsigned r=0;r<3;++r) for (unsigned c=0;c<s.channels;++c) {
        unsigned src=a->rows+r;uint16_t want=src<3?in[src*s.channels+c]:p[(size_t)(src-3)*s.projection_width+c];
        CHECK(out[r*s.channels+c]==want);
    }
    free(p);free(in);free(out);
}
static unsigned convention;
static void run(unsigned nv,unsigned rows,unsigned mode,lie_cuda_gdn_launch launch,cudaStream_t stream) {
    lie_cuda_gdn_args a={.abi_version=1,.struct_bytes=sizeof(a),.mode=mode,.convention=convention,.rows=rows,.nk=nv/3,.nv=nv,.epsilon=1e-6f,.launch=launch,.stream=stream};
    alloc(&a);fill(&a);lie_cuda_gdn_sizes s=layout(&a);
    void *initial=readback(a.buffers[LIE_GDN_STATE_IN],s.bytes[LIE_GDN_STATE_IN]);
    void *conv=readback(a.buffers[LIE_GDN_CONV_IN],s.bytes[LIE_GDN_CONV_IN]);
    submit(&a);CUDA(cudaStreamSynchronize(stream));tail_check(&a);guarded(&a);
    lie_cuda_gdn_args ref=a;ref.mode=LIE_GDN_PREFILL;alloc(&ref);
    CUDA(lie_test_gdn_reference(&a,&ref,stream));CUDA(cudaStreamSynchronize(stream));
    for (unsigned i=LIE_GDN_K;i<=LIE_GDN_BETA;++i) exact(a.buffers[i],ref.buffers[i],s.bytes[i]);
    if (mode==LIE_GDN_PREFILL) exact(a.buffers[LIE_GDN_Q],ref.buffers[LIE_GDN_Q],s.bytes[LIE_GDN_Q]);
    double sr=compare(a.buffers[LIE_GDN_STATE_OUT],ref.buffers[LIE_GDN_STATE_OUT],0);
    double yr=compare(a.buffers[LIE_GDN_OUTPUT],ref.buffers[LIE_GDN_OUTPUT],1);
    lie_cuda_gdn_args chunk=a;alloc(&chunk);
    /* Keep the complete original input; write each chunk into separate buffers. */
    lie_cuda_span state0=chunk.buffers[LIE_GDN_STATE_IN],conv0=chunk.buffers[LIE_GDN_CONV_IN];
    unsigned at=0;while (at<rows) {
        unsigned n=at?((at%7)+1):1;if (n>rows-at) n=rows-at;
        lie_cuda_gdn_args v=view(&a,mode,at,n),dest=view(&chunk,mode,at,n);
        for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)
            if (i==LIE_GDN_OUTPUT || i==LIE_GDN_SUMS || i==LIE_GDN_STATE_OUT || i==LIE_GDN_CONV_OUT || i>=LIE_GDN_Q) v.buffers[i]=dest.buffers[i];
        if (at) { v.buffers[LIE_GDN_STATE_IN]=state0;v.buffers[LIE_GDN_CONV_IN]=conv0; }
        submit(&v);
        CUDA(cudaMemcpyAsync(state0.data,v.buffers[LIE_GDN_STATE_OUT].data,state0.bytes,cudaMemcpyDeviceToDevice,stream));
        CUDA(cudaMemcpyAsync(conv0.data,v.buffers[LIE_GDN_CONV_OUT].data,conv0.bytes,cudaMemcpyDeviceToDevice,stream));at+=n;
    }
    CUDA(cudaStreamSynchronize(stream));
    for (unsigned i=LIE_GDN_OUTPUT;i<LIE_GDN_BUFFER_COUNT;++i) if (s.bytes[i]) exact(a.buffers[i],chunk.buffers[i],s.bytes[i]);
    /* DECODE saved-prefix replay reconstructs both states, including 0 and all. */
    if (mode==LIE_GDN_DECODE) for (unsigned p=0;p<4;++p) {
        unsigned n=p==0?0:p==1?1:p==2?rows/2:rows;
        lie_cuda_gdn_args replay=view(&a,LIE_GDN_REPLAY,0,n);
        replay.buffers[LIE_GDN_STATE_OUT]=chunk.buffers[LIE_GDN_STATE_OUT];replay.buffers[LIE_GDN_CONV_OUT]=chunk.buffers[LIE_GDN_CONV_OUT];
        submit(&replay);CUDA(cudaStreamSynchronize(stream));guarded(&replay);
        if (n) {
            lie_cuda_gdn_args prefix=view(&a,LIE_GDN_DECODE,0,n);
            prefix.buffers[LIE_GDN_STATE_OUT]=ref.buffers[LIE_GDN_STATE_OUT];prefix.buffers[LIE_GDN_CONV_OUT]=ref.buffers[LIE_GDN_CONV_OUT];
            submit(&prefix);CUDA(cudaStreamSynchronize(stream));
            exact(replay.buffers[LIE_GDN_STATE_OUT],prefix.buffers[LIE_GDN_STATE_OUT],s.bytes[LIE_GDN_STATE_OUT]);
            exact(replay.buffers[LIE_GDN_CONV_OUT],prefix.buffers[LIE_GDN_CONV_OUT],s.bytes[LIE_GDN_CONV_OUT]);
        } else {
            exact(replay.buffers[LIE_GDN_STATE_OUT],a.buffers[LIE_GDN_STATE_IN],s.bytes[LIE_GDN_STATE_OUT]);
            exact(replay.buffers[LIE_GDN_CONV_OUT],a.buffers[LIE_GDN_CONV_IN],s.bytes[LIE_GDN_CONV_IN]);
        }
    }
    /* Recompute before capture because prefix checks overwrite saved scratch. */
    submit(&a);CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpyAsync(chunk.buffers[LIE_GDN_OUTPUT].data,a.buffers[LIE_GDN_OUTPUT].data,s.bytes[LIE_GDN_OUTPUT],cudaMemcpyDeviceToDevice,stream));
    CUDA(cudaMemcpyAsync(chunk.buffers[LIE_GDN_STATE_OUT].data,a.buffers[LIE_GDN_STATE_OUT].data,s.bytes[LIE_GDN_STATE_OUT],cudaMemcpyDeviceToDevice,stream));
    CUDA(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t executable;
    CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));submit(&a);CUDA(cudaStreamEndCapture(stream,&graph));
    CUDA(cudaGraphInstantiate(&executable,graph,0));CUDA(cudaGraphLaunch(executable,stream));CUDA(cudaGraphLaunch(executable,stream));
    CUDA(cudaStreamSynchronize(stream));
    exact(a.buffers[LIE_GDN_OUTPUT],chunk.buffers[LIE_GDN_OUTPUT],s.bytes[LIE_GDN_OUTPUT]);
    exact(a.buffers[LIE_GDN_STATE_OUT],chunk.buffers[LIE_GDN_STATE_OUT],s.bytes[LIE_GDN_STATE_OUT]);
    CUDA(cudaGraphExecDestroy(executable));CUDA(cudaGraphDestroy(graph));
    void *now=readback(a.buffers[LIE_GDN_STATE_IN],s.bytes[LIE_GDN_STATE_IN]);CHECK(!memcmp(now,initial,s.bytes[LIE_GDN_STATE_IN]));free(now);
    now=readback(a.buffers[LIE_GDN_CONV_IN],s.bytes[LIE_GDN_CONV_IN]);CHECK(!memcmp(now,conv,s.bytes[LIE_GDN_CONV_IN]));free(now);free(initial);free(conv);
    printf("{\"scope\":\"synthetic-gpu-deltanet\",\"nv\":%u,\"rows\":%u,\"prefill\":%u,\"state_tolerance_ratio\":%.9g,\"output_tolerance_ratio\":%.9g,\"chunk_exact\":true,\"graph_exact\":true,\"input_immutable\":true,\"guard_zero_exact_and_fault_preserved\":true,\"decode_replay_checked\":%s}\n",nv,rows,mode,sr,yr,mode?"false":"true");fflush(stdout);
    release(&ref);release(&chunk);release(&a);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--gguf-tiled"))convention=LIE_GDN_GGUF_TILED;
    else if(argc!=1) {fprintf(stderr,"Usage: %s [--gguf-tiled]\n",argv[0]);return 2;}
    printf("GDN weight convention: %s\n",convention?"gguf-tiled-folded-a":"tensorfold-grouped-a-log");
    cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));lie_cuda_gdn_launch launch;lie_error e={0};ok(lie_cuda_gdn_prepare(&launch,&e),&e);
    const unsigned rows[]={1,2,7,8,9,33,65};
    for (unsigned nv=24;nv<=48;nv+=24) for (unsigned mode=0;mode<2;++mode) for (unsigned i=0;i<sizeof(rows)/sizeof(*rows);++i) run(nv,rows[i],mode,launch,stream);
    CUDA(cudaStreamDestroy(stream));puts("DeltaNet synthetic GPU checks: PASS");return 0;
}
