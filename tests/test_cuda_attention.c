/* SPDX-License-Identifier: MIT */
/* Synthetic attention/cache qualification; no model inference or throughput claim. */
#include "lie/cuda_attention.h"
#include "lie/cuda_qsa.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t e=(x);if (e!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(e));exit(3); } } while (0)
#define DRIVER(x) do { CUresult e=(x);if (e!=CUDA_SUCCESS) { const char *m=NULL;cuGetErrorString(e,&m);fprintf(stderr,"Driver at %d: %s\n",__LINE__,m?m:"unknown");exit(4); } } while (0)
extern cudaError_t lie_test_attention_fill(const lie_cuda_attention_args *,const lie_cuda_attn_gate_args *,unsigned);
extern cudaError_t lie_test_attention_oracle(const lie_cuda_attention_args *);
extern cudaError_t lie_test_attention_compare(const void *,const void *,size_t,void *,cudaStream_t);
extern cudaError_t lie_test_attention_scores(void *,unsigned,unsigned,cudaStream_t);
static cudaStream_t stream;static lie_error error;static CUfunction reference[3];static lie_cuda_span comparison;
static void ok(lie_status s) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static lie_cuda_span device(size_t n) { void *p=NULL;if (n) CUDA(cudaMalloc(&p,n));return (lie_cuda_span){p,n}; }
static void drop(lie_cuda_span a) { if (a.data) CUDA(cudaFree(a.data)); }
static void reset(lie_cuda_span a) { if (a.data) CUDA(cudaMemsetAsync(a.data,0xa5,a.bytes,stream)); }
static void zero(lie_cuda_span a) { if (a.data) CUDA(cudaMemsetAsync(a.data,0,a.bytes,stream)); }
static void copy(lie_cuda_span a,lie_cuda_span b) { CHECK(a.bytes==b.bytes);if (a.data) CUDA(cudaMemcpyAsync(a.data,b.data,a.bytes,cudaMemcpyDeviceToDevice,stream)); }
static lie_cuda_span sub(lie_cuda_span a,size_t at,size_t n) { CHECK(at+n<=a.bytes);return (lie_cuda_span){(char*)a.data+at,n}; }
static void upload(lie_cuda_span a,const void *p,size_t n) { CHECK(n<=a.bytes);CUDA(cudaMemcpyAsync(a.data,p,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void *readback(lie_cuda_span a) { void *p=malloc(a.bytes);CHECK(p);CUDA(cudaMemcpyAsync(p,a.data,a.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static unsigned status(lie_cuda_span a) { unsigned *v=readback(a);unsigned r=*v;free(v);return r; }
static void equal(lie_cuda_span a,lie_cuda_span b,const char *label) {
    CHECK(a.bytes==b.bytes);if (!a.data) return;unsigned long long initial[2]={~0ull,0};upload(comparison,initial,sizeof(initial));
    CUDA(lie_test_attention_compare(a.data,b.data,a.bytes,comparison.data,stream));unsigned long long *out=readback(comparison);
    if (out[1]) {
        fprintf(stderr,"%s: mismatch byte %llu, %llu differing bytes\n",label,out[0],out[1]);
        size_t at=(size_t)out[0]/4*4,bytes=a.bytes-at<32?a.bytes-at:32;float *x=readback(sub(a,at,bytes)),*y=readback(sub(b,at,bytes));
        for (unsigned i=0;i<bytes/4;++i) fprintf(stderr,"  word %zu: %.9g / %.9g\n",at/4+i,x[i],y[i]);
        free(x);free(y);
    }
    CHECK(!out[1]);free(out);
}
static void untouched(lie_cuda_span a) { unsigned char *p=readback(a);for (size_t i=0;i<a.bytes;++i) CHECK(p[i]==0xa5);free(p); }
static float bf(unsigned short bits) { unsigned u=(unsigned)bits<<16;float x;memcpy(&x,&u,4);return x; }
static float approximate(lie_cuda_span a,lie_cuda_span b) {
    unsigned short *x=readback(a),*y=readback(b);float peak=0;
    for (size_t i=0;i<a.bytes/2;++i) { float d=fabsf(bf(x[i])-bf(y[i]));peak=fmaxf(peak,d);if (!(d<=0.015625f*fabsf(bf(y[i]))+0.0001f)) fprintf(stderr,"Oracle at %zu: %.9g vs %.9g\n",i,bf(x[i]),bf(y[i]));CHECK(isfinite(d) && d<=0.015625f*fabsf(bf(y[i]))+0.0001f); }
    free(x);free(y);return peak;
}
static void outputs(lie_cuda_attention_args *a,lie_cuda_attention_sizes s) {
    a->partial_o=device(s.partial_o);a->partial_m=device(s.partial_m);a->partial_l=device(s.partial_l);a->out=device(s.out);a->plan_status=device(s.plan_status);a->chunk_status=device(s.chunk_status);a->status=device(4);
}
static void clear(lie_cuda_attention_args a,lie_cuda_attn_gate_args g) { reset(a.partial_o);reset(a.partial_m);reset(a.partial_l);reset(a.out);reset(g.out);reset(g.sums); }
static void free_outputs(lie_cuda_attention_args a) { lie_cuda_span p[]={a.partial_o,a.partial_m,a.partial_l,a.out,a.plan_status,a.chunk_status,a.status};for (unsigned i=0;i<7;++i) drop(p[i]); }
static void compiled(lie_cuda_attention_args a) {
    void *scratch=NULL;void *params[]={&a.q.data,&a.k.data,&a.v.data,&a.k_scales.data,&a.v_scales.data,&a.position.data,&a.partial_o.data,&a.partial_m.data,&a.partial_l.data,&a.ids.data,&a.counts.data,&a.sparse.data,&scratch,&scratch};
    unsigned chunks=((a.context<2051?a.context:2051)+511)/512;DRIVER(cuLaunchKernel(reference[0],a.rows,2,chunks,128,1,1,24576,(CUstream)stream,params,NULL));
    void *merge[]={&a.partial_o.data,&a.partial_m.data,&a.partial_l.data,&a.position.data,&a.out.data,&a.counts.data,&a.sparse.data,&scratch,&scratch};
    DRIVER(cuLaunchKernel(reference[1],a.rows,2,1,128,1,1,4096,(CUstream)stream,merge,NULL));
}
static void compiled_gate(lie_cuda_attn_gate_args g) {
    void *scratch=NULL;void *params[]={&g.input.data,&g.projected.data,&g.out.data,&g.sums.data,&scratch,&scratch};
    DRIVER(cuLaunchKernel(reference[2],g.rows,24,1,64,1,1,32,(CUstream)stream,params,NULL));
}
static void equal_outputs(lie_cuda_attention_args a,lie_cuda_attention_args b,int partial) {
    if (partial) { equal(a.partial_m,b.partial_m,"partial M");equal(a.partial_l,b.partial_l,"partial L");equal(a.partial_o,b.partial_o,"partial O"); }
    equal(a.out,b.out,"attention output");
}
static void fault(cudaGraphExec_t graph,lie_cuda_attention_args a,lie_cuda_attn_gate_args g,lie_cuda_span point,unsigned value,unsigned expected) {
    void *saved=readback(point);upload(point,&value,point.bytes);clear(a,g);CUDA(cudaGraphLaunch(graph,stream));
    CHECK(status(a.status)==expected && status(g.status)==LIE_ATTN_GATE_UPSTREAM);
    untouched(sub(a.out,0,6144*2));untouched(g.out);untouched(g.sums);upload(point,saved,point.bytes);free(saved);
}
static void run(unsigned cap,unsigned rows,unsigned pos,unsigned bits,unsigned seed) {
    lie_cuda_attention_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.capacity=cap,.context=cap,.bits=bits,.stream=stream};lie_cuda_attention_sizes s;ok(lie_cuda_attention_layout(&a,&s,&error));
    a.position=device(4);a.q=device(s.q);a.k=device(s.k);a.v=device(s.v);a.k_scales=device(s.k_scales);a.v_scales=device(s.v_scales);a.ids=device(s.ids);a.counts=device(s.counts);a.sparse=device(s.sparse);a.prep_status=device(4);a.selection_status=device(s.selection_status);outputs(&a,s);
    lie_cuda_attn_gate_args g={.abi_version=1,.struct_bytes=sizeof(g),.rows=rows,.stream=stream,.input=a.out,.upstream_status=a.status};lie_cuda_attn_gate_sizes z;ok(lie_cuda_attn_gate_layout(&g,&z,&error));
    g.projected=device(z.projected);g.out=device(z.out);g.sums=device(z.sums);g.status=device(4);
    upload(a.position,&pos,4);zero(a.prep_status);CUDA(lie_test_attention_fill(&a,&g,seed));reset(a.ids);
    lie_cuda_qsa_select_args sel={.abi_version=1,.struct_bytes=sizeof(sel),.rows=rows,.capacity=cap,.context=cap,.budget=2048,.ratio=4,.stream=stream,.position=a.position,.ids=a.ids,.counts=a.counts,.sparse=a.sparse,.status=a.selection_status};
    lie_cuda_qsa_select_sizes ss;ok(lie_cuda_qsa_select_layout(&sel,&ss,&error));sel.scores=device(ss.scores);CUDA(lie_test_attention_scores(sel.scores.data,rows,(cap+3)/4,stream));ok(lie_cuda_qsa_select_enqueue(&sel,&error));
    unsigned *flags=readback(a.selection_status);for (unsigned i=0;i<rows;++i) CHECK(!flags[i]);free(flags);
    lie_cuda_span immutable[]={a.q,a.k,a.v,a.k_scales,a.v_scales,g.projected},saved[6];
    for (unsigned i=0;i<6;++i) { saved[i]=device(immutable[i].bytes);copy(saved[i],immutable[i]); }
    lie_cuda_attention_args ref=a;outputs(&ref,s);lie_cuda_attn_gate_args gr=g;gr.input=ref.out;gr.out=device(z.out);gr.sums=device(z.sums);gr.status=device(4);
    clear(a,g);clear(ref,gr);ok(lie_cuda_attention_enqueue(&a,&error));CHECK(!status(a.status));
    float peak=0;if (bits) { compiled(ref);equal_outputs(a,ref,1); }else { CUDA(lie_test_attention_oracle(&ref));peak=approximate(a.out,ref.out);copy(ref.out,a.out); }
    ok(lie_cuda_attn_gate_enqueue(&g,&error));CHECK(!status(g.status));compiled_gate(gr);equal(g.out,gr.out,"gated output");equal(g.sums,gr.sums,"gate sums");
    // Row batching and graph replay must preserve exact bits, including masks.
    lie_cuda_span partpos=device(4);clear(a,g);
    for (unsigned at=0;at<rows;) {
        unsigned count=at?7:1;if (count>rows-at) count=rows-at;unsigned p=pos+at;upload(partpos,&p,4);
        lie_cuda_attention_args part=a;part.rows=count;part.position=partpos;
        part.q=sub(a.q,(size_t)at*12288,(size_t)count*12288);part.out=sub(a.out,(size_t)at*12288,(size_t)count*12288);
        part.ids=sub(a.ids,(size_t)at*8208,(size_t)count*8208);part.counts=sub(a.counts,at*4,count*4);part.sparse=sub(a.sparse,at*4,count*4);part.selection_status=sub(a.selection_status,at*4,count*4);
        part.partial_o=sub(a.partial_o,(size_t)at*122880,(size_t)count*122880);part.partial_m=sub(a.partial_m,at*480,count*480);part.partial_l=sub(a.partial_l,at*480,count*480);
        part.plan_status=sub(a.plan_status,at*4,count*4);part.chunk_status=sub(a.chunk_status,at*4,count*4);ok(lie_cuda_attention_enqueue(&part,&error));CHECK(!status(a.status));at+=count;
    }
    equal_outputs(a,ref,bits!=0);cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamSynchronize(stream));CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_attention_enqueue(&a,&error));ok(lie_cuda_attn_gate_enqueue(&g,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    clear(a,g);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status) && !status(g.status));equal_outputs(a,ref,bits!=0);equal(g.out,gr.out,"graph gate");equal(g.sums,gr.sums,"graph sums");
    fault(exec,a,g,a.position,0xffffffffu,LIE_ATTENTION_POSITION);
    fault(exec,a,g,a.position,cap-rows+1,LIE_ATTENTION_POSITION);
    fault(exec,a,g,a.prep_status,1,LIE_ATTENTION_UPSTREAM);
    fault(exec,a,g,sub(a.selection_status,0,4),2,LIE_ATTENTION_UPSTREAM);
    fault(exec,a,g,sub(a.counts,0,4),0xffffffffu,LIE_ATTENTION_SELECTION);
    fault(exec,a,g,sub(a.sparse,0,4),2,LIE_ATTENTION_SELECTION);
    if ((pos+1)/4>512) {
        fault(exec,a,g,sub(a.ids,0,4),0x7fffffffu,LIE_ATTENTION_SELECTION);
        fault(exec,a,g,sub(a.ids,4,4),0,LIE_ATTENTION_SELECTION);
        if ((pos+1)%4) fault(exec,a,g,sub(a.ids,2048*4,4),0,LIE_ATTENTION_SELECTION);
    }
    fault(exec,a,g,sub(a.q,0,2),0x7fc0,LIE_ATTENTION_NUMERIC);
    unsigned key=0;if ((pos+1)/4>512) { int *ids=readback(sub(a.ids,0,4));key=(unsigned)*ids;free(ids); }
    if (bits) {
        fault(exec,a,g,sub(a.k_scales,(size_t)key*32,2),0x7e00,LIE_ATTENTION_NUMERIC);
        fault(exec,a,g,sub(a.v_scales,(size_t)key*32,2),0xbc00,LIE_ATTENTION_NUMERIC);
    } else {
        fault(exec,a,g,sub(a.k,(size_t)key*1024,2),0x7f80,LIE_ATTENTION_NUMERIC);
        fault(exec,a,g,sub(a.v,(size_t)key*1024,2),0x7fc0,LIE_ATTENTION_NUMERIC);
    }
    lie_cuda_span point=sub(g.projected,512,2);void *old=readback(point);unsigned short nan=0x7fc0;upload(point,&nan,2);clear(a,g);CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status) && status(g.status)==LIE_ATTN_GATE_NUMERIC);untouched(sub(g.out,0,512));upload(point,old,2);free(old);
    clear(a,g);CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status) && !status(g.status));equal_outputs(a,ref,bits!=0);equal(g.out,gr.out,"recovered gate");
    // Poison an unread future slot, or an unselected block for a single row.
    unsigned ignored=pos+rows;
    if (ignored==cap && rows==1 && (pos+1)/4>512) {
        int *ids=readback(a.ids);ignored=0;unsigned at=0;
        while (at<2048 && (unsigned)ids[at]==ignored) { ++at;++ignored; }
        free(ids);
    }
    if (ignored<cap) {
        lie_cuda_span unused=bits?sub(a.k_scales,(size_t)ignored*32,2):sub(a.k,(size_t)ignored*1024,2);
        void *saved_unused=readback(unused);unsigned short poison=bits?0x7e00:0x7fc0;upload(unused,&poison,2);clear(a,g);CUDA(cudaGraphLaunch(exec,stream));
        CHECK(!status(a.status) && !status(g.status));equal_outputs(a,ref,bits!=0);upload(unused,saved_unused,2);free(saved_unused);
    }
    // Selection, attention and gate are captured together: faults remain on
    // the device and suppress downstream publication without an intervening wait.
    cudaGraph_t pipeline;cudaGraphExec_t pipe;CUDA(cudaStreamSynchronize(stream));CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_qsa_select_enqueue(&sel,&error));ok(lie_cuda_attention_enqueue(&a,&error));ok(lie_cuda_attn_gate_enqueue(&g,&error));
    CUDA(cudaStreamEndCapture(stream,&pipeline));CUDA(cudaGraphInstantiate(&pipe,pipeline,0));clear(a,g);CUDA(cudaGraphLaunch(pipe,stream));CHECK(!status(a.status) && !status(g.status));equal_outputs(a,ref,bits!=0);
    if ((pos+1)/4>512) {
        lie_cuda_span score=sub(sel.scores,0,4);void *saved_score=readback(score);unsigned snan=0x7fc00000u;upload(score,&snan,4);clear(a,g);CUDA(cudaGraphLaunch(pipe,stream));
        CHECK(status(a.selection_status)==LIE_QSA_SCORE_FAULT && status(a.status)==LIE_ATTENTION_UPSTREAM && status(g.status)==LIE_ATTN_GATE_UPSTREAM);
        untouched(sub(a.out,0,12288));untouched(g.out);upload(score,saved_score,4);free(saved_score);CUDA(cudaGraphLaunch(pipe,stream));CHECK(!status(a.status) && !status(g.status));equal_outputs(a,ref,bits!=0);
    }
    CUDA(cudaGraphExecDestroy(pipe));CUDA(cudaGraphDestroy(pipeline));
    // Borrowed cache views need only the public four-byte alignment. Preserve
    // the aligned reference inputs, and compare the vector-load fallback exactly.
    lie_cuda_span ku=device(a.k.bytes+4),vu=device(a.v.bytes+4);
    lie_cuda_attention_args unaligned=a;unaligned.k=sub(ku,4,a.k.bytes);unaligned.v=sub(vu,4,a.v.bytes);
    copy(unaligned.k,a.k);copy(unaligned.v,a.v);clear(a,g);
    ok(lie_cuda_attention_enqueue(&unaligned,&error));CHECK(!status(a.status));equal_outputs(a,ref,bits!=0);
    drop(ku);drop(vu);
    for (unsigned i=0;i<6;++i) { equal(immutable[i],saved[i],"immutable input/cache");drop(saved[i]); }
    printf("PASS attention bits=%u cap=%u rows=%u position=%u seed=%u oracle_max_abs=%.9g graph/fault/cache\n",bits,cap,rows,pos,seed,peak);fflush(stdout);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));drop(partpos);drop(sel.scores);free_outputs(ref);drop(gr.out);drop(gr.sums);drop(gr.status);free_outputs(a);
    lie_cuda_span inputs[]={a.position,a.q,a.k,a.v,a.k_scales,a.v_scales,a.ids,a.counts,a.sparse,a.prep_status,a.selection_status,g.projected,g.out,g.sums,g.status};for (unsigned i=0;i<15;++i) drop(inputs[i]);
}
int main(int argc,char **argv) {
    CHECK(argc==5);CUDA(cudaSetDevice(0));CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));comparison=device(16);CUmodule modules[3];const char *names[]={"_chunks","_merge","_attn_gate"};
    for (unsigned i=0;i<3;++i) { DRIVER(cuModuleLoad(&modules[i],argv[i+2]));DRIVER(cuModuleGetFunction(&reference[i],modules[i],names[i])); }
    if (!strcmp(argv[1],"small")) {
        run(1,1,0,8,1);run(512,33,479,8,2);
        run(4096,1,0,8,0);run(4096,7,57,8,1);run(4096,33,497,8,2);run(4096,7,2045,8,3);run(4096,33,2047,8,4);run(4096,7,4089,8,5);
        run(4096,1,0,0,0);run(4096,7,57,0,1);run(4096,7,2045,0,3);run(4096,1,4095,0,4);
    } else if (!strcmp(argv[1],"long")) {
        run(262144,1,131071,8,1);run(262144,7,262137,8,2);run(1048576,1,1048575,8,3);run(1048576,33,1048543,8,4);run(262144,1,262143,0,5);
    } else if (!strcmp(argv[1],"profile")) {
        run(16384,256,8192,8,7);
    } else CHECK(0);
    drop(comparison);for (unsigned i=0;i<3;++i) DRIVER(cuModuleUnload(modules[i]));CUDA(cudaStreamDestroy(stream));puts("CUDA attention synthetic suites: PASS");return 0;
}
