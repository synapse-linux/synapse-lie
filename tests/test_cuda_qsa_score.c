/* SPDX-License-Identifier: MIT */
/* Synthetic QSA arithmetic/ownership only; no original model inference. */
#include "lie/cuda_qsa_score.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
#define DRIVER(x) do { CUresult r=(x);if (r!=CUDA_SUCCESS) { const char *m=NULL;cuGetErrorString(r,&m);fprintf(stderr,"Driver at %d: %s\n",__LINE__,m?m:"unknown");exit(4); } } while (0)
extern cudaError_t lie_test_qsa_score_fill(const lie_cuda_qsa_score_args *,unsigned);
extern cudaError_t lie_test_qsa_pool_reference(const lie_cuda_qsa_score_args *);
extern cudaError_t lie_test_qsa_score_reference(const lie_cuda_qsa_score_args *);
extern cudaError_t lie_test_qsa_reference(const lie_cuda_qsa_select_args *,void *);
static cudaStream_t stream;static lie_error error;static CUfunction ref_pool,ref_score;
static void ok(lie_status s) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static lie_cuda_span device(size_t n) { void *p=NULL;if (n) CUDA(cudaMalloc(&p,n));return (lie_cuda_span){p,n}; }
static void drop(lie_cuda_span a) { if (a.data) CUDA(cudaFree(a.data)); }
static void copy(lie_cuda_span a,lie_cuda_span b) { CHECK(a.bytes==b.bytes);CUDA(cudaMemcpyAsync(a.data,b.data,a.bytes,cudaMemcpyDeviceToDevice,stream)); }
static lie_cuda_span sub(lie_cuda_span a,size_t at,size_t n) { CHECK(at+n<=a.bytes);return (lie_cuda_span){(char*)a.data+at,n}; }
static void upload(lie_cuda_span a,const void *p,size_t n) { CHECK(n<=a.bytes);CUDA(cudaMemcpyAsync(a.data,p,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void *readback(lie_cuda_span a) { void *p=malloc(a.bytes);CHECK(p);CUDA(cudaMemcpyAsync(p,a.data,a.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b) {
    CHECK(a.bytes==b.bytes);unsigned char *x=readback(a),*y=readback(b);
    if (memcmp(x,y,a.bytes)) { for (size_t i=0;i<a.bytes;++i) if (x[i]!=y[i]) { fprintf(stderr,"Exact mismatch at byte %zu: %02x vs %02x\n",i,x[i],y[i]);break; }CHECK(0); }free(x);free(y);
}
static void sentinel(lie_cuda_span a) { unsigned char *p=readback(a);for (size_t i=0;i<a.bytes;++i) CHECK(p[i]==0xa5);free(p); }
static void reset(lie_cuda_span a) { CUDA(cudaMemsetAsync(a.data,0xa5,a.bytes,stream)); }
static float fbf(unsigned short x) { unsigned b=(unsigned)x<<16;float v;memcpy(&v,&b,4);return v; }
static double compare_pool(lie_cuda_span a,lie_cuda_span b,unsigned first,unsigned end) {
    unsigned short *x=readback(a),*y=readback(b);double worst=0;
    for (size_t i=0;i<a.bytes/2;++i) {
        if (i<(size_t)first*128 || i>=(size_t)end*128) CHECK(x[i]==y[i]);
        else { double xv=fbf(x[i]),yv=fbf(y[i]),err=fabs(xv-yv),bound=0.0078125*fmax(fabs(yv),0.001)+1e-6;
            if (err>bound) fprintf(stderr,"Pool error %zu: %.9g vs %.9g bound %.9g\n",i,xv,yv,bound);
            CHECK(isfinite(xv) && isfinite(yv) && err<=bound);if (err>worst) worst=err; }
    }free(x);free(y);return worst;
}
static double compare_scores(lie_cuda_qsa_score_args a,lie_cuda_span b,unsigned pos) {
    float *x=readback(a.scores),*y=readback(b);unsigned stride=(a.capacity+3)/4;double worst=0;
    for (unsigned r=0;r<a.rows;++r) for (unsigned k=0;k<stride;++k) {
        size_t i=(size_t)r*stride+k;unsigned complete=(pos+r+1)/4;
        if (complete<=a.budget/4 || k>=complete) CHECK(!memcmp(x+i,y+i,4));
        else { double err=fabs((double)x[i]-y[i]),bound=2e-5+2e-6*fabs(y[i]);CHECK(isfinite(x[i]) && isfinite(y[i]) && err<=bound);if (err>worst) worst=err; }
    }free(x);free(y);return worst;
}
static void statuses(lie_cuda_qsa_score_args a,unsigned pool,unsigned row0) {
    unsigned *p=readback(a.pool_status),*r=readback(a.row_status);CHECK(*p==pool);
    for (unsigned i=0;i<a.rows;++i) { CHECK(r[i]==(i?0:row0)); }
    free(r);free(p);
}
static lie_cuda_qsa_select_args selector(lie_cuda_qsa_score_args a) {
    lie_cuda_qsa_select_args q={.abi_version=1,.struct_bytes=sizeof(q),.rows=a.rows,.capacity=a.capacity,.context=a.context,.budget=a.budget,.ratio=4,.stream=stream,.position=a.position,.scores=a.scores};
    lie_cuda_qsa_select_sizes s;ok(lie_cuda_qsa_select_layout(&q,&s,&error));q.ids=device(s.ids);q.counts=device(s.counts);q.sparse=device(s.sparse);q.status=device(s.status);return q;
}
static void sel_reset(lie_cuda_qsa_select_args q) { reset(q.ids);reset(q.counts);reset(q.sparse);reset(q.status); }
static void sel_drop(lie_cuda_qsa_select_args q) { drop(q.ids);drop(q.counts);drop(q.sparse);drop(q.status); }
static void enqueue(lie_cuda_qsa_score_args a,lie_cuda_qsa_select_args q) { ok(lie_cuda_qsa_score_enqueue(&a,&error));ok(lie_cuda_qsa_select_guarded_enqueue(&q,a.pool_status,a.row_status,&error)); }
static lie_cuda_qsa_score_args pool_descriptor(lie_cuda_qsa_score_args a) { a.queries=a.scores=a.row_status=(lie_cuda_span){0};return a; }
static void split_enqueue(lie_cuda_qsa_score_args a,lie_cuda_qsa_select_args q) {
    lie_cuda_qsa_score_args p=pool_descriptor(a);ok(lie_cuda_qsa_pool_enqueue(&p,&error));
    ok(lie_cuda_qsa_rows_enqueue(&a,&error));ok(lie_cuda_qsa_select_guarded_enqueue(&q,a.pool_status,a.row_status,&error));
}
static void guarded(lie_cuda_qsa_score_args a,lie_cuda_qsa_select_args q,unsigned all,unsigned row0) {
    unsigned *p=readback(q.status);int *c=readback(q.counts),*s=readback(q.sparse);
    for (unsigned i=0;i<a.rows;++i) if (all || (!i && row0)) { CHECK(p[i]&LIE_QSA_UPSTREAM_FAULT);CHECK(!c[i] && !s[i]);sentinel(sub(q.ids,(size_t)i*(a.budget+4)*4,(a.budget+4)*4)); }
    free(p);free(c);free(s);
}
static void fault(lie_cuda_qsa_score_args a,lie_cuda_qsa_select_args q,lie_cuda_span target,unsigned bits,unsigned pool,unsigned row0) {
    void *saved=readback(target);upload(target,&bits,target.bytes);reset(a.scores);sel_reset(q);enqueue(a,q);statuses(a,pool,row0);guarded(a,q,pool,row0);
    if (pool) sentinel(a.scores);
    upload(target,saved,target.bytes);free(saved);
}
static void triton(lie_cuda_qsa_score_args a,lie_cuda_span zero) {
    void *scratch=NULL,*rope=a.position.data,*delta=a.rope_mode==1?a.delta.data:zero.data;
    void *args[]={&a.keys.data,&a.pooled.data,&a.position.data,&a.scale.data,&a.inv_freq.data,&rope,&delta,&a.epsilon,&a.rows,&scratch,&scratch};
    DRIVER(cuLaunchKernel(ref_pool,a.rows/4+2,1,1,32,1,1,0,(CUstream)stream,args,NULL));
}
static void triton_scores(lie_cuda_qsa_score_args a) {
    unsigned stride=(a.capacity+3)/4;void *scratch=NULL;
    void *args[]={&a.queries.data,&a.pooled.data,&a.position.data,&a.scores.data,&stride,&scratch,&scratch};
    DRIVER(cuLaunchKernel(ref_score,a.rows,((a.context+3)/4+63)/64,1,128,1,1,256,(CUstream)stream,args,NULL));
}
static void run(unsigned capacity,unsigned rows,unsigned pos,unsigned mode,unsigned seed) {
    lie_cuda_qsa_score_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.capacity=capacity,.context=capacity,.budget=2048,.rope_mode=mode,.section_h=11,.section_w=10,.epsilon=1e-6f,.stream=stream};
    lie_cuda_qsa_score_sizes z;ok(lie_cuda_qsa_score_layout(&a,&z,&error));
    lie_cuda_span *spans[]={&a.position,&a.keys,&a.pooled,&a.queries,&a.scale,&a.inv_freq,&a.rope,&a.delta,&a.scores,&a.pool_status,&a.row_status};
    size_t sizes[]={z.position,z.keys,z.pooled,z.queries,z.scale,z.inv_freq,z.rope,z.delta,z.scores,z.pool_status,z.row_status};
    for (unsigned i=0;i<11;++i) *spans[i]=device(sizes[i]);
    upload(a.position,&pos,4);int delta=117;if (mode==1) upload(a.delta,&delta,4);
    CUDA(lie_test_qsa_score_fill(&a,seed));lie_cuda_span initial=device(z.pooled);copy(initial,a.pooled);
    lie_cuda_qsa_score_args ref=a;ref.pooled=device(z.pooled);ref.scores=device(z.scores);copy(ref.pooled,initial);reset(ref.scores);
    lie_cuda_span zero=device(4);CUDA(cudaMemsetAsync(zero.data,0,4,stream));
    lie_cuda_qsa_select_args q=selector(a),qr=selector(a);lie_cuda_span heap=device((size_t)rows*(a.budget/4)*8);
    reset(a.scores);sel_reset(q);enqueue(a,q);statuses(a,0,0);
    CUDA(lie_test_qsa_pool_reference(&ref));double pe=compare_pool(a.pooled,ref.pooled,pos/4,(pos+rows)/4);
    /* Score error is isolated from the preceding pool's BF16 quantization. */
    copy(ref.pooled,a.pooled);CUDA(lie_test_qsa_score_reference(&ref));double se=compare_scores(a,ref.scores,pos);
    if (mode!=2) { copy(ref.pooled,initial);triton(ref,zero);exact(a.pooled,ref.pooled); }
    copy(ref.pooled,a.pooled);reset(ref.scores);triton_scores(ref);exact(a.scores,ref.scores);
    sel_reset(qr);CUDA(lie_test_qsa_reference(&qr,heap.data));exact(q.ids,qr.ids);exact(q.counts,qr.counts);exact(q.sparse,qr.sparse);exact(q.status,qr.status);
    lie_cuda_span baseline=device(z.scores),pooled=device(z.pooled);copy(baseline,a.scores);copy(pooled,a.pooled);
    /* Original prompt decomposition: pool the complete piece once, then
     * score its windows to their individual ends. Padding/dense rows and
     * the pool status are retained through every subsequent consumer. */
    lie_cuda_qsa_score_args piece=pool_descriptor(a);lie_cuda_span partpos=device(4);
    copy(a.pooled,initial);reset(a.scores);reset(a.row_status);
    ok(lie_cuda_qsa_pool_guarded_enqueue(&piece,zero,&error));sentinel(a.scores);sentinel(a.row_status);exact(a.pooled,pooled);
    for(unsigned at=0;at<rows;) {
        unsigned n=at?7:1;if(n>rows-at)n=rows-at;unsigned p=pos+at;upload(partpos,&p,4);
        lie_cuda_qsa_score_args part=a;part.position=partpos;part.rows=n;part.context=p+n;
        part.queries=sub(a.queries,(size_t)at*1024,(size_t)n*1024);
        part.scores=sub(a.scores,(size_t)at*z.blocks*4,(size_t)n*z.blocks*4);part.row_status=sub(a.row_status,at*4,n*4);
        ok(lie_cuda_qsa_rows_guarded_enqueue(&part,zero,&error));statuses(part,0,0);at+=n;
    }
    exact(a.scores,baseline);exact(a.pooled,pooled);
    unsigned refused=1;upload(zero,&refused,4);reset(a.scores);
    ok(lie_cuda_qsa_rows_guarded_enqueue(&a,zero,&error));sentinel(a.scores);
    unsigned *flags=readback(a.row_status);for(unsigned i=0;i<rows;++i)CHECK(flags[i]==LIE_QSA_POOL_UPSTREAM);free(flags);
    flags=readback(a.pool_status);CHECK(!*flags);free(flags);refused=0;upload(zero,&refused,4);
    refused=LIE_QSA_POOL_NUMERIC;upload(a.pool_status,&refused,4);
    for(unsigned replay=0;replay<2;++replay) {
        reset(a.scores);ok(lie_cuda_qsa_rows_enqueue(&a,&error));statuses(a,LIE_QSA_POOL_NUMERIC,0);sentinel(a.scores);
    }
    ok(lie_cuda_qsa_pool_enqueue(&piece,&error));refused=0xffffffffu;upload(a.position,&refused,4);reset(a.scores);
    ok(lie_cuda_qsa_rows_enqueue(&a,&error));sentinel(a.scores);
    flags=readback(a.row_status);for(unsigned i=0;i<rows;++i)CHECK(flags[i]==LIE_QSA_POOL_POSITION);free(flags);
    flags=readback(a.pool_status);CHECK(!*flags);free(flags);upload(a.position,&pos,4);
    cudaGraph_t split_graph;cudaGraphExec_t split_exec;CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));split_enqueue(a,q);
    CUDA(cudaStreamEndCapture(stream,&split_graph));CUDA(cudaGraphInstantiate(&split_exec,split_graph,0));
    copy(a.pooled,initial);reset(a.scores);sel_reset(q);CUDA(cudaGraphLaunch(split_exec,stream));CUDA(cudaGraphLaunch(split_exec,stream));
    exact(a.scores,baseline);exact(a.pooled,pooled);exact(q.ids,qr.ids);statuses(a,0,0);
    refused=0xffffffffu;upload(a.position,&refused,4);reset(a.scores);sel_reset(q);CUDA(cudaGraphLaunch(split_exec,stream));
    statuses(a,LIE_QSA_POOL_POSITION,0);guarded(a,q,1,0);sentinel(a.scores);upload(a.position,&pos,4);
    reset(a.scores);sel_reset(q);CUDA(cudaGraphLaunch(split_exec,stream));statuses(a,0,0);exact(a.scores,baseline);exact(q.ids,qr.ids);
    CUDA(cudaGraphExecDestroy(split_exec));CUDA(cudaGraphDestroy(split_graph));
    /* Incomplete chunk starts read absolute cached rotary history, not row -1. */
    copy(a.pooled,initial);reset(a.scores);
    for (unsigned at=0;at<rows;) {
        unsigned n=at?7:1;if (n>rows-at) n=rows-at;unsigned p=pos+at;upload(partpos,&p,4);lie_cuda_qsa_score_args part=a;part.position=partpos;part.rows=n;
        part.queries=sub(a.queries,(size_t)at*1024,(size_t)n*1024);part.scores=sub(a.scores,(size_t)at*z.blocks*4,(size_t)n*z.blocks*4);part.row_status=sub(a.row_status,at*4,n*4);
        ok(lie_cuda_qsa_score_enqueue(&part,&error));statuses(part,0,0);at+=n;
    }
    exact(a.pooled,pooled);exact(a.scores,baseline);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamSynchronize(stream));CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));enqueue(a,q);CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    copy(a.pooled,initial);reset(a.scores);sel_reset(q);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));exact(a.pooled,pooled);exact(a.scores,baseline);exact(q.ids,qr.ids);statuses(a,0,0);
    unsigned bad=0xffffffffu;upload(a.position,&bad,4);reset(a.scores);sel_reset(q);CUDA(cudaGraphLaunch(exec,stream));statuses(a,LIE_QSA_POOL_POSITION,0);guarded(a,q,1,0);sentinel(a.scores);upload(a.position,&pos,4);
    if ((pos+rows)/4>pos/4) {
        fault(a,q,sub(a.keys,(size_t)(pos/4*4)*128*2,2),0x7fc0,LIE_QSA_POOL_NUMERIC,0);
        fault(a,q,sub(a.scale,0,4),0x7f800000,LIE_QSA_POOL_NUMERIC,0);
        fault(a,q,sub(a.inv_freq,0,4),0x7fc00000,LIE_QSA_POOL_NUMERIC,0);
        if (mode==1) fault(a,q,a.delta,0x7fffffff,LIE_QSA_POOL_ROTARY,0);
        if (mode==2) fault(a,q,sub(a.rope,(size_t)(pos/4*4)*12,4),0xffffffff,LIE_QSA_POOL_ROTARY,0);
    }
    if ((pos+1)/4>a.budget/4) fault(a,q,sub(a.queries,0,2),0x7f80,0,LIE_QSA_DOT_NUMERIC);
    /* Poison prefix key consumed by every sparse row: per-row faults and guard. */
    if ((pos+1)/4>a.budget/4) {
        lie_cuda_span target=sub(a.pooled,0,2);void *save=readback(target);unsigned short nan=0x7fc0;upload(target,&nan,2);reset(a.scores);sel_reset(q);enqueue(a,q);
        unsigned *r=readback(a.row_status);for (unsigned i=0;i<rows;++i) CHECK(r[i]==LIE_QSA_DOT_NUMERIC);free(r);guarded(a,q,1,0);upload(target,save,2);free(save);
    }
    reset(a.scores);sel_reset(q);CUDA(cudaGraphLaunch(exec,stream));statuses(a,0,0);exact(a.scores,baseline);exact(a.pooled,pooled);exact(q.ids,qr.ids);
    printf("{\"scope\":\"qsa-pool-score-synthetic\",\"capacity\":%u,\"rows\":%u,\"position\":%u,\"rotary_mode\":%u,\"seed\":%u,\"pool_fp64_max_abs\":%.9g,\"score_fp64_max_abs\":%.9g,\"reference_pool_exact\":%s,\"reference_scores_exact\":true,\"selection_exact\":true,\"chunk_graph_exact\":true,\"faults_checked\":true,\"split_pool_windows_exact\":true,\"retained_pool_status\":true,\"rows_guard_checked\":true,\"split_graph_replay_checked\":true}\n",capacity,rows,pos,mode,seed,pe,se,mode==2?"null":"true");fflush(stdout);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));sel_drop(q);sel_drop(qr);drop(heap);drop(partpos);drop(zero);drop(initial);drop(pooled);drop(baseline);drop(ref.pooled);drop(ref.scores);for (unsigned i=0;i<11;++i) drop(*spans[i]);
}
int main(int argc,char **argv) {
    CHECK(argc==4 && (!strcmp(argv[1],"small") || !strcmp(argv[1],"long") || !strcmp(argv[1],"stress")));CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));CUmodule poolmod,scoremod;
    DRIVER(cuModuleLoad(&poolmod,argv[2]));DRIVER(cuModuleLoad(&scoremod,argv[3]));DRIVER(cuModuleGetFunction(&ref_pool,poolmod,"_pool"));DRIVER(cuModuleGetFunction(&ref_score,scoremod,"_scores"));
    if (!strcmp(argv[1],"small")) {
        run(64,1,0,0,1);run(64,7,1,0,0);for (unsigned mode=0;mode<3;++mode) { run(4096,7,2046,mode,1);run(16384,33,16351,mode,2); }
    } else if (!strcmp(argv[1],"stress")) {
        for (unsigned mode=0;mode<3;++mode) run(16384,7,16377,mode,5);
    } else {
        for (unsigned mode=0;mode<3;++mode) { run(262144,33,262111,mode,3);run(1048576,7,1048569,mode,4); }
    }
    DRIVER(cuModuleUnload(poolmod));DRIVER(cuModuleUnload(scoremod));CUDA(cudaStreamDestroy(stream));puts("CUDA QSA pool and scores: PASS (NOT MODEL QUALITY OR PERFORMANCE)");return 0;
}
