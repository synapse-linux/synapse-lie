/* SPDX-License-Identifier: MIT */
/* Synthetic projected rows; no original-weight inference or performance. */
#include "lie/cuda_attn_prep.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t e=(x);if (e!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(e));exit(3); } } while (0)
#define DRIVER(x) do { CUresult e=(x);if (e!=CUDA_SUCCESS) { const char *m=NULL;cuGetErrorString(e,&m);fprintf(stderr,"Driver at %d: %s\n",__LINE__,m?m:"unknown");exit(4); } } while (0)
extern cudaError_t lie_test_attn_fill(const lie_cuda_attn_prep_args *,unsigned);
extern cudaError_t lie_test_attn_reference(const lie_cuda_attn_prep_args *);
extern cudaError_t lie_test_attn_compare(const void *,const void *,size_t,size_t,size_t,int,void *,cudaStream_t);
static cudaStream_t stream;static lie_error error;static CUfunction reference[3];static lie_cuda_span comparison;
static void ok(lie_status s) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static lie_cuda_span device(size_t n) { void *p=NULL;if (n) CUDA(cudaMalloc(&p,n));return (lie_cuda_span){p,n}; }
static void drop(lie_cuda_span a) { if (a.data) CUDA(cudaFree(a.data)); }
static void reset(lie_cuda_span a) { if (a.data) CUDA(cudaMemsetAsync(a.data,0xa5,a.bytes,stream)); }
static void copy(lie_cuda_span a,lie_cuda_span b) { CHECK(a.bytes==b.bytes);if (a.data) CUDA(cudaMemcpyAsync(a.data,b.data,a.bytes,cudaMemcpyDeviceToDevice,stream)); }
static lie_cuda_span sub(lie_cuda_span a,size_t at,size_t n) { CHECK(at+n<=a.bytes);return (lie_cuda_span){(char*)a.data+at,n}; }
static void upload(lie_cuda_span a,const void *p,size_t n) { CHECK(n<=a.bytes);CUDA(cudaMemcpyAsync(a.data,p,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void *readback(lie_cuda_span a) { void *p=malloc(a.bytes);CHECK(p);CUDA(cudaMemcpyAsync(p,a.data,a.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static unsigned status(lie_cuda_span a) { unsigned *v=readback(a);unsigned r=*v;free(v);return r; }
static float equal(lie_cuda_span a,lie_cuda_span b,size_t lo,size_t hi,int approx,const char *label) {
    CHECK(a.bytes==b.bytes);if (!a.data) return 0;unsigned long long initial[3]={~0ull,0,0};upload(comparison,initial,sizeof(initial));
    CUDA(lie_test_attn_compare(a.data,b.data,a.bytes,lo,hi,approx,comparison.data,stream));unsigned long long *out=readback(comparison);
    if (out[1]) { unsigned *x=readback(sub(a,out[0],4)),*y=readback(sub(b,out[0],4));fprintf(stderr,"%s: mismatch byte %llu, %08x vs %08x, %llu words\n",label,out[0],*x,*y,out[1]);free(x);free(y); }
    CHECK(!out[1]);float peak;memcpy(&peak,out+2,4);free(out);return peak;
}
static void allocate_outputs(lie_cuda_attn_prep_args *a,lie_cuda_attn_prep_sizes s) {
    a->q=device(s.q);a->k=device(s.k);a->v=device(s.v);a->k_scales=device(s.k_scales);a->v_scales=device(s.v_scales);a->iq=device(s.iq);a->index_keys=device(s.index_keys);a->status=device(4);
}
static void reset_outputs(lie_cuda_attn_prep_args a) {
    lie_cuda_span spans[]={a.q,a.k,a.v,a.k_scales,a.v_scales,a.iq,a.index_keys,a.status};for (unsigned i=0;i<8;++i) reset(spans[i]);
}
static void release_outputs(lie_cuda_attn_prep_args a) {
    lie_cuda_span spans[]={a.q,a.k,a.v,a.k_scales,a.v_scales,a.iq,a.index_keys,a.status};for (unsigned i=0;i<8;++i) drop(spans[i]);
}
static float equal_outputs(lie_cuda_attn_prep_args a,lie_cuda_attn_prep_args b,unsigned pos,int approx) {
    lie_cuda_span x[]={a.q,a.k,a.v,a.k_scales,a.v_scales,a.iq,a.index_keys},y[]={b.q,b.k,b.v,b.k_scales,b.v_scales,b.iq,b.index_keys};
    const char *names[]={"Q","K","V","K scales","V scales","IQ","raw index K"};float peak=0;
    for (unsigned i=0;i<7;++i) {
        size_t lo=0,hi=x[i].bytes;if (i==1) { lo=(size_t)pos*512*2;hi=(size_t)(pos+a.rows)*512*2; }
        float v=equal(x[i],y[i],lo,hi,approx && (i==0 || i==1 || i==5),names[i]);if (v>peak) peak=v;
    }return peak;
}
static void copy_outputs(lie_cuda_attn_prep_args a,lie_cuda_attn_prep_args b) {
    lie_cuda_span x[]={a.q,a.k,a.v,a.k_scales,a.v_scales,a.iq,a.index_keys},y[]={b.q,b.k,b.v,b.k_scales,b.v_scales,b.iq,b.index_keys};for (unsigned i=0;i<7;++i) copy(x[i],y[i]);
}
static void compiled(lie_cuda_attn_prep_args a,unsigned pos) {
    void *rope=a.rope_mode==2?(char*)a.rope.data+(size_t)pos*12:a.position.data,*delta=a.rope_mode==1?a.delta.data:a.position.data,*scratch=NULL;
    void *args[]={&a.projected.data,&a.position.data,&a.q_scale.data,&a.k_scale.data,&a.i_scale.data,&a.inv_freq.data,&a.q.data,&a.k.data,&a.v.data,&a.k_scales.data,&a.v_scales.data,&a.iq.data,&a.index_keys.data,&rope,&delta,&a.epsilon,&scratch,&scratch};
    DRIVER(cuLaunchKernel(reference[a.rope_mode],a.rows,31,1,64,1,1,1024,(CUstream)stream,args,NULL));
}
static void fault(lie_cuda_attn_prep_args a,lie_cuda_span target,unsigned bits,unsigned expected) {
    void *saved=readback(target);upload(target,&bits,target.bytes);reset_outputs(a);ok(lie_cuda_attn_prep_enqueue(&a,&error));CHECK(status(a.status)==expected);upload(target,saved,target.bytes);free(saved);
}
static void pipeline(lie_cuda_attn_prep_args a,unsigned expected_pool) {
    lie_cuda_qsa_score_args q={.abi_version=1,.struct_bytes=sizeof(q),.rows=a.rows,.capacity=a.capacity,.context=a.context,.budget=2048,.rope_mode=a.rope_mode,.section_h=11,.section_w=10,.epsilon=a.epsilon,.stream=stream,
        .position=a.position,.keys=a.index_keys,.queries=a.iq,.scale=a.i_scale,.inv_freq=a.inv_freq,.rope=a.rope,.delta=a.delta};
    lie_cuda_qsa_score_sizes s;ok(lie_cuda_qsa_score_layout(&q,&s,&error));q.pooled=device(s.pooled);q.scores=device(s.scores);q.pool_status=device(4);q.row_status=device(s.row_status);CUDA(cudaMemsetAsync(q.pooled.data,0,q.pooled.bytes,stream));
    lie_cuda_qsa_select_args sel={.abi_version=1,.struct_bytes=sizeof(sel),.rows=a.rows,.capacity=a.capacity,.context=a.context,.budget=2048,.ratio=4,.stream=stream,.position=a.position,.scores=q.scores};
    lie_cuda_qsa_select_sizes z;ok(lie_cuda_qsa_select_layout(&sel,&z,&error));sel.ids=device(z.ids);sel.counts=device(z.counts);sel.sparse=device(z.sparse);sel.status=device(z.status);reset(q.scores);reset(sel.ids);
    CUDA(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_attn_prep_enqueue(&a,&error));ok(lie_cuda_qsa_score_guarded_enqueue(&q,a.status,&error));ok(lie_cuda_qsa_select_guarded_enqueue(&sel,q.pool_status,q.row_status,&error));
    CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status) && status(q.pool_status)==expected_pool);
    unsigned *flags=readback(sel.status);for (unsigned i=0;i<a.rows;++i) CHECK(flags[i]==(expected_pool?LIE_QSA_UPSTREAM_FAULT:0));free(flags);
    if (expected_pool) {
        int *counts=readback(sel.counts),*sparse=readback(sel.sparse);
        for (unsigned i=0;i<a.rows;++i) CHECK(!counts[i] && !sparse[i]);
        free(counts);free(sparse);unsigned char *ids=readback(sel.ids),*scores=readback(q.scores);
        for (size_t i=0;i<sel.ids.bytes;++i) CHECK(ids[i]==0xa5);
        for (size_t i=0;i<q.scores.bytes;++i) CHECK(scores[i]==0xa5);
        free(ids);free(scores);goto finish;
    }
    /* A prep fault must stop pooling, scoring and selection without a CPU gate. */
    lie_cuda_span point=sub(a.projected,0,2);void *saved=readback(point);unsigned short nan=0x7fc0;upload(point,&nan,2);reset(q.scores);reset(sel.ids);CUDA(cudaGraphLaunch(exec,stream));
    CHECK(status(a.status)==LIE_ATTN_PREP_NUMERIC && status(q.pool_status)==LIE_QSA_POOL_UPSTREAM);flags=readback(sel.status);int *counts=readback(sel.counts),*sparse=readback(sel.sparse);
    for (unsigned i=0;i<a.rows;++i) CHECK(flags[i]==LIE_QSA_UPSTREAM_FAULT && !counts[i] && !sparse[i]);
    free(flags);free(counts);free(sparse);unsigned char *ids=readback(sel.ids);for (size_t i=0;i<sel.ids.bytes;++i) CHECK(ids[i]==0xa5);free(ids);
    unsigned char *scores=readback(q.scores);for (size_t i=0;i<q.scores.bytes;++i) CHECK(scores[i]==0xa5);free(scores);
    upload(point,saved,2);free(saved);CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status) && !status(q.pool_status));
finish:
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));lie_cuda_span allocated[]={q.pooled,q.scores,q.pool_status,q.row_status,sel.ids,sel.counts,sel.sparse,sel.status};for (unsigned i=0;i<8;++i) drop(allocated[i]);
}
static void run(unsigned capacity,unsigned rows,unsigned pos,unsigned mode,unsigned bits,unsigned seed) {
    lie_cuda_attn_prep_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.capacity=capacity,.context=capacity,.bits=bits,.rope_mode=mode,.section_h=11,.section_w=10,.epsilon=1e-6f,.stream=stream};lie_cuda_attn_prep_sizes s;ok(lie_cuda_attn_prep_layout(&a,&s,&error));
    a.position=device(4);a.projected=device(s.projected);a.q_scale=device(s.q_scale);a.k_scale=device(s.k_scale);a.i_scale=device(s.i_scale);a.inv_freq=device(s.inv_freq);a.rope=device(s.rope);a.delta=device(s.delta);allocate_outputs(&a,s);
    upload(a.position,&pos,4);int delta=seed==5?-117:seed==6?-(int)pos:117;if (mode==1) upload(a.delta,&delta,4);CUDA(lie_test_attn_fill(&a,seed));
    lie_cuda_span input=device(s.projected);copy(input,a.projected);lie_cuda_attn_prep_args ref=a;allocate_outputs(&ref,s);reset_outputs(a);reset_outputs(ref);
    ok(lie_cuda_attn_prep_enqueue(&a,&error));CHECK(!status(a.status));if (bits) compiled(ref,pos);else CUDA(lie_test_attn_reference(&ref));
    float max_error=equal_outputs(a,ref,pos,!bits);copy_outputs(ref,a);
    if (bits && seed<=1) {
        signed char *v=readback(sub(a.v,(size_t)pos*512,(size_t)rows*512));
        unsigned short *sc=readback(sub(a.v_scales,(size_t)pos*32,(size_t)rows*32));
        for (size_t i=0;i<(size_t)rows*512;++i) {
            int expected=seed && i%256<32?(i%512<256?127:-128):0;
            if (v[i]!=expected) fprintf(stderr,"Impulse V at %zu: %d expected %d; scale %04x\n",i,(int)v[i],expected,sc[i/32]);
            CHECK(v[i]==expected);
        }
        for (size_t i=0;i<(size_t)rows*16;++i) CHECK(sc[i]==(seed && i%8==0?0x31a8:0));
        free(v);free(sc);
    }
    /* Chunks must only append cache slots, using absolute rotary history. */
    reset_outputs(a);lie_cuda_span partpos=device(4);
    for (unsigned at=0;at<rows;) {
        unsigned n=at?7:1;if (n>rows-at) n=rows-at;unsigned p=pos+at;upload(partpos,&p,4);lie_cuda_attn_prep_args part=a;part.rows=n;part.position=partpos;
        part.projected=sub(a.projected,(size_t)at*13952*2,(size_t)n*13952*2);part.q=sub(a.q,(size_t)at*24*256*2,(size_t)n*24*256*2);part.iq=sub(a.iq,(size_t)at*4*128*2,(size_t)n*4*128*2);
        ok(lie_cuda_attn_prep_enqueue(&part,&error));CHECK(!status(part.status));at+=n;
    }
    equal_outputs(a,ref,pos,0);cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamSynchronize(stream));CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));ok(lie_cuda_attn_prep_enqueue(&a,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    reset_outputs(a);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status));equal_outputs(a,ref,pos,0);
    unsigned invalid=0xffffffffu;upload(a.position,&invalid,4);reset_outputs(a);reset_outputs(ref);CUDA(cudaGraphLaunch(exec,stream));CHECK(status(a.status)==LIE_ATTN_PREP_POSITION);equal_outputs(a,ref,pos,0);upload(a.position,&pos,4);
    fault(a,sub(a.projected,0,2),0x7fc0,LIE_ATTN_PREP_NUMERIC);
    fault(a,sub(a.projected,12800*2,2),0x7f80,LIE_ATTN_PREP_NUMERIC| (bits?LIE_ATTN_PREP_SCALE:0));
    fault(a,sub(a.projected,13824*2,2),0x7fc0,LIE_ATTN_PREP_NUMERIC);
    fault(a,sub(a.q_scale,0,4),0x7fc00000,LIE_ATTN_PREP_NUMERIC);
    fault(a,sub(a.inv_freq,0,4),0x7fc00000,LIE_ATTN_PREP_NUMERIC);
    if (bits) fault(a,sub(a.projected,12800*2,2),0x4900,LIE_ATTN_PREP_SCALE);
    if (mode==1) fault(a,a.delta,0x7fffffff,LIE_ATTN_PREP_ROTARY);
    if (mode==2) fault(a,sub(a.rope,(size_t)pos*12,4),0xffffffff,LIE_ATTN_PREP_ROTARY);
    reset_outputs(a);reset_outputs(ref);CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status));if (bits) compiled(ref,pos);else CUDA(lie_test_attn_reference(&ref));equal_outputs(a,ref,pos,!bits);equal(a.projected,input,0,input.bytes,0,"immutable projected input");
    unsigned expected_pool=mode==1 && (long long)(pos/4*4)+delta<0?LIE_QSA_POOL_ROTARY:0;
    if (capacity==4096) pipeline(a,expected_pool);
    printf("{\"scope\":\"attention-preparation-synthetic\",\"capacity\":%u,\"rows\":%u,\"position\":%u,\"rotary_mode\":%u,\"bits\":%u,\"seed\":%u,\"rotary_offset\":%d,\"compiled_reference_exact\":%s,\"bf16_fp64_max_abs\":%.9g,\"chunk_graph_exact\":true,\"cache_bounds_preserved\":true,\"faults_checked\":true,\"inputs_immutable\":true,\"qsa_pipeline_checked\":%s,\"qsa_expected_pool_fault\":%u}\n",capacity,rows,pos,mode,bits,seed,mode==1?delta:0,bits?"true":"null",max_error,capacity==4096?"true":"false",expected_pool);fflush(stdout);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));drop(partpos);drop(input);release_outputs(ref);release_outputs(a);lie_cuda_span inputs[]={a.position,a.projected,a.q_scale,a.k_scale,a.i_scale,a.inv_freq,a.rope,a.delta};for (unsigned i=0;i<8;++i) drop(inputs[i]);
}
int main(int argc,char **argv) {
    CHECK(argc==5 && (!strcmp(argv[1],"small") || !strcmp(argv[1],"long") || !strcmp(argv[1],"offset")));CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));comparison=device(24);CUmodule modules[3];
    for (unsigned i=0;i<3;++i) { DRIVER(cuModuleLoad(modules+i,argv[i+2]));DRIVER(cuModuleGetFunction(reference+i,modules[i],"_attn_prep")); }
    if (!strcmp(argv[1],"offset")) {
        run(4096,7,2046,1,8,5);run(4096,33,2052,1,8,6);run(4096,33,2053,1,8,6);run(4096,33,2053,1,0,5);
    } else if (!strcmp(argv[1],"small")) {
        run(64,1,0,0,8,0);run(64,7,1,0,8,1);
        for (unsigned mode=0;mode<3;++mode) { run(4096,7,2046,mode,8,3);run(4096,33,2053,mode,0,4); }
    } else for (unsigned mode=0;mode<3;++mode) { run(262144,33,262111,mode,8,3);run(1048576,7,1048569,mode,8,4); }
    for (unsigned i=0;i<3;++i) DRIVER(cuModuleUnload(modules[i]));
    drop(comparison);CUDA(cudaStreamDestroy(stream));puts("CUDA attention preparation: PASS (NOT MODEL QUALITY OR PERFORMANCE)");return 0;
}
