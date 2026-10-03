/* SPDX-License-Identifier: MIT */
/* GPU operators on synthetic activations, optional original HC weights. */
#include "../src/cuda_hc_internal.h"
#include "lie/qwen_hc_weights.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
extern cudaError_t lie_test_qmm_envelope(const void *,const void *,unsigned,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_qmm_partial_envelope(const void *,const void *,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_hc_writeback(const lie_cuda_hc_writeback_args *,void *);
extern cudaError_t lie_test_hc_writeback_pss(const lie_cuda_hc_writeback_args *,const void *,void *);
extern cudaError_t lie_test_hc_stage(const lie_cuda_hc_args *,unsigned,unsigned,void *,void *);
extern cudaError_t lie_test_hc_sum(const void *,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
static double max_envelope,max_amplitude;static unsigned max_bf16_steps;
static char phase[128];
static cudaStream_t test_stream;
static void ok(lie_status s,lie_error *e) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",e->message);CHECK(s==LIE_OK); }
static uint16_t bf16(float x) { uint32_t u;memcpy(&u,&x,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static float f32(uint16_t u) { uint32_t v=(uint32_t)u<<16;float x;memcpy(&x,&v,4);return x; }
static lie_cuda_span device(size_t n) { void *p=NULL;if (n) CUDA(cudaMalloc(&p,n));return (lie_cuda_span){p,n}; }
static void drop(lie_cuda_span s) { if (s.data) CUDA(cudaFree(s.data)); }
static void upload(lie_cuda_span s,const void *p,size_t n) { CUDA(cudaMemcpyAsync(s.data,p,n,cudaMemcpyHostToDevice,test_stream));CUDA(cudaStreamSynchronize(test_stream)); }
static void *readback(lie_cuda_span s,size_t n) { void *p=malloc(n);CHECK(p);CUDA(cudaMemcpyAsync(p,s.data,n,cudaMemcpyDeviceToHost,test_stream));CUDA(cudaStreamSynchronize(test_stream));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b,size_t n) {
    unsigned char *x=readback(a,n),*y=readback(b,n);
    if (memcmp(x,y,n)) for (size_t i=0;i<n;++i) if (x[i]!=y[i]) {
        fprintf(stderr,"Exact mismatch: %s, byte %zu: %02x vs %02x\n",phase,i,x[i],y[i]);break;
    }
    CHECK(!memcmp(x,y,n));free(x);free(y);
}
static void fill(lie_cuda_span s,unsigned fp,unsigned seed) {
    if (!s.bytes) return;
    void *p=malloc(s.bytes);CHECK(p);
    for (size_t i=0;i<s.bytes/(fp?4:2);++i) {
        float v=((int)((i*73+seed*11)%251)-125)/64.0f;
        if (fp) ((float*)p)[i]=v;else ((uint16_t*)p)[i]=bf16(v);
    }
    upload(s,p,s.bytes);free(p);
}
static void mixed_exponents(lie_cuda_span s,unsigned seed) {
    /* Finite BF16 values with normal FP32 squares over a wide exponent range.
     * A short dyadic fixture can sum exactly in FP32 and miss pair-order changes. */
    const unsigned exponents[]={94,98,108,115,120,124,126,127,129,134,139,145,151,158};
    uint16_t *p=malloc(s.bytes);CHECK(p);
    for (size_t i=0;i<s.bytes/2;++i) {
        unsigned pick=(unsigned)((i*73+seed*11)%14);
        p[i]=(uint16_t)((i%19?exponents[pick]*128+(i*31+seed)%128:0)|(i%3?0:0x8000));
    }
    upload(s,p,s.bytes);free(p);
}
static lie_cuda_hc_sizes layout(const lie_cuda_hc_args *a) { lie_cuda_hc_sizes s;lie_error e={0};ok(lie_cuda_hc_layout(a,&s,&e),&e);return s; }
static void allocate(lie_cuda_hc_args *a) { lie_cuda_hc_sizes s=layout(a);for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) a->buffers[i]=device(s.bytes[i]); }
static void release(lie_cuda_hc_args *a) { for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) drop(a->buffers[i]); }
static void submit(lie_cuda_hc_args *a) { lie_error e={0};ok(lie_cuda_hc_enqueue(a,&e),&e); }
static void separate(lie_cuda_hc_args *a) {
    lie_error e={0};lie_cuda_hc_sizes s=layout(a);lie_cuda_qmm_args down,up;lie_cuda_hc_projections(a,&down,&up);
    ok(lie_cuda_hc_norm(a,&e),&e);
    ok(a->prefill?lie_cuda_qmm_enqueue_summed(&down,&e):lie_cuda_qmm_partials_enqueue(&down,s.down_parts,&e),&e);
    ok(lie_cuda_hc_act(a,s.down_parts,&e),&e);ok(lie_cuda_qmm_enqueue_summed(&up,&e),&e);ok(lie_cuda_hc_mix(a,&e),&e);
}
static void compare_separate(lie_cuda_hc_args *a) {
    lie_cuda_hc_sizes s=layout(a);void *out[LIE_HC_BUFFER_COUNT]={0};
    for (unsigned i=LIE_HC_NORMED;i<LIE_HC_DOWN_WORDS;++i) if (s.bytes[i]) out[i]=readback(a->buffers[i],s.bytes[i]);
    separate(a);CUDA(cudaStreamSynchronize(a->stream));
    for (unsigned i=LIE_HC_NORMED;i<LIE_HC_DOWN_WORDS;++i) if (s.bytes[i]) {
        void *actual=readback(a->buffers[i],s.bytes[i]);CHECK(!memcmp(actual,out[i],s.bytes[i]));free(actual);
    }
    lie_error e={0};lie_cuda_span guard=device(4);uint32_t clear=0;upload(guard,&clear,4);
    ok(lie_cuda_hc_guard_enqueue(a,guard,&e),&e);CUDA(cudaStreamSynchronize(a->stream));
    for (unsigned i=LIE_HC_NORMED;i<LIE_HC_DOWN_WORDS;++i) if (s.bytes[i]) {
        void *actual=readback(a->buffers[i],s.bytes[i]);CHECK(!memcmp(actual,out[i],s.bytes[i]));free(actual);free(out[i]);
    }
    drop(guard);
}
static void envelope_check(lie_cuda_span values,lie_cuda_span envelope) {
    size_t n=values.bytes/4;float *x=readback(values,values.bytes);double *y=readback(envelope,n*16);
    for (size_t i=0;i<n;++i) {
        double delta=fabs((double)x[i]-y[2*i]),bound=y[2*i+1];
        if (!(isfinite(x[i])&&isfinite(bound)&&delta<=bound)) fprintf(stderr,"Envelope failed %zu: %.9g vs %.17g bound %.9g\n",i,x[i],y[2*i],bound);
        CHECK(isfinite(x[i])&&isfinite(bound)&&delta<=bound);
        if (delta/bound>max_envelope) max_envelope=delta/bound;
        if (fabs((double)x[i])>max_amplitude) max_amplitude=fabs((double)x[i]);
    }
    free(x);free(y);
}
static void sum_check(lie_cuda_span x,lie_cuda_span sums,unsigned rows,unsigned dims,unsigned streams,unsigned squares,cudaStream_t stream) {
    lie_cuda_span ref=device(sums.bytes*4);CUDA(lie_test_hc_sum(x.data,rows,dims,streams,squares,ref.data,stream));
    CUDA(cudaStreamSynchronize(stream));envelope_check(sums,ref);drop(ref);
}
static unsigned ordered(uint16_t x) { return x&0x8000?0x8000u-(x&0x7fff):0x8000u+x; }
static void bf_check(lie_cuda_span a,lie_cuda_span b) {
    uint16_t *x=readback(a,a.bytes),*y=readback(b,a.bytes);
    for (size_t i=0;i<a.bytes/2;++i) {
        unsigned xx=ordered(x[i]),yy=ordered(y[i]),delta=xx>yy?xx-yy:yy-xx;
        if (!(isfinite(f32(x[i]))&&isfinite(f32(y[i]))&&delta<=1)) fprintf(stderr,"BF16 failed %zu: %.9g vs %.9g (%u steps)\n",i,f32(x[i]),f32(y[i]),delta);
        CHECK(isfinite(f32(x[i]))&&isfinite(f32(y[i]))&&delta<=1);if (delta>max_bf16_steps) max_bf16_steps=delta;
    }
    free(x);free(y);
}
static lie_cuda_span matrix(lie_cuda_hc_args *a,unsigned up,lie_qwen_hc_weights *weights) {
    unsigned n=up?a->dims*a->streams:a->low+a->has_inject*a->streams,k=up?a->low:a->dims*a->streams;
    lie_affine4_layout raw,frag;lie_error e={0};ok(lie_affine4_plan(n,k,0,&raw,&e),&e);ok(lie_affine4_plan(n,k,1,&frag,&e),&e);
    unsigned char *host=malloc(raw.bytes),*packed=malloc(frag.bytes);CHECK(host&&packed);
    if (weights) ok(lie_qwen_hc_weights_matrix(weights,up,host,raw.bytes,&e),&e);
    else {
        for (size_t i=0;i<raw.words_bytes;++i) host[i]=(unsigned char)((i*73+i/7+31*up)%256);
        uint16_t *scale=(uint16_t*)(host+raw.scales_offset),*bias=(uint16_t*)(host+raw.biases_offset);
        for (size_t i=0;i<(size_t)n*(k/32);++i) { scale[i]=bf16((float)(1+i%5)/1024);bias[i]=bf16(-((float)(i%7)+4)/1024); }
    }
    ok(lie_affine4_pack(n,k,host,raw.bytes,packed,frag.bytes,&e),&e);
    unsigned id=up?LIE_HC_UP_WORDS:LIE_HC_DOWN_WORDS;
    upload(a->buffers[id],packed,frag.words_bytes);upload(a->buffers[id+1],packed+frag.scales_offset,frag.biases_offset-frag.scales_offset);
    upload(a->buffers[id+2],packed+frag.biases_offset,frag.bytes-frag.biases_offset);
    lie_cuda_span original=device(raw.bytes);upload(original,host,raw.bytes);free(host);free(packed);return original;
}
static void projection_check(lie_cuda_hc_args *a,lie_cuda_span raw,unsigned up) {
    lie_cuda_hc_sizes s=layout(a);unsigned n=up?a->dims*a->streams:a->low+a->has_inject*a->streams,k=up?a->low:a->dims*a->streams;
    unsigned output=up?LIE_HC_UP:LIE_HC_DOWN,input=up?LIE_HC_ACT:LIE_HC_NORMED;
    size_t count=(size_t)a->rows*n;lie_cuda_span values=a->buffers[output];unsigned parts=up||a->prefill?1:s.down_parts;
    lie_cuda_span ref=device(count*parts*16);lie_error e={0};
    if (!up && !a->prefill) CUDA(lie_test_qmm_partial_envelope(raw.data,a->buffers[input].data,a->rows,n,k,parts,ref.data,a->stream));
    else {
        values=device(count*4);unsigned weights=up?LIE_HC_UP_WORDS:LIE_HC_DOWN_WORDS;
        lie_cuda_qmm_args q={.abi_version=1,.struct_bytes=sizeof(q),.m=a->rows,.n=n,.k=k,.input_stride=k,.output_f32=1,.mode=a->prefill,.stream=a->stream,
            .x=a->buffers[input],.sums=a->buffers[up?LIE_HC_ACT_SUMS:LIE_HC_NORM_SUMS],.output=values,
            .words=a->buffers[weights],.scales=a->buffers[weights+1],.biases=a->buffers[weights+2]};
        ok(lie_cuda_qmm_enqueue_summed(&q,&e),&e);
        CUDA(lie_test_qmm_envelope(raw.data,q.x.data,a->rows,n,k,k,a->prefill,ref.data,a->stream));
    }
    CUDA(cudaStreamSynchronize(a->stream));envelope_check(values,ref);
    if (up || a->prefill) {
        float *v=readback(values,count*4);uint16_t *y=readback(a->buffers[output],count*2);
        for (size_t i=0;i<count;++i) CHECK(y[i]==bf16(v[i]));
        free(v);free(y);drop(values);
    }
    drop(ref);
}
static void writebacks(unsigned rows,unsigned dims,unsigned streams,cudaStream_t stream) {
    lie_error e={0};
    for (unsigned test=0;test<6;++test) {
        unsigned mode=test<3?test:test==3?2:3;
        lie_cuda_hc_writeback_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.dims=dims,.streams=streams,.mode=mode,
            .slots=mode==2?33:0,.parts=mode==3?(test==4?1:32):0,.y_f32=test==3,.stream=stream};
        lie_cuda_hc_writeback_sizes s;ok(lie_cuda_hc_writeback_layout(&a,&s,&e),&e);
        a.h=device(s.h);a.hout=device(s.h);a.pss=device(s.pss);a.branch=device(s.branch);a.inject=device(s.inject);a.y=device(s.y);a.weights=device(s.weights);
        mixed_exponents(a.h,test+1);fill(a.branch,mode==3,2);fill(a.inject,0,3);fill(a.y,a.y_f32,4);fill(a.weights,1,5);
        snprintf(phase,sizeof(phase),"writeback case %u oracle",test);
        void *initial=readback(a.h,s.h);lie_cuda_span ref=device(s.h),pss_copy=device(s.pss),pss_ref=device(s.pss);
        CUDA(lie_test_hc_writeback(&a,ref.data));CUDA(lie_test_hc_writeback_pss(&a,ref.data,pss_ref.data));
        ok(lie_cuda_hc_writeback_enqueue(&a,&e),&e);CUDA(cudaStreamSynchronize(stream));exact(a.hout,ref,s.h);exact(a.pss,pss_ref,s.pss);
        sum_check(a.hout,a.pss,rows,dims,streams,1,stream);CUDA(cudaMemcpyAsync(pss_copy.data,a.pss.data,s.pss,cudaMemcpyDeviceToDevice,stream));
        snprintf(phase,sizeof(phase),"writeback case %u inplace",test);
        lie_cuda_hc_writeback_args in=a;in.hout=in.h;ok(lie_cuda_hc_writeback_enqueue(&in,&e),&e);CUDA(cudaStreamSynchronize(stream));exact(a.h,a.hout,s.h);exact(a.pss,pss_copy,s.pss);
        upload(a.h,initial,s.h);
        snprintf(phase,sizeof(phase),"writeback case %u graph",test);
        cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        ok(lie_cuda_hc_writeback_enqueue(&a,&e),&e);CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
        CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));exact(a.hout,ref,s.h);exact(a.pss,pss_copy,s.pss);
        lie_cuda_span fault=device(4);uint32_t clear=0,set=1;
        upload(fault,&clear,4);ok(lie_cuda_hc_writeback_guard_enqueue(&a,fault,&e),&e);
        CUDA(cudaStreamSynchronize(stream));exact(a.hout,ref,s.h);exact(a.pss,pss_ref,s.pss);
        /* A blocked guard must not read an uninitialized input or alter output. */
        upload(fault,&set,4);lie_cuda_span uninitialized=device(s.h);lie_cuda_hc_writeback_args blocked=a;blocked.h=uninitialized;
        ok(lie_cuda_hc_writeback_guard_enqueue(&blocked,fault,&e),&e);
        CUDA(cudaStreamSynchronize(stream));exact(a.hout,ref,s.h);exact(a.pss,pss_ref,s.pss);
        drop(uninitialized);drop(fault);
        void *end=readback(a.h,s.h);CHECK(!memcmp(initial,end,s.h));free(end);free(initial);
        CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));drop(ref);drop(pss_copy);drop(pss_ref);
        drop(a.h);drop(a.hout);drop(a.pss);drop(a.branch);drop(a.inject);drop(a.y);drop(a.weights);
    }
}
static void chunks(lie_cuda_hc_args *a) {
    lie_cuda_hc_sizes s=layout(a);
    for (unsigned at=0;at<a->rows;) {
        unsigned count=at?7:1;if (count>a->rows-at) count=a->rows-at;
        lie_cuda_hc_args b=*a;b.rows=count;allocate(&b);lie_cuda_hc_sizes t=layout(&b);
        for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) if (i<=LIE_HC_SCALE || i>=LIE_HC_DOWN_WORDS) {
            size_t offset=i<=LIE_HC_PSS?(size_t)at*s.bytes[i]/a->rows:0;
            CUDA(cudaMemcpyAsync(b.buffers[i].data,(char*)a->buffers[i].data+offset,t.bytes[i],cudaMemcpyDeviceToDevice,a->stream));
        }
        submit(&b);CUDA(cudaStreamSynchronize(a->stream));
        for (unsigned i=LIE_HC_NORMED;i<LIE_HC_DOWN_WORDS;++i) if (t.bytes[i]) {
            snprintf(phase,sizeof(phase),"chunk row %u count %u buffer %u",at,count,i);
            if (i==LIE_HC_DOWN && !a->prefill) {
                size_t width=s.bytes[i]/s.down_parts/a->rows;
                for (unsigned part=0;part<s.down_parts;++part) {
                    lie_cuda_span x={(char*)a->buffers[i].data+(part*a->rows+at)*width,count*width};
                    lie_cuda_span y={(char*)b.buffers[i].data+part*count*width,count*width};exact(x,y,x.bytes);
                }
            } else {
                lie_cuda_span x={(char*)a->buffers[i].data+(size_t)at*s.bytes[i]/a->rows,t.bytes[i]};exact(x,b.buffers[i],t.bytes[i]);
            }
        }
        release(&b);at+=count;
    }
}
int main(int argc,char **argv) {
    CHECK((argc==4 || argc==5) && (!strcmp(argv[1],"decode") || !strcmp(argv[1],"prefill") || !strcmp(argv[1],"writeback")));
    unsigned only_writeback=!strcmp(argv[1],"writeback");CHECK(!only_writeback || argc==4);
    unsigned rows=0;const unsigned allowed[]={1,7,16,17,33,129,257,2048};
    for (unsigned i=0;i<(only_writeback?8u:5u);++i) { char v[8];snprintf(v,sizeof(v),"%u",allowed[i]);if (!strcmp(argv[2],v)) rows=allowed[i]; }CHECK(rows);
    unsigned geometry=0;
    if (argc==5) { if (!strcmp(argv[3],"attn") || !strcmp(argv[3],"mlp")) geometry=1;else if (!strcmp(argv[3],"mixer")) geometry=2; }
    else { if (!strcmp(argv[3],"model")) geometry=1;else if (!strcmp(argv[3],"mixer")) geometry=2;else if (!strcmp(argv[3],"small")) geometry=3;else if (!strcmp(argv[3],"wide")) geometry=4; }
    CHECK(geometry);
    lie_error e={0};lie_weight_index *idx=NULL;lie_qwen_hc_weights *weights=NULL;lie_qwen_hc_weight_layout wl={0};lie_qwen_mlx_config c={0};lie_qwen_norm_convention convention={0};
    if (argc==5) {
        ok(lie_weight_index_open(argv[4],&idx,&e),&e);ok(lie_qwen_mlx_config_load(idx,&c,&e),&e);
        CHECK(c.hidden==2560 && c.hc_streams==4 && c.hc_lowrank==320);ok(lie_qwen_norm_detect(idx,&c,&convention,&e),&e);
        char name[160];if (geometry==2) snprintf(name,sizeof(name),"language_model.model.hyper_connection_mixer");
        else snprintf(name,sizeof(name),"language_model.model.layers.0.%s_hyper_connection",argv[3]);
        ok(lie_qwen_hc_weights_open(idx,&c,name,geometry!=2,&weights,&e),&e);ok(lie_qwen_hc_weights_layout(weights,&wl,&e),&e);
    }
    cudaStream_t stream;CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    test_stream=stream;
    lie_cuda_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.dims=geometry<3?2560:512,.streams=geometry<3?4:geometry==3?1:8,
        .low=geometry<3?320:geometry==3?32:96,.has_inject=geometry!=2&&geometry!=3,.prefill=!strcmp(argv[1],"prefill"),.epsilon=1e-6f,.stream=stream};
    if (only_writeback) {
        writebacks(rows,a.dims,a.streams,stream);CHECK(max_amplitude>0);
        printf("{\"scope\":\"synthetic-writeback-operators\",\"rows\":%u,\"dims\":%u,\"streams\":%u,\"writeback_cases\":6,\"pss_tree_exact\":true,\"mixed_exponents\":true,\"guard_exact\":true,\"inplace_exact\":true,\"graph_exact\":true,\"fp64_max_bound_ratio\":%.9g}\n",rows,a.dims,a.streams,max_envelope);
        CUDA(cudaStreamDestroy(stream));return 0;
    }
    if (weights) a.epsilon=(float)c.rms_epsilon;
    allocate(&a);lie_cuda_hc_sizes s=layout(&a);fill(a.buffers[LIE_HC_H],0,7);
    if (weights) {
        CHECK(wl.scale_bytes==s.bytes[LIE_HC_SCALE]);void *scale=malloc(wl.scale_bytes);CHECK(scale);
        ok(lie_qwen_hc_weights_scale(weights,convention.mode,scale,wl.scale_bytes,&e),&e);upload(a.buffers[LIE_HC_SCALE],scale,wl.scale_bytes);free(scale);
    } else fill(a.buffers[LIE_HC_SCALE],1,8);
    lie_cuda_hc_writeback_args init={.abi_version=1,.struct_bytes=sizeof(init),.rows=rows,.dims=a.dims,.streams=a.streams,.stream=stream,
        .h=a.buffers[LIE_HC_H],.hout=a.buffers[LIE_HC_H],.pss=a.buffers[LIE_HC_PSS]};
    ok(lie_cuda_hc_writeback_enqueue(&init,&e),&e);lie_cuda_span down=matrix(&a,0,weights),up=matrix(&a,1,weights);
    CUDA(cudaStreamSynchronize(stream));void *immutable[LIE_HC_BUFFER_COUNT]={0};
    for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) if (i<=LIE_HC_SCALE || i>=LIE_HC_DOWN_WORDS) immutable[i]=readback(a.buffers[i],s.bytes[i]);
    submit(&a);CUDA(cudaStreamSynchronize(stream));
    compare_separate(&a);
    sum_check(a.buffers[LIE_HC_H],a.buffers[LIE_HC_PSS],rows,a.dims,a.streams,1,stream);
    unsigned ids[]={LIE_HC_NORMED,LIE_HC_ACT,LIE_HC_MIXED},sums[]={LIE_HC_NORM_SUMS,LIE_HC_ACT_SUMS,LIE_HC_MIX_SUMS};
    unsigned dims[]={a.dims*a.streams,a.low,a.dims};
    for (unsigned stage=0;stage<3;++stage) {
        lie_cuda_span ref=device(s.bytes[ids[stage]]),inj=device(s.bytes[LIE_HC_INJECT]);
        CUDA(lie_test_hc_stage(&a,stage,s.down_parts,ref.data,inj.data));CUDA(cudaStreamSynchronize(stream));bf_check(a.buffers[ids[stage]],ref);
        if (stage==1 && a.has_inject) bf_check(a.buffers[LIE_HC_INJECT],inj);
        sum_check(a.buffers[ids[stage]],a.buffers[sums[stage]],rows,dims[stage],1,0,stream);drop(ref);drop(inj);
    }
    projection_check(&a,down,0);projection_check(&a,up,1);chunks(&a);
    void *outputs[LIE_HC_BUFFER_COUNT]={0};for (unsigned i=LIE_HC_NORMED;i<LIE_HC_DOWN_WORDS;++i) if (s.bytes[i]) outputs[i]=readback(a.buffers[i],s.bytes[i]);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));submit(&a);CUDA(cudaStreamEndCapture(stream,&graph));
    CUDA(cudaGraphInstantiate(&exec,graph,0));CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaStreamSynchronize(stream));
    for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) if (s.bytes[i]) {
        void *actual=readback(a.buffers[i],s.bytes[i]);CHECK(!memcmp(actual,immutable[i]?immutable[i]:outputs[i],s.bytes[i]));free(actual);free(immutable[i]);free(outputs[i]);
    }
    uint16_t *mixed=readback(a.buffers[LIE_HC_MIXED],s.bytes[LIE_HC_MIXED]);double amplitude=0;
    for (size_t i=0;i<s.bytes[LIE_HC_MIXED]/2;++i) { CHECK(isfinite(f32(mixed[i])));if (fabs(f32(mixed[i]))>amplitude) amplitude=fabs(f32(mixed[i])); }free(mixed);CHECK(amplitude>0);
    writebacks(rows,a.dims,a.streams,stream);CHECK(max_amplitude>0);
    printf("{\"scope\":\"%s\",\"geometry\":\"%s\",\"rows\":%u,\"prefill\":%u,\"down_parts\":%u,\"fused\":%s,\"fp64_max_bound_ratio\":%.9g,\"bf16_max_steps\":%u,\"max_observed_abs\":%.9g,\"mixed_max_abs\":%.9g,\"norm_mode\":%u,\"calibration_bytes\":%llu,\"calibration_median\":%.9g,\"calibration_lower\":%.9g,\"calibration_upper\":%.9g,\"payload_bytes\":%llu,\"writeback_cases\":6,\"decomposed_exact\":true,\"clear_guard_exact\":true,\"inplace_exact\":true,\"chunk_exact\":true,\"graph_exact\":true,\"inputs_immutable\":true}\n",weights?"original-hc-synthetic-activations":"synthetic-hc-operators",argv[3],rows,a.prefill,s.down_parts,lie_cuda_hc_fused_eligible(&a,&s)?"true":"false",max_envelope,max_bf16_steps,max_amplitude,amplitude,(unsigned)convention.mode,(unsigned long long)convention.payload_bytes,convention.median,convention.median_lower,convention.median_upper,(unsigned long long)wl.payload_bytes);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));drop(down);drop(up);release(&a);CUDA(cudaStreamDestroy(stream));
    lie_qwen_hc_weights_close(&weights);lie_weight_index_close(&idx);return 0;
}
