/* SPDX-License-Identifier: MIT */
/* Original attention weights, synthetic activations/history; no CPU forward. */
#include "attn_block_fixture.h"
#include "lie/qwen_attn_weights.h"
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
#define DRIVER(x) do { CUresult r=(x);if (r!=CUDA_SUCCESS) { const char *s=NULL;cuGetErrorString(r,&s);fprintf(stderr,"Driver at %d: %s\n",__LINE__,s);exit(3); } } while (0)
extern cudaError_t lie_test_qmm_envelope(const void *,const void *,unsigned,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_qsa_reference(const lie_cuda_qsa_select_args *,void *);
static cudaStream_t stream;static CUfunction refs[6];
static void ok(lie_status s,lie_error *e) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",e->message);CHECK(s==LIE_OK); }
static uint16_t bf16(float x) { uint32_t u;memcpy(&u,&x,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static lie_cuda_span device(size_t bytes) { void *p=NULL;if (bytes) CUDA(cudaMalloc(&p,bytes));return (lie_cuda_span){p,bytes}; }
static void drop(lie_cuda_span s) { if (s.data) CUDA(cudaFree(s.data)); }
static void *readback(lie_cuda_span s,size_t n) { void *p=malloc(n?n:1);CHECK(p);if(n) CUDA(cudaMemcpy(p,s.data,n,cudaMemcpyDeviceToHost));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b,size_t n) { void *x=readback(a,n),*y=readback(b,n);if(memcmp(x,y,n)) { size_t i=0;while(i<n&&((unsigned char*)x)[i]==((unsigned char*)y)[i])++i;fprintf(stderr,"Byte mismatch at %zu/%zu: %02x vs %02x\n",i,n,((unsigned char*)x)[i],((unsigned char*)y)[i]);exit(2); }free(x);free(y); }
static void upload(lie_cuda_span s,const void *p,size_t n) { CHECK(n<=s.bytes);if(n) CUDA(cudaMemcpy(s.data,p,n,cudaMemcpyHostToDevice)); }
static void copy(lie_cuda_span a,lie_cuda_span b) { CHECK(a.bytes==b.bytes);if(a.bytes) CUDA(cudaMemcpyAsync(a.data,b.data,a.bytes,cudaMemcpyDeviceToDevice,stream)); }
static lie_cuda_span sub(lie_cuda_span s,size_t at,size_t n) { CHECK(at<=s.bytes&&n<=s.bytes-at);return (lie_cuda_span){(char*)s.data+at,n}; }
static void fill(lie_cuda_span s,int byte) { if(s.bytes) CUDA(cudaMemsetAsync(s.data,byte,s.bytes,stream)); }
static unsigned status(lie_cuda_span s) { CUDA(cudaStreamSynchronize(stream));unsigned v;CUDA(cudaMemcpy(&v,s.data,4,cudaMemcpyDeviceToHost));return v; }
static void sentinel(lie_cuda_span s) { unsigned char *p=readback(s,s.bytes);for(size_t i=0;i<s.bytes;++i)CHECK(p[i]==0xa5);free(p); }
static void submit(lie_cuda_attn_block_args *a) { lie_error e={0};ok(lie_cuda_attn_block_enqueue(a,&e),&e); }
static void release(lie_cuda_attn_block_args *a) { lie_cuda_span *p[45];lie_test_attn_block_spans(a,p);for(unsigned i=0;i<45;++i)drop(*p[i]); }
static lie_cuda_span matrix(lie_qwen_attn_weights *w,unsigned out,lie_affine4_layout raw,lie_affine4_layout frag,lie_cuda_qmm_args a) {
    lie_error e={0};void *host=malloc(raw.bytes),*packed=malloc(frag.bytes);CHECK(host&&packed);
    ok(lie_qwen_attn_weights_matrix(w,out,host,raw.bytes,&e),&e);ok(lie_affine4_pack(raw.rows,raw.columns,host,raw.bytes,packed,frag.bytes,&e),&e);
    lie_cuda_span original=device(raw.bytes);upload(original,host,raw.bytes);upload(a.words,packed,a.words.bytes);
    upload(a.scales,(char*)packed+frag.scales_offset,a.scales.bytes);upload(a.biases,(char*)packed+frag.biases_offset,a.biases.bytes);
    free(packed);free(host);return original;
}
static double projection_check(lie_cuda_qmm_args a,lie_cuda_span raw,double *amplitude) {
    size_t count=(size_t)a.m*a.n;lie_cuda_span bits=a.output;lie_error e={0};a.output=device(count*4);a.output_f32=1;
    /* Preserve producer sums: gate reduction order is part of the contract. */
    void *sums_before=readback(a.sums,a.sums.bytes);
    ok(lie_cuda_qmm_enqueue_summed(&a,&e),&e);lie_cuda_span envelope=device(count*16);
    CUDA(lie_test_qmm_envelope(raw.data,a.x.data,a.m,a.n,a.k,a.input_stride,a.mode,envelope.data,a.stream));CUDA(cudaStreamSynchronize(a.stream));
    float *values=readback(a.output,count*4);double *bounds=readback(envelope,count*16);uint16_t *rounded=readback(bits,count*2);double maximum=0;*amplitude=0;
    for (size_t i=0;i<count;++i) {
        double delta=fabs((double)values[i]-bounds[2*i]),radius=bounds[2*i+1];
        if (!(isfinite(values[i])&&isfinite(radius)&&delta<=radius)) fprintf(stderr,"Projection FP64 bound failed at %zu: %.9g vs %.17g radius %.9g\n",i,values[i],bounds[2*i],radius);
        CHECK(isfinite(values[i])&&isfinite(radius)&&delta<=radius);if(rounded[i]!=bf16(values[i]))fprintf(stderr,"Projection round mismatch n=%u k=%u cell=%zu: %04x vs %04x (F32 %.9g)\n",a.n,a.k,i,rounded[i],bf16(values[i]),values[i]);
        CHECK(rounded[i]==bf16(values[i]));
        if (fabs((double)values[i])>*amplitude) *amplitude=fabs((double)values[i]);
        if (delta/radius>maximum) maximum=delta/radius;
    }
    CHECK(*amplitude>0); /* Reject a vacuous all-zero original-weight probe. */
    void *sums_after=readback(a.sums,a.sums.bytes);CHECK(!memcmp(sums_before,sums_after,a.sums.bytes));free(sums_before);free(sums_after);
    free(values);free(bounds);free(rounded);drop(a.output);drop(envelope);return maximum;
}

static void compiled(lie_cuda_attn_block_args b) {
    lie_error e={0};ok(lie_cuda_qmm_enqueue(&b.input,&e),&e);
    lie_cuda_attn_prep_args a=b.prep;void *scratch=NULL,*dummy=a.position.data;
    void *prep[]={&a.projected.data,&a.position.data,&a.q_scale.data,&a.k_scale.data,&a.i_scale.data,&a.inv_freq.data,&a.q.data,&a.k.data,&a.v.data,&a.k_scales.data,&a.v_scales.data,&a.iq.data,&a.index_keys.data,&dummy,&dummy,&a.epsilon,&scratch,&scratch};
    DRIVER(cuLaunchKernel(refs[0],a.rows,31,1,64,1,1,1024,(CUstream)stream,prep,NULL));
    lie_cuda_qsa_score_args q=b.index;lie_cuda_span zero=device(4);fill(zero,0);unsigned stride=(q.capacity+3)/4;
    void *pool[]={&q.keys.data,&q.pooled.data,&q.position.data,&q.scale.data,&q.inv_freq.data,&dummy,&zero.data,&q.epsilon,&q.rows,&scratch,&scratch};
    DRIVER(cuLaunchKernel(refs[1],q.rows/4+2,1,1,32,1,1,0,(CUstream)stream,pool,NULL));
    void *scores[]={&q.queries.data,&q.pooled.data,&q.position.data,&q.scores.data,&stride,&scratch,&scratch};
    DRIVER(cuLaunchKernel(refs[2],q.rows,(stride+63)/64,1,128,1,1,256,(CUstream)stream,scores,NULL));
    lie_cuda_span heap=device((size_t)q.rows*512*8);CUDA(lie_test_qsa_reference(&b.selection,heap.data));
    lie_cuda_attention_args t=b.attention;unsigned chunks=((t.context<2051?t.context:2051)+511)/512;
    void *params[]={&t.q.data,&t.k.data,&t.v.data,&t.k_scales.data,&t.v_scales.data,&t.position.data,&t.partial_o.data,&t.partial_m.data,&t.partial_l.data,&t.ids.data,&t.counts.data,&t.sparse.data,&scratch,&scratch};
    DRIVER(cuLaunchKernel(refs[3],t.rows,2,chunks,128,1,1,24576,(CUstream)stream,params,NULL));
    void *merge[]={&t.partial_o.data,&t.partial_m.data,&t.partial_l.data,&t.position.data,&t.out.data,&t.counts.data,&t.sparse.data,&scratch,&scratch};
    DRIVER(cuLaunchKernel(refs[4],t.rows,2,1,128,1,1,4096,(CUstream)stream,merge,NULL));
    lie_cuda_attn_gate_args g=b.gate;void *gate[]={&g.input.data,&g.projected.data,&g.out.data,&g.sums.data,&scratch,&scratch};
    DRIVER(cuLaunchKernel(refs[5],g.rows,24,1,64,1,1,32,(CUstream)stream,gate,NULL));
    ok(lie_cuda_qmm_enqueue_summed(&b.output,&e),&e);CUDA(cudaStreamSynchronize(stream));drop(zero);drop(heap);
}
static void equal_outputs(lie_cuda_attn_block_args *a,lie_cuda_attn_block_args *b) {
    lie_cuda_span *p[45],*q[45];lie_test_attn_block_spans(a,p);lie_test_attn_block_spans(b,q);
    unsigned ids[]={1,8,9,10,11,12,13,14,16,18,21,22,23,25,26,27,28,32,33,43};
    CUDA(cudaStreamSynchronize(stream));
    for(unsigned j=0;j<sizeof(ids)/sizeof(*ids);++j) { unsigned i=ids[j];exact(*p[i],*q[i],p[i]->bytes); }
}
static void rewire(lie_cuda_attn_block_args *a) {
    a->input.output=a->prep.projected;a->output.x=a->gate.out;a->output.sums=a->gate.sums;
    a->index.position=a->selection.position=a->attention.position=a->prep.position;
    a->index.queries=a->prep.iq;a->selection.scores=a->index.scores;
    a->attention.q=a->prep.q;a->attention.ids=a->selection.ids;a->attention.counts=a->selection.counts;a->attention.sparse=a->selection.sparse;
    a->attention.selection_status=a->selection.status;a->gate.input=a->attention.out;a->gate.projected=a->prep.projected;
}
static void partition(lie_cuda_attn_block_args *a,lie_cuda_attn_block_args *ref,unsigned pos) {
    lie_cuda_span *spans[45];lie_test_attn_block_spans(a,spans);unsigned rows=a->prep.rows;
    /* Keep only the original committed prefix; append all candidates again. */
    for(unsigned at=0;at<rows;) {
        unsigned n=at?7:1;if(n>rows-at)n=rows-at;unsigned p=pos+at;upload(a->prep.position,&p,4);
        lie_cuda_attn_block_args b=*a;lie_cuda_span *parts[45];lie_test_attn_block_spans(&b,parts);
        unsigned row_ids[]={1,8,13,18,20,21,22,23,24,25,26,27,28,29,30,32,33,39,43};
        for(unsigned j=0;j<sizeof(row_ids)/sizeof(*row_ids);++j) { unsigned i=row_ids[j];if(spans[i]->bytes) *parts[i]=sub(*spans[i],(size_t)at*spans[i]->bytes/rows,(size_t)n*spans[i]->bytes/rows); }
        b.input.x=sub(a->input.x,(size_t)at*a->input.input_stride*2,((size_t)(n-1)*a->input.input_stride+a->input.k)*2);
        b.prep.rows=b.index.rows=b.selection.rows=b.attention.rows=b.gate.rows=b.input.m=b.output.m=n;rewire(&b);submit(&b);CHECK(!status(b.status));at+=n;
    }
    upload(a->prep.position,&pos,4);equal_outputs(a,ref);
}
static void fault(cudaGraphExec_t exec,lie_cuda_attn_block_args *a,lie_cuda_span point,unsigned value,unsigned mask) {
    void *saved=readback(point,point.bytes);upload(point,&value,point.bytes);fill(a->output.output,0xa5);CUDA(cudaGraphLaunch(exec,stream));
    unsigned got=status(a->status);if(got!=mask)fprintf(stderr,"Fault mask %u expected %u\n",got,mask);CHECK(got==mask);if(mask!=LIE_ATTN_BLOCK_PROJECTION)sentinel(a->output.output);
    upload(point,saved,point.bytes);free(saved);
}
int main(int argc,char **argv) {
    CHECK(argc==11&&(!strcmp(argv[2],"decode")||!strcmp(argv[2],"prefill")));
    unsigned mode=!strcmp(argv[2],"prefill"),rows=0;
    if(!strcmp(argv[3],"1"))rows=1;else if(!strcmp(argv[3],"7"))rows=7;
    if(!strcmp(argv[3],"33"))rows=33;
    CHECK(rows&&(!strcmp(argv[4],"dense")||!strcmp(argv[4],"sparse")));
    unsigned pos=!strcmp(argv[4],"dense")?0:2051,cap=pos?4096:64;
    lie_error e={0};lie_weight_index *idx=NULL;lie_qwen_mlx_config cfg;ok(lie_weight_index_open(argv[1],&idx,&e),&e);ok(lie_qwen_mlx_config_load(idx,&cfg,&e),&e);
    CHECK(cfg.hidden==2560);unsigned layer=0;while(layer<cfg.layers&&cfg.layer_types[layer]!=LIE_QWEN_ATTENTION)++layer;CHECK(layer<cfg.layers);
    lie_qwen_norm_convention norm;ok(lie_qwen_norm_detect(idx,&cfg,&norm,&e),&e);CHECK(norm.mode==LIE_QWEN_NORM_SCALE);
    lie_qwen_attn_weights *weights=NULL;ok(lie_qwen_attn_weights_open(idx,&cfg,layer,&weights,&e),&e);lie_qwen_attn_weight_layout wl;ok(lie_qwen_attn_weights_layout(weights,&wl,&e),&e);
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));CUmodule modules[6];const char *names[]={"_attn_prep","_pool","_scores","_chunks","_merge","_attn_gate"};
    for(unsigned i=0;i<6;++i) { DRIVER(cuModuleLoad(modules+i,argv[5+i]));DRIVER(cuModuleGetFunction(refs+i,modules[i],names[i])); }
    lie_cuda_attn_block_args a=lie_test_attn_block_make(rows,cap,mode,8,0,stream,device),b=lie_test_attn_block_make(rows,cap,mode,8,0,stream,device);
    a.prep.epsilon=a.index.epsilon=b.prep.epsilon=b.index.epsilon=(float)cfg.rms_epsilon;
    lie_cuda_span *pa[45],*pb[45];lie_test_attn_block_spans(&a,pa);lie_test_attn_block_spans(&b,pb);
    for(unsigned i=0;i<45;++i)fill(*pa[i],0xa5);
    lie_cuda_span raw_in=matrix(weights,0,wl.input_raw,wl.input_frag,a.input),raw_out=matrix(weights,1,wl.output_raw,wl.output_frag,a.output);
    unsigned char *params=malloc(wl.parameter_bytes);CHECK(params);ok(lie_qwen_attn_weights_parameters(weights,norm.mode,params,wl.parameter_bytes,&e),&e);
    upload(a.prep.q_scale,params+wl.q_offset,a.prep.q_scale.bytes);upload(a.prep.k_scale,params+wl.k_offset,a.prep.k_scale.bytes);
    upload(a.prep.i_scale,params+wl.iq_offset,a.prep.i_scale.bytes);upload(a.index.scale,params+wl.ik_offset,a.index.scale.bytes);upload(a.prep.inv_freq,params+wl.inv_offset,a.prep.inv_freq.bytes);free(params);
    uint16_t *x=malloc(a.input.x.bytes);CHECK(x);for(size_t i=0;i<a.input.x.bytes/2;++i)x[i]=bf16(((int)((i*73)%101)-50)/2048.0f);upload(a.input.x,x,a.input.x.bytes);free(x);
    /* Nonzero finite KV history; raw index history/pools are coherently zero. */
    fill(a.prep.k,0x19);fill(a.prep.v,0xe7);fill(a.prep.index_keys,0);fill(a.index.pooled,0);
    uint16_t *scale=malloc(a.prep.k_scales.bytes);CHECK(scale);for(size_t i=0;i<a.prep.k_scales.bytes/2;++i)scale[i]=0x3800;
    upload(a.prep.k_scales,scale,a.prep.k_scales.bytes);upload(a.prep.v_scales,scale,a.prep.v_scales.bytes);free(scale);upload(a.prep.position,&pos,4);
    for(unsigned i=0;i<45;++i) { copy(*pb[i],*pa[i]); }
    CUDA(cudaStreamSynchronize(stream));
    lie_cuda_span history[]={a.prep.k,a.prep.v,a.prep.k_scales,a.prep.v_scales,a.prep.index_keys,a.index.pooled},saved[6];
    for(unsigned i=0;i<6;++i){saved[i]=device(history[i].bytes);copy(saved[i],history[i]);}
    submit(&a);CHECK(!status(a.status));compiled(b);equal_outputs(&a,&b);
    double ia=0,oa=0,ir=projection_check(a.input,raw_in,&ia),orr=projection_check(a.output,raw_out,&oa);
    for(unsigned i=0;i<6;++i) { copy(history[i],saved[i]); }
    partition(&a,&b,pos);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));submit(&a);CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    for(unsigned i=0;i<6;++i) { copy(history[i],saved[i]); }
    CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status));equal_outputs(&a,&b);
    /* Same captured graph must recover after faults without host-stage gates. */
    fault(exec,&a,a.prep.position,0xffffffffu,15);
    fault(exec,&a,sub(a.input.x,0,2),0x7fc0u,15);
    fault(exec,&a,sub(a.prep.q_scale,0,4),0x7fc00000u,15);
    if(pos+rows>=4) fault(exec,&a,sub(a.index.scale,0,4),0x7fc00000u,14);
    fault(exec,&a,sub(a.output.scales,0,2),0x7fc0u,16);
    CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a.status));equal_outputs(&a,&b);
    /* All immutable matrix/normalization/input spans and committed history. */
    unsigned immutable[]={0,2,3,4,5,17,35,36,37,38,40,41,42};for(unsigned j=0;j<sizeof(immutable)/sizeof(*immutable);++j){unsigned i=immutable[j];exact(*pa[i],*pb[i],pa[i]->bytes);}
    for(unsigned i=0;i<6;++i) {
        size_t lo=i==5?(size_t)(pos/4)*128*2:(size_t)pos*history[i].bytes/cap;
        size_t hi=i==5?(size_t)((pos+rows)/4)*128*2:(size_t)(pos+rows)*history[i].bytes/cap;
        exact(history[i],saved[i],lo);exact(sub(history[i],hi,history[i].bytes-hi),sub(saved[i],hi,saved[i].bytes-hi),history[i].bytes-hi);drop(saved[i]);
    }
    printf("{\"scope\":\"original-attention-branch-synthetic-activations-history\",\"layer\":%u,\"rows\":%u,\"prefill\":%u,\"capacity\":%u,\"position\":%u,\"payload_bytes\":%llu,\"norm_calibration_bytes\":%llu,\"norm_mode\":%u,\"input_max_abs\":%.9g,\"output_max_abs\":%.9g,\"input_bound_ratio\":%.9g,\"output_bound_ratio\":%.9g,\"compiled_reference_exact\":true,\"chunk_graph_exact\":true,\"fault_recovery\":true,\"committed_prefix_immutable\":true}\n",layer,rows,mode,cap,pos,(unsigned long long)wl.payload_bytes,(unsigned long long)norm.payload_bytes,norm.mode,ia,oa,ir,orr);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));drop(raw_in);drop(raw_out);release(&a);release(&b);for(unsigned i=0;i<6;++i)DRIVER(cuModuleUnload(modules[i]));CUDA(cudaStreamDestroy(stream));lie_qwen_attn_weights_close(&weights);lie_weight_index_close(&idx);return 0;
}
