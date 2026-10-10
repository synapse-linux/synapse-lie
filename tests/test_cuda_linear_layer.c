/* SPDX-License-Identifier: MIT */
/* Original layer-0 weights, synthetic activations. Composition qualification,
 * not a full-model quality or performance measurement. All copies use stream. */
#include "lie/cuda_linear_layer.h"
#include "lie/cuda_affine4.h"
#include "lie/cuda_qwen_weights.h"
#include "lie/qwen_hc_weights.h"
#include "lie/qwen_gdn_weights.h"
#include "lie/qwen_moe_weights.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
extern cudaError_t lie_test_moe_shared_gate(const void *,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_moe_router(const void *,const void *,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_moe_select(const void *,unsigned,unsigned,unsigned,void *,void *,cudaStream_t);
extern cudaError_t lie_test_hc_writeback(const lie_cuda_hc_writeback_args *,void *);
extern cudaError_t lie_test_affine4_expand(const void *,unsigned,unsigned,void *,cudaStream_t);
/* Private candidate checker is exercised separately for every fault bit. */
extern lie_status lie_cuda_linear_check(const lie_cuda_linear_layer_args *,lie_error *);
static cudaStream_t stream;static lie_error error;static void *allocations[512];static unsigned allocated;
static uint64_t allocated_bytes;static const char *phase="loading";
static void ok(lie_status s) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static uint16_t bf16(float x) { uint32_t u;memcpy(&u,&x,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static float f32(uint16_t x) { uint32_t u=(uint32_t)x<<16;float f;memcpy(&f,&u,4);return f; }
static lie_cuda_span device(size_t n) {
    if (!n) return (lie_cuda_span){0};
    CHECK(allocated<512);void *p=NULL;CUDA(cudaMalloc(&p,n));allocations[allocated++]=p;allocated_bytes+=n;return (lie_cuda_span){p,n};
}
static lie_cuda_span slice(lie_cuda_span s,size_t at,size_t n) { CHECK(at<=s.bytes && n<=s.bytes-at);return (lie_cuda_span){(char*)s.data+at,n}; }
static void upload(lie_cuda_span s,const void *p,size_t n) { CHECK(n<=s.bytes);CUDA(cudaMemcpyAsync(s.data,p,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void copy(lie_cuda_span to,lie_cuda_span from,size_t n) { CHECK(n<=to.bytes && n<=from.bytes);CUDA(cudaMemcpyAsync(to.data,from.data,n,cudaMemcpyDeviceToDevice,stream)); }
static void *readback(lie_cuda_span s,size_t n) { CHECK(n<=s.bytes);void *p=malloc(n);CHECK(p);CUDA(cudaMemcpyAsync(p,s.data,n,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b,size_t n) {
    unsigned char *x=readback(a,n),*y=readback(b,n);
    if (memcmp(x,y,n)) for (size_t i=0;i<n;++i) if (x[i]!=y[i]) { fprintf(stderr,"Exact mismatch: %s, byte %zu (%02x vs %02x)\n",phase,i,x[i],y[i]);break; }
    CHECK(!memcmp(x,y,n));free(x);free(y);
}
static void preserved(lie_cuda_span a,const void *original,size_t n) { void *p=readback(a,n);CHECK(!memcmp(p,original,n));free(p); }
static void sentinel(lie_cuda_span a) { unsigned char *p=readback(a,a.bytes);for (size_t i=0;i<a.bytes;++i) CHECK(p[i]==0xa5);free(p); }
static unsigned status(const lie_cuda_linear_layer_args *a) { unsigned *p=readback(a->status,4),v=*p;free(p);return v; }
static void submit(const lie_cuda_linear_layer_args *a) { ok(lie_cuda_linear_layer_enqueue(a,&error)); }
static void row_count(lie_cuda_linear_layer_args *a,unsigned rows) {
    a->attention_hc.rows=a->mlp_hc.rows=a->gdn.gdn.rows=a->gdn.input.m=a->gdn.output.m=a->moe.plan.rows=rows;
}
static void runtime(lie_cuda_linear_layer_args *a,unsigned rows) {
    row_count(a,rows);
    lie_cuda_hc_args *hc[]={&a->attention_hc,&a->mlp_hc};lie_cuda_hc_sizes hs;
    for (unsigned j=0;j<2;++j) {
        ok(lie_cuda_hc_layout(hc[j],&hs,&error));
        for (unsigned i=0;i<LIE_HC_DOWN_WORDS;++i) if (i!=LIE_HC_SCALE) hc[j]->buffers[i]=device(hs.bytes[i]);
    }
    lie_cuda_gdn_sizes gs;ok(lie_cuda_gdn_layout(&a->gdn.gdn,&gs,&error));
    for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) if (i!=LIE_GDN_CONV_WEIGHT && i!=LIE_GDN_A_LOG && i!=LIE_GDN_DT_BIAS && i!=LIE_GDN_NORM)
        a->gdn.gdn.buffers[i]=device(gs.bytes[i]);
    a->gdn.input.x=a->attention_hc.buffers[LIE_HC_MIXED];a->gdn.input.sums=a->attention_hc.buffers[LIE_HC_MIX_SUMS];a->gdn.input.output=a->gdn.gdn.buffers[LIE_GDN_PROJECTION];
    a->gdn.output.x=a->gdn.gdn.buffers[LIE_GDN_OUTPUT];a->gdn.output.sums=a->gdn.gdn.buffers[LIE_GDN_SUMS];a->gdn.output.output=device((size_t)rows*a->attention_hc.dims*2);
    a->moe.x=a->mlp_hc.buffers[LIE_HC_MIXED];a->moe.output=(lie_cuda_span){0};lie_cuda_moe_sizes ms;ok(lie_cuda_moe_pairs_layout(&a->moe,&ms,&error));
    a->moe.logits=device(ms.logits);a->moe.weights=device(ms.weights);a->moe.act=device(ms.act);a->moe.pair_output=device(ms.pair_output);
    a->moe.plan.picks=device(ms.plan.picks_bytes);a->moe.plan.members=device(ms.plan.members_bytes);a->moe.plan.items=device(ms.plan.items_bytes);
    a->moe.plan.counts=device(ms.plan.counts_bytes);a->moe.plan.rank=device(ms.plan.rank_bytes);a->moe.plan.hist=device(ms.plan.hist_bytes);
    a->input=device(hs.bytes[LIE_HC_H]);a->output=device(hs.bytes[LIE_HC_H]);a->output_pss=device(hs.bytes[LIE_HC_PSS]);a->status=device(4);
}
static void frag_upload(const unsigned char *raw,lie_affine4_layout r,lie_affine4_layout f,lie_cuda_span *words,lie_cuda_span *scales,lie_cuda_span *biases) {
    unsigned char *p=malloc(f.bytes);CHECK(p);ok(lie_affine4_pack(r.rows,r.columns,raw,r.bytes,p,f.bytes,&error));
    lie_cuda_span all=device(f.bytes);upload(all,p,f.bytes);free(p);
    *words=slice(all,0,f.words_bytes);*scales=slice(all,f.scales_offset,f.biases_offset-f.scales_offset);*biases=slice(all,f.biases_offset,f.bytes-f.biases_offset);
}
static uint64_t hc_weights(lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_qwen_norm_mode mode,const char *stem,lie_cuda_hc_args *a) {
    lie_qwen_hc_weights *w=NULL;ok(lie_qwen_hc_weights_open(idx,c,stem,1,&w,&error));lie_qwen_hc_weight_layout l;ok(lie_qwen_hc_weights_layout(w,&l,&error));
    for (unsigned i=0;i<2;++i) {
        lie_affine4_layout raw=i?l.up_raw:l.down_raw,frag=i?l.up_frag:l.down_frag;unsigned at=i?LIE_HC_UP_WORDS:LIE_HC_DOWN_WORDS;
        unsigned char *p=malloc(raw.bytes);CHECK(p);ok(lie_qwen_hc_weights_matrix(w,i,p,raw.bytes,&error));
        frag_upload(p,raw,frag,&a->buffers[at],&a->buffers[at+1],&a->buffers[at+2]);free(p);
    }
    void *p=malloc(l.scale_bytes);CHECK(p);ok(lie_qwen_hc_weights_scale(w,mode,p,l.scale_bytes,&error));a->buffers[LIE_HC_SCALE]=device(l.scale_bytes);upload(a->buffers[LIE_HC_SCALE],p,l.scale_bytes);free(p);
    lie_qwen_hc_weights_close(&w);return l.payload_bytes;
}
static uint64_t gdn_weights(lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_cuda_gdn_block_args *a) {
    lie_qwen_gdn_weights *w=NULL;ok(lie_qwen_gdn_weights_open(idx,c,0,&w,&error));lie_qwen_gdn_weight_layout l;ok(lie_qwen_gdn_weights_layout(w,&l,&error));
    for (unsigned i=0;i<2;++i) {
        lie_affine4_layout raw=i?l.output_raw:l.input_raw,frag=i?l.output_frag:l.input_frag;lie_cuda_qmm_args *q=i?&a->output:&a->input;
        unsigned char *p=malloc(raw.bytes);CHECK(p);ok(lie_qwen_gdn_weights_matrix(w,i,p,raw.bytes,&error));frag_upload(p,raw,frag,&q->words,&q->scales,&q->biases);free(p);
    }
    unsigned char *p=malloc(l.parameter_bytes);CHECK(p);ok(lie_qwen_gdn_weights_parameters(w,p,l.parameter_bytes,&error));
    unsigned ids[]={LIE_GDN_CONV_WEIGHT,LIE_GDN_A_LOG,LIE_GDN_DT_BIAS,LIE_GDN_NORM};size_t at[]={0,l.a_log_offset,l.dt_bias_offset,l.norm_offset};
    lie_cuda_gdn_sizes gs;ok(lie_cuda_gdn_layout(&a->gdn,&gs,&error));
    for (unsigned i=0;i<4;++i) { a->gdn.buffers[ids[i]]=device(gs.bytes[ids[i]]);upload(a->gdn.buffers[ids[i]],p+at[i],gs.bytes[ids[i]]); }
    free(p);lie_qwen_gdn_weights_close(&w);return l.payload_bytes;
}
static void expand(lie_cuda_span gpu,lie_affine4_layout raw,lie_cuda_span out) {
    lie_cuda_affine4_expand_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=raw.rows,.columns=raw.columns,.stream=stream,
        .words=slice(gpu,0,raw.words_bytes),.scales=slice(gpu,raw.scales_offset,raw.biases_offset-raw.scales_offset),.biases=slice(gpu,raw.biases_offset,raw.bytes-raw.biases_offset),.output=out};
    ok(lie_cuda_affine4_expand_enqueue(&a,&error));
}
static void expansion_fixture(void) {
    lie_affine4_layout l;ok(lie_affine4_plan(7,96,0,&l,&error));unsigned char *p=malloc(l.bytes);CHECK(p);
    for (size_t i=0;i<l.words_bytes;++i) p[i]=(unsigned char)(i*73+19);
    for (unsigned i=0;i<21;++i) { uint16_t s=bf16((float)(1+i%7)/1024),b=bf16(((int)(i%11)-5)/512.0f);memcpy(p+l.scales_offset+i*2,&s,2);memcpy(p+l.biases_offset+i*2,&b,2); }
    lie_cuda_span raw=device(l.bytes),out=device(7*96*2),ref=device(out.bytes);upload(raw,p,l.bytes);free(p);expand(raw,l,out);
    CUDA(lie_test_affine4_expand(raw.data,7,96,ref.data,stream));phase="ragged affine4 expansion";exact(out,ref,out.bytes);
}
static uint64_t moe_weights(lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_cuda_moe_args *a) {
    lie_qwen_moe_weights *w=NULL;ok(lie_qwen_moe_weights_open(idx,c,"language_model.model.layers.0.mlp",&w,&error));
    lie_qwen_moe_weight_layout l;ok(lie_qwen_moe_weights_layout(w,&l,&error));
    a->gate_up=device(l.gate_up_expert_bytes*l.experts);a->down=device(l.down_expert_bytes*l.experts);a->router=device(l.router_bytes);
    /* At most one raw matrix and one packed expert plane in host staging. */
    for (unsigned down=0;down<2;++down) {
        lie_affine4_layout raw=down?l.down_raw:l.gate_raw;size_t packed_n=down?l.down_expert_bytes:l.gate_up_expert_bytes;unsigned matrices=down?1:2;
        unsigned char *p=malloc(raw.bytes),*packed=malloc(packed_n);CHECK(p&&packed);
        for (unsigned expert=0;expert<l.experts;++expert) {
            memset(packed,0,packed_n);
            for (unsigned mat=0;mat<matrices;++mat) { ok(lie_qwen_moe_weights_expert(w,expert,down?2:mat,p,raw.bytes,&error));ok(lie_expert4_pack(raw.rows,raw.columns,matrices,mat,p,raw.bytes,packed,packed_n,&error)); }
            upload(slice(down?a->down:a->gate_up,(size_t)expert*packed_n,packed_n),packed,packed_n);
        }
        free(packed);free(p);
    }
    void *p=malloc(l.router_source_bytes);CHECK(p);ok(lie_qwen_moe_weights_router(w,p,l.router_source_bytes,&error));upload(a->router,p,l.router_source_bytes);free(p);
    p=malloc(l.shared_gate_raw.bytes);CHECK(p);ok(lie_qwen_moe_weights_shared_gate(w,p,l.shared_gate_raw.bytes,&error));
    lie_cuda_span raw=device(l.shared_gate_raw.bytes),ref=device((size_t)c->hidden*2);upload(raw,p,l.shared_gate_raw.bytes);free(p);
    lie_cuda_span shared=slice(a->router,l.router_source_bytes,ref.bytes);expand(raw,l.shared_gate_raw,shared);
    CUDA(lie_test_moe_shared_gate(raw.data,c->hidden,ref.data,stream));phase="original shared gate expansion";exact(shared,ref,ref.bytes);
    lie_qwen_moe_weights_close(&w);return l.payload_bytes;
}
static void initial_copy(lie_cuda_linear_layer_args *b,const lie_cuda_linear_layer_args *a) {
    copy(b->input,a->input,a->input.bytes);
    const unsigned ids[]={LIE_GDN_STATE_IN,LIE_GDN_CONV_IN};
    for (unsigned i=0;i<2;++i) copy(b->gdn.gdn.buffers[ids[i]],a->gdn.gdn.buffers[ids[i]],a->gdn.gdn.buffers[ids[i]].bytes);
}
static void candidates(const lie_cuda_linear_layer_args *a,const lie_cuda_linear_layer_args *b) {
    CHECK(!status(a) && !status(b));exact(a->output,b->output,a->output.bytes);exact(a->output_pss,b->output_pss,a->output_pss.bytes);
    const unsigned ids[]={LIE_GDN_STATE_OUT,LIE_GDN_CONV_OUT};for (unsigned i=0;i<2;++i) exact(a->gdn.gdn.buffers[ids[i]],b->gdn.gdn.buffers[ids[i]],a->gdn.gdn.buffers[ids[i]].bytes);
}
static void upstream_graph(lie_cuda_linear_layer_args *a,const lie_cuda_linear_layer_args *reference) {
    lie_cuda_span guard=device(4);unsigned zero=0,failed=1;upload(guard,&zero,4);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_linear_layer_guard_enqueue(a,guard,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    CUDA(cudaGraphLaunch(exec,stream));phase="zero upstream guard";candidates(a,reference);
    upload(guard,&failed,4);lie_cuda_span spans[]={a->output,a->output_pss,a->gdn.gdn.buffers[LIE_GDN_STATE_OUT],a->gdn.gdn.buffers[LIE_GDN_CONV_OUT]};
    for(unsigned i=0;i<4;++i)CUDA(cudaMemsetAsync(spans[i].data,0xa5,spans[i].bytes,stream));
    CUDA(cudaGraphLaunch(exec,stream));CHECK(status(a)==LIE_LINEAR_UPSTREAM);for(unsigned i=0;i<4;++i)sentinel(spans[i]);
    preserved(guard,&failed,4);upload(guard,&zero,4);CUDA(cudaGraphLaunch(exec,stream));phase="upstream guard graph recovery";candidates(a,reference);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));
}
static void decomposed(lie_cuda_linear_layer_args *a) {
    lie_cuda_hc_writeback_args w={.abi_version=1,.struct_bytes=sizeof(w),.rows=a->attention_hc.rows,.dims=a->attention_hc.dims,.streams=a->attention_hc.streams,.stream=stream,
        .h=a->input,.hout=a->attention_hc.buffers[LIE_HC_H],.pss=a->attention_hc.buffers[LIE_HC_PSS]};
    ok(lie_cuda_hc_writeback_enqueue(&w,&error));ok(lie_cuda_hc_enqueue(&a->attention_hc,&error));
    /* Ordinary GDN recalculates input sums; ordinary MoE materializes BF16 sum. */
    ok(lie_cuda_gdn_block_enqueue(&a->gdn,&error));w.mode=1;w.h=w.hout;w.hout=a->mlp_hc.buffers[LIE_HC_H];w.pss=a->mlp_hc.buffers[LIE_HC_PSS];
    w.branch=a->gdn.output.output;w.inject=a->attention_hc.buffers[LIE_HC_INJECT];ok(lie_cuda_hc_writeback_enqueue(&w,&error));ok(lie_cuda_hc_enqueue(&a->mlp_hc,&error));
    lie_cuda_moe_args moe=a->moe;moe.output=device((size_t)w.rows*w.dims*2);ok(lie_cuda_moe_enqueue(&moe,&error));
    w.h=w.hout;w.hout=a->output;w.pss=a->output_pss;w.branch=moe.output;w.inject=a->mlp_hc.buffers[LIE_HC_INJECT];ok(lie_cuda_hc_writeback_enqueue(&w,&error));
    lie_cuda_span ref=device(a->output.bytes);CUDA(lie_test_hc_writeback(&w,ref.data));phase="independent residual writeback";exact(ref,a->output,a->output.bytes);
    ok(lie_cuda_linear_check(a,&error));
}
static double router_check(const lie_cuda_linear_layer_args *a) {
    const lie_cuda_moe_args *m=&a->moe;size_t n=(size_t)m->plan.rows*m->plan.experts,pairs=(size_t)m->plan.rows*m->plan.slots;
    lie_cuda_span env=device(n*16),picks=device(pairs*4),weights=device(pairs*4);
    CUDA(lie_test_moe_router(m->x.data,m->router.data,m->plan.rows,m->plan.experts,m->dims,m->input_stride,env.data,stream));
    float *x=readback(m->logits,n*4);double *bound=readback(env,n*16),maximum=0;
    for (size_t i=0;i<n;++i) { double delta=fabs(x[i]-bound[i*2]),radius=bound[i*2+1];CHECK(isfinite(x[i]) && isfinite(radius) && delta<=radius);if (radius && delta/radius>maximum) maximum=delta/radius; }
    free(x);free(bound);CUDA(lie_test_moe_select(m->logits.data,m->plan.rows,m->plan.experts,m->plan.slots,picks.data,weights.data,stream));
    phase="independent router selection";exact(m->plan.picks,picks,pairs*4);x=readback(m->weights,pairs*4);float *y=readback(weights,pairs*4);
    for (size_t i=0;i<pairs;++i) { CHECK(isfinite(x[i]) && x[i]>=0 && x[i]<=1);CHECK(abs((int)bf16(x[i])-(int)bf16(y[i]))<=1); }free(x);free(y);return maximum;
}
static void chunks(const lie_cuda_linear_layer_args *a) {
    lie_cuda_linear_layer_args b=*a;runtime(&b,a->attention_hc.rows<7?a->attention_hc.rows:7);
    const unsigned in[]={LIE_GDN_STATE_IN,LIE_GDN_CONV_IN},out[]={LIE_GDN_STATE_OUT,LIE_GDN_CONV_OUT};
    for (unsigned i=0;i<2;++i) copy(b.gdn.gdn.buffers[in[i]],a->gdn.gdn.buffers[in[i]],a->gdn.gdn.buffers[in[i]].bytes);
    size_t hstride=a->output.bytes/a->attention_hc.rows,pstride=a->output_pss.bytes/a->attention_hc.rows;
    for (unsigned at=0;at<a->attention_hc.rows;) {
        unsigned n=at?7:1;if (n>a->attention_hc.rows-at) n=a->attention_hc.rows-at;row_count(&b,n);b.input=slice(a->input,at*hstride,n*hstride);submit(&b);CHECK(!status(&b));
        phase="uneven chunk residual";exact(b.output,slice(a->output,at*hstride,n*hstride),n*hstride);phase="uneven chunk PSS";exact(b.output_pss,slice(a->output_pss,at*pstride,n*pstride),n*pstride);
        for (unsigned i=0;i<2;++i) copy(b.gdn.gdn.buffers[in[i]],b.gdn.gdn.buffers[out[i]],b.gdn.gdn.buffers[in[i]].bytes);
        at+=n;
    }
    phase="uneven chunk recurrent candidate";for (unsigned i=0;i<2;++i) exact(a->gdn.gdn.buffers[out[i]],b.gdn.gdn.buffers[out[i]],a->gdn.gdn.buffers[out[i]].bytes);
}
static void faults(lie_cuda_linear_layer_args *a) {
    uint16_t *original=readback(a->input,2),nan=0x7fc0;upload(a->input,&nan,2);
    CUDA(cudaMemsetAsync(a->output.data,0xa5,a->output.bytes,stream));CUDA(cudaMemsetAsync(a->output_pss.data,0xa5,a->output_pss.bytes,stream));
    submit(a);CHECK(status(a)==LIE_LINEAR_MOE_FAULT);sentinel(a->output);sentinel(a->output_pss);upload(a->input,original,2);free(original);submit(a);CHECK(!status(a));
    lie_cuda_span spans[]={a->gdn.gdn.buffers[LIE_GDN_STATE_OUT],a->gdn.gdn.buffers[LIE_GDN_CONV_OUT],a->output,a->output_pss};
    unsigned bytes[]={4,2,2,4},bits[]={LIE_LINEAR_STATE_NONFINITE,LIE_LINEAR_CONV_NONFINITE,LIE_LINEAR_OUTPUT_NONFINITE,LIE_LINEAR_PSS_NONFINITE};uint32_t f_nan=0x7fc00000;
    for (unsigned i=0;i<4;++i) {
        lie_cuda_span tail=slice(spans[i],spans[i].bytes-bytes[i],bytes[i]);void *saved=readback(tail,bytes[i]);
        upload(tail,bytes[i]==4?(void*)&f_nan:(void*)&nan,bytes[i]);ok(lie_cuda_linear_check(a,&error));CHECK(status(a)==bits[i]);
        upload(tail,saved,bytes[i]);free(saved);ok(lie_cuda_linear_check(a,&error));CHECK(!status(a));
    }
}
int main(int argc,char **argv) {
    CHECK((argc==4 || (argc==5 && !strcmp(argv[4],"core"))) && (!strcmp(argv[2],"decode") || !strcmp(argv[2],"prefill")));unsigned mode=!strcmp(argv[2],"prefill"),rows=0;
    if (!strcmp(argv[3],"1")) rows=1;else if (!strcmp(argv[3],"7")) rows=7;else if (!strcmp(argv[3],"33")) rows=33;CHECK(rows);
    lie_weight_index *idx=NULL;lie_qwen_mlx_config c;ok(lie_weight_index_open(argv[1],&idx,&error));ok(lie_qwen_mlx_config_load(idx,&c,&error));
    CHECK(c.hidden==2560 && c.experts==512 && c.top_k==10 && c.layer_types[0]==LIE_QWEN_LINEAR);
    for (unsigned i=0;i<c.ple_count;++i) CHECK(c.ple_layers[i]!=0);
    lie_qwen_norm_convention norm;ok(lie_qwen_norm_detect(idx,&c,&norm,&error));CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));expansion_fixture();
    lie_cuda_linear_layer_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.attention_hc=(lie_cuda_hc_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_hc_args),.rows=rows,.dims=c.hidden,.streams=c.hc_streams,.low=c.hc_lowrank,.has_inject=1,.prefill=mode,.epsilon=(float)c.rms_epsilon,.stream=stream};a.mlp_hc=a.attention_hc;
    a.gdn=(lie_cuda_gdn_block_args){.abi_version=1,.struct_bytes=sizeof(a.gdn),.gdn={.abi_version=1,.struct_bytes=sizeof(lie_cuda_gdn_args),.mode=mode,.rows=rows,.nk=c.key_heads,.nv=c.value_heads,.epsilon=(float)c.rms_epsilon,.stream=stream}};
    ok(lie_cuda_gdn_prepare(&a.gdn.gdn.launch,&error));lie_cuda_gdn_sizes gs;ok(lie_cuda_gdn_layout(&a.gdn.gdn,&gs,&error));
    a.gdn.input=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_qmm_args),.m=rows,.n=gs.projection_width,.k=c.hidden,.input_stride=c.hidden,.mode=mode,.stream=stream};
    a.gdn.output=a.gdn.input;a.gdn.output.n=c.hidden;a.gdn.output.k=a.gdn.output.input_stride=c.value_heads*128;
    a.moe=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(a.moe),.dims=c.hidden,.width=c.moe_width,.input_stride=c.hidden,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=c.top_k+1,.experts=c.experts+1,.prefill=mode,.stream=stream}};ok(lie_cuda_experts_prepare(&a.moe.launch,&error));
    lie_qwen_model_weights *catalogue=NULL;lie_cuda_qwen_weights *store=NULL;uint64_t payload=0;
    if(argc==5) {
        ok(lie_qwen_model_weights_bind(idx,&c,&catalogue,&error));ok(lie_qwen_model_weights_verify(catalogue,&error));
        const lie_cuda_qwen_weight_options budget={3ull*1024*1024*1024,1024ull*1024*1024};
        ok(lie_cuda_qwen_weights_create(catalogue,&budget,&store,&error));ok(lie_cuda_qwen_weights_load(store,1,&error));ok(lie_cuda_qwen_weights_pin(store,&error));
        const lie_cuda_qwen_layer_weights *w=lie_cuda_qwen_weights_layer(store,0);CHECK(w);
        lie_cuda_hc_args *h[]={&a.attention_hc,&a.mlp_hc};
        for(unsigned i=0;i<2;++i) {
            h[i]->buffers[LIE_HC_DOWN_WORDS]=w->hc[i].down.words;h[i]->buffers[LIE_HC_DOWN_SCALES]=w->hc[i].down.scales;h[i]->buffers[LIE_HC_DOWN_BIASES]=w->hc[i].down.biases;
            h[i]->buffers[LIE_HC_UP_WORDS]=w->hc[i].up.words;h[i]->buffers[LIE_HC_UP_SCALES]=w->hc[i].up.scales;h[i]->buffers[LIE_HC_UP_BIASES]=w->hc[i].up.biases;h[i]->buffers[LIE_HC_SCALE]=w->hc[i].scale;
        }
        a.gdn.input.words=w->branch.input.words;a.gdn.input.scales=w->branch.input.scales;a.gdn.input.biases=w->branch.input.biases;
        a.gdn.output.words=w->branch.output.words;a.gdn.output.scales=w->branch.output.scales;a.gdn.output.biases=w->branch.output.biases;
        const lie_qwen_layer_weights *l=lie_qwen_model_weights_layer(catalogue,0);const lie_qwen_gdn_weight_layout *g=&l->gdn_layout;
        unsigned ids[]={LIE_GDN_CONV_WEIGHT,LIE_GDN_A_LOG,LIE_GDN_DT_BIAS,LIE_GDN_NORM};size_t offsets[]={0,g->a_log_offset,g->dt_bias_offset,g->norm_offset};
        for(unsigned i=0;i<4;++i)a.gdn.gdn.buffers[ids[i]]=slice(w->branch.parameters,offsets[i],gs.bytes[ids[i]]);
        a.moe.router=w->router;a.moe.gate_up=w->gate_up;a.moe.down=w->down;payload=l->payload_bytes;
    } else {
        payload=hc_weights(idx,&c,norm.mode,"language_model.model.layers.0.attn_hyper_connection",&a.attention_hc);
        payload+=hc_weights(idx,&c,norm.mode,"language_model.model.layers.0.mlp_hyper_connection",&a.mlp_hc);payload+=gdn_weights(idx,&c,&a.gdn);payload+=moe_weights(idx,&c,&a.moe);
    }
    runtime(&a,rows);
    uint16_t *input=malloc(a.input.bytes),*conv=malloc(gs.bytes[LIE_GDN_CONV_IN]);float *state=malloc(gs.bytes[LIE_GDN_STATE_IN]);CHECK(input&&conv&&state);
    for (size_t i=0;i<a.input.bytes/2;++i) input[i]=bf16(((int)((i*73+i/2560*31)%251)-125)/64.0f);
    for (size_t i=0;i<gs.bytes[LIE_GDN_CONV_IN]/2;++i) conv[i]=bf16(((int)((i*23)%101)-50)/4096.0f);
    for (size_t i=0;i<gs.bytes[LIE_GDN_STATE_IN]/4;++i) state[i]=((int)((i*19)%101)-50)/8192.0f;
    upload(a.input,input,a.input.bytes);upload(a.gdn.gdn.buffers[LIE_GDN_CONV_IN],conv,gs.bytes[LIE_GDN_CONV_IN]);upload(a.gdn.gdn.buffers[LIE_GDN_STATE_IN],state,gs.bytes[LIE_GDN_STATE_IN]);
    submit(&a);CHECK(!status(&a));uint16_t *output=readback(a.output,a.output.bytes);double amplitude=0;int changed=0;
    for (size_t i=0;i<a.output.bytes/2;++i) { CHECK(isfinite(f32(output[i])));if (fabs(f32(output[i]))>amplitude) amplitude=fabs(f32(output[i]));changed|=output[i]!=input[i]; }CHECK(amplitude>0 && changed);free(output);
    double ratio=router_check(&a);lie_cuda_linear_layer_args b=a;runtime(&b,rows);initial_copy(&b,&a);decomposed(&b);phase="decomposed candidate equivalence";candidates(&a,&b);chunks(&a);upstream_graph(&a,&b);
    cudaGraph_t graph;cudaGraphExec_t executable;CUDA(cudaStreamSynchronize(stream));CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));submit(&a);CUDA(cudaStreamEndCapture(stream,&graph));
    CUDA(cudaGraphInstantiate(&executable,graph,0));CUDA(cudaGraphLaunch(executable,stream));CUDA(cudaGraphLaunch(executable,stream));phase="graph candidate equivalence";candidates(&a,&b);
    preserved(a.input,input,a.input.bytes);preserved(a.gdn.gdn.buffers[LIE_GDN_STATE_IN],state,gs.bytes[LIE_GDN_STATE_IN]);preserved(a.gdn.gdn.buffers[LIE_GDN_CONV_IN],conv,gs.bytes[LIE_GDN_CONV_IN]);
    faults(&a);phase="fault recovery equivalence";candidates(&a,&b);preserved(a.input,input,a.input.bytes);preserved(a.gdn.gdn.buffers[LIE_GDN_STATE_IN],state,gs.bytes[LIE_GDN_STATE_IN]);preserved(a.gdn.gdn.buffers[LIE_GDN_CONV_IN],conv,gs.bytes[LIE_GDN_CONV_IN]);
    printf("{\"scope\":\"original-layer0-linear-synthetic-activations\",\"rows\":%u,\"prefill\":%u,\"payload_bytes\":%llu,\"norm_payload_bytes\":%llu,\"device_allocation_bytes\":%llu,\"output_max_abs\":%.9g,\"router_bound_ratio\":%.9g,\"decomposed_exact\":true,\"chunk_exact\":true,\"graph_replays\":2,\"inputs_immutable\":true,\"fault_bits_checked\":63,\"fault_output_preserved\":true,\"upstream_guard_graph_exact\":true,\"affine4_expand_exact\":true}\n",rows,mode,(unsigned long long)payload,(unsigned long long)norm.payload_bytes,(unsigned long long)allocated_bytes,amplitude,ratio);
    CUDA(cudaGraphExecDestroy(executable));CUDA(cudaGraphDestroy(graph));CUDA(cudaStreamSynchronize(stream));while (allocated) CUDA(cudaFree(allocations[--allocated]));CUDA(cudaStreamDestroy(stream));
    if(store) {
        lie_cuda_qwen_weight_state st;ok(lie_cuda_qwen_weights_snapshot(store,&st,&error));
        printf("{\"weight_owner\":\"shared-c17-core\",\"source_bytes\":%llu,\"peak_weight_device_bytes\":%llu,\"peak_staging_bytes\":%llu,\"additional_norm_bytes\":%llu,\"constant_bytes\":280}\n",(unsigned long long)st.source_bytes,(unsigned long long)st.peak_device_bytes,(unsigned long long)st.peak_staging_bytes,(unsigned long long)norm.payload_bytes);
        ok(lie_cuda_qwen_weights_unpin(store,&error));ok(lie_cuda_qwen_weights_close(&store,&error));lie_qwen_model_weights_close(&catalogue);
    }
    free(state);free(conv);free(input);lie_weight_index_close(&idx);return 0;
}
