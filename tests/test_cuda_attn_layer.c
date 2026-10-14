/* SPDX-License-Identifier: MIT */
/* Original layer-3 weights, synthetic activations. Composition qualification,
 * not a full-model quality or performance measurement. All copies use stream. */
#include "lie/cuda_attn_layer.h"
#include "lie/cuda_affine4.h"
#include "lie/qwen_hc_weights.h"
#include "lie/qwen_attn_weights.h"
#include "lie/qwen_moe_weights.h"
#include "attn_block_fixture.h"
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
#define DRIVER(x) do { CUresult r=(x);if(r!=CUDA_SUCCESS) { const char *m=NULL;cuGetErrorString(r,&m);fprintf(stderr,"Driver at %d: %s\n",__LINE__,m);exit(3); } } while(0)
extern cudaError_t lie_test_qsa_reference(const lie_cuda_qsa_select_args *,void *);
static CUfunction refs[6];static unsigned position,capacity;static lie_cuda_span original_cache[6];
extern cudaError_t lie_test_moe_shared_gate(const void *,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_moe_router(const void *,const void *,unsigned,unsigned,unsigned,unsigned,void *,cudaStream_t);
extern cudaError_t lie_test_moe_select(const void *,unsigned,unsigned,unsigned,void *,void *,cudaStream_t);
extern cudaError_t lie_test_hc_writeback(const lie_cuda_hc_writeback_args *,void *);
extern cudaError_t lie_test_affine4_expand(const void *,unsigned,unsigned,void *,cudaStream_t);
/* Private candidate checker is exercised separately for every fault bit. */
extern lie_status lie_cuda_attn_layer_check(const lie_cuda_attn_layer_args *,lie_error *);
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
static void *readback(lie_cuda_span s,size_t n) { CHECK(n<=s.bytes);void *p=malloc(n?n:1);CHECK(p);CUDA(cudaMemcpyAsync(p,s.data,n,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b,size_t n) {
    unsigned char *x=readback(a,n),*y=readback(b,n);
    if (memcmp(x,y,n)) for (size_t i=0;i<n;++i) if (x[i]!=y[i]) { fprintf(stderr,"Exact mismatch: %s, byte %zu (%02x vs %02x)\n",phase,i,x[i],y[i]);break; }
    CHECK(!memcmp(x,y,n));free(x);free(y);
}
static void preserved(lie_cuda_span a,const void *original,size_t n) { void *p=readback(a,n);CHECK(!memcmp(p,original,n));free(p); }
static void sentinel(lie_cuda_span a) { unsigned char *p=readback(a,a.bytes);for (size_t i=0;i<a.bytes;++i) CHECK(p[i]==0xa5);free(p); }
static unsigned status(const lie_cuda_attn_layer_args *a) { unsigned *p=readback(a->status,4),v=*p;free(p);return v; }
static void submit(const lie_cuda_attn_layer_args *a) { ok(lie_cuda_attn_layer_enqueue(a,&error)); }
static void row_count(lie_cuda_attn_layer_args *a,unsigned rows) {
    a->attention_hc.rows=a->mlp_hc.rows=a->moe.plan.rows=rows;
    a->attention.prep.rows=a->attention.index.rows=a->attention.selection.rows=a->attention.attention.rows=a->attention.gate.rows=a->attention.input.m=a->attention.output.m=rows;
}
static void runtime(lie_cuda_attn_layer_args *a,unsigned rows) {
    row_count(a,rows);lie_cuda_hc_args *hc[]={&a->attention_hc,&a->mlp_hc};lie_cuda_hc_sizes hs;
    for(unsigned j=0;j<2;++j) { ok(lie_cuda_hc_layout(hc[j],&hs,&error));for(unsigned i=0;i<LIE_HC_DOWN_WORDS;++i) if(i!=LIE_HC_SCALE)hc[j]->buffers[i]=device(hs.bytes[i]); }
    lie_cuda_attn_block_args old=a->attention;
    a->attention=lie_test_attn_block_make(rows,capacity,a->attention_hc.prefill,8,0,stream,device);
    lie_cuda_span *p[45],*q[45];lie_test_attn_block_spans(&old,p);lie_test_attn_block_spans(&a->attention,q);
    for(unsigned i=0;i<45;++i)if(q[i]->bytes)CUDA(cudaMemsetAsync(q[i]->data,0xa5,q[i]->bytes,stream));
    unsigned immutable[]={2,3,4,5,17,36,37,38,40,41,42};for(unsigned j=0;j<sizeof(immutable)/sizeof(*immutable);++j) { unsigned i=immutable[j];if(p[i]->data)*q[i]=*p[i]; }
    a->attention.index.inv_freq=a->attention.prep.inv_freq;
    a->attention.prep.epsilon=a->attention.index.epsilon=a->attention_hc.epsilon;
    a->attention.input.input_stride=a->attention_hc.dims;a->attention.input.x=a->attention_hc.buffers[LIE_HC_MIXED];a->attention.input.sums=a->attention_hc.buffers[LIE_HC_MIX_SUMS];
    a->moe.x=a->mlp_hc.buffers[LIE_HC_MIXED];a->moe.output=(lie_cuda_span){0};lie_cuda_moe_sizes ms;ok(lie_cuda_moe_pairs_layout(&a->moe,&ms,&error));
    a->moe.logits=device(ms.logits);a->moe.weights=device(ms.weights);a->moe.act=device(ms.act);a->moe.pair_output=device(ms.pair_output);
    a->moe.plan.picks=device(ms.plan.picks_bytes);a->moe.plan.members=device(ms.plan.members_bytes);a->moe.plan.items=device(ms.plan.items_bytes);
    a->moe.plan.counts=device(ms.plan.counts_bytes);a->moe.plan.rank=device(ms.plan.rank_bytes);a->moe.plan.hist=device(ms.plan.hist_bytes);
    a->input=device(hs.bytes[LIE_HC_H]);a->output=device(hs.bytes[LIE_HC_H]);a->output_pss=device(hs.bytes[LIE_HC_PSS]);a->status=device(4);
}
static void fill(lie_cuda_span a,int byte) { if(a.bytes)CUDA(cudaMemsetAsync(a.data,byte,a.bytes,stream)); }
static void cache_spans(lie_cuda_attn_layer_args *a,lie_cuda_span out[6]) {
    lie_cuda_span x[]={a->attention.prep.k,a->attention.prep.v,a->attention.prep.k_scales,a->attention.prep.v_scales,a->attention.prep.index_keys,a->attention.index.pooled};
    for(unsigned i=0;i<6;++i)out[i]=x[i];
}
static void initial_history(lie_cuda_attn_layer_args *a) {
    lie_cuda_span c[6];cache_spans(a,c);for(unsigned i=0;i<6;++i)copy(c[i],original_cache[i],c[i].bytes);upload(a->attention.prep.position,&position,4);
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
static uint64_t attention_weights(lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_qwen_norm_mode mode,lie_cuda_attn_block_args *a) {
    lie_qwen_attn_weights *w=NULL;ok(lie_qwen_attn_weights_open(idx,c,3,&w,&error));lie_qwen_attn_weight_layout l;ok(lie_qwen_attn_weights_layout(w,&l,&error));
    for(unsigned i=0;i<2;++i) {
        lie_affine4_layout raw=i?l.output_raw:l.input_raw,frag=i?l.output_frag:l.input_frag;lie_cuda_qmm_args *q=i?&a->output:&a->input;
        unsigned char *p=malloc(raw.bytes),*packed=malloc(frag.bytes);CHECK(p&&packed);ok(lie_qwen_attn_weights_matrix(w,i,p,raw.bytes,&error));
        ok(lie_affine4_pack(raw.rows,raw.columns,p,raw.bytes,packed,frag.bytes,&error));upload(q->words,packed,q->words.bytes);upload(q->scales,packed+frag.scales_offset,q->scales.bytes);upload(q->biases,packed+frag.biases_offset,q->biases.bytes);free(packed);free(p);
    }
    unsigned char *p=malloc(l.parameter_bytes);CHECK(p);ok(lie_qwen_attn_weights_parameters(w,mode,p,l.parameter_bytes,&error));
    upload(a->prep.q_scale,p+l.q_offset,a->prep.q_scale.bytes);upload(a->prep.k_scale,p+l.k_offset,a->prep.k_scale.bytes);upload(a->prep.i_scale,p+l.iq_offset,a->prep.i_scale.bytes);
    upload(a->index.scale,p+l.ik_offset,a->index.scale.bytes);upload(a->prep.inv_freq,p+l.inv_offset,a->prep.inv_freq.bytes);free(p);lie_qwen_attn_weights_close(&w);return l.payload_bytes;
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
    lie_qwen_moe_weights *w=NULL;ok(lie_qwen_moe_weights_open(idx,c,"language_model.model.layers.3.mlp",&w,&error));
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
static void compiled(lie_cuda_attn_block_args b) {
    ok(lie_cuda_qmm_enqueue(&b.input,&error));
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
    ok(lie_cuda_qmm_enqueue_summed(&b.output,&error));CUDA(cudaStreamSynchronize(stream));
}
static void initial_copy(lie_cuda_attn_layer_args *b,const lie_cuda_attn_layer_args *a) { copy(b->input,a->input,a->input.bytes);initial_history(b); }
static void candidates(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_layer_args *b) {
    CHECK(!status(a)&&!status(b));exact(a->output,b->output,a->output.bytes);exact(a->output_pss,b->output_pss,a->output_pss.bytes);
    lie_cuda_span ca[6],cb[6];cache_spans((lie_cuda_attn_layer_args*)a,ca);cache_spans((lie_cuda_attn_layer_args*)b,cb);
    for(unsigned i=0;i<6;++i)exact(ca[i],cb[i],ca[i].bytes);
    lie_cuda_span *p[45],*q[45];lie_test_attn_block_spans((lie_cuda_attn_block_args*)&a->attention,p);lie_test_attn_block_spans((lie_cuda_attn_block_args*)&b->attention,q);
    unsigned ids[]={1,8,9,10,11,12,13,14,16,18,21,22,23,25,26,27,28,32,33,43};
    for(unsigned j=0;j<sizeof(ids)/sizeof(*ids);++j) { unsigned i=ids[j];exact(*p[i],*q[i],p[i]->bytes); }
}
static void decomposed(lie_cuda_attn_layer_args *a) {
    lie_cuda_hc_writeback_args w={.abi_version=1,.struct_bytes=sizeof(w),.rows=a->attention_hc.rows,.dims=a->attention_hc.dims,.streams=a->attention_hc.streams,.stream=stream,
        .h=a->input,.hout=a->attention_hc.buffers[LIE_HC_H],.pss=a->attention_hc.buffers[LIE_HC_PSS]};
    ok(lie_cuda_hc_writeback_enqueue(&w,&error));ok(lie_cuda_hc_enqueue(&a->attention_hc,&error));
    /* Reference cubins and independent GPU selector replace the attention path. */
    compiled(a->attention);fill(a->attention.status,0);
    w.mode=1;w.h=w.hout;w.hout=a->mlp_hc.buffers[LIE_HC_H];w.pss=a->mlp_hc.buffers[LIE_HC_PSS];w.branch=a->attention.output.output;
    w.inject=a->attention_hc.buffers[LIE_HC_INJECT];ok(lie_cuda_hc_writeback_enqueue(&w,&error));ok(lie_cuda_hc_enqueue(&a->mlp_hc,&error));
    lie_cuda_moe_args moe=a->moe;moe.output=device((size_t)w.rows*w.dims*2);ok(lie_cuda_moe_enqueue(&moe,&error));
    w.h=w.hout;w.hout=a->output;w.pss=a->output_pss;w.branch=moe.output;w.inject=a->mlp_hc.buffers[LIE_HC_INJECT];ok(lie_cuda_hc_writeback_enqueue(&w,&error));
    lie_cuda_span ref=device(a->output.bytes);CUDA(lie_test_hc_writeback(&w,ref.data));phase="independent residual writeback";exact(ref,a->output,a->output.bytes);
    ok(lie_cuda_attn_layer_check(a,&error));
}
static double router_check(const lie_cuda_attn_layer_args *a) {
    const lie_cuda_moe_args *m=&a->moe;size_t n=(size_t)m->plan.rows*m->plan.experts,pairs=(size_t)m->plan.rows*m->plan.slots;
    lie_cuda_span env=device(n*16),picks=device(pairs*4),weights=device(pairs*4);
    CUDA(lie_test_moe_router(m->x.data,m->router.data,m->plan.rows,m->plan.experts,m->dims,m->input_stride,env.data,stream));
    float *x=readback(m->logits,n*4);double *bound=readback(env,n*16),maximum=0;
    for (size_t i=0;i<n;++i) { double delta=fabs(x[i]-bound[i*2]),radius=bound[i*2+1];CHECK(isfinite(x[i]) && isfinite(radius) && delta<=radius);if (radius && delta/radius>maximum) maximum=delta/radius; }
    free(x);free(bound);CUDA(lie_test_moe_select(m->logits.data,m->plan.rows,m->plan.experts,m->plan.slots,picks.data,weights.data,stream));
    phase="independent router selection";exact(m->plan.picks,picks,pairs*4);x=readback(m->weights,pairs*4);float *y=readback(weights,pairs*4);
    for (size_t i=0;i<pairs;++i) { CHECK(isfinite(x[i]) && x[i]>=0 && x[i]<=1);CHECK(abs((int)bf16(x[i])-(int)bf16(y[i]))<=1); }free(x);free(y);return maximum;
}
static void chunks(const lie_cuda_attn_layer_args *a) {
    lie_cuda_attn_layer_args b=*a;runtime(&b,a->attention_hc.rows<7?a->attention_hc.rows:7);initial_history(&b);
    size_t hs=a->output.bytes/a->attention_hc.rows,ps=a->output_pss.bytes/a->attention_hc.rows;
    for(unsigned at=0;at<a->attention_hc.rows;) {
        unsigned n=at?7:1;if(n>a->attention_hc.rows-at)n=a->attention_hc.rows-at;row_count(&b,n);b.input=slice(a->input,at*hs,n*hs);
        unsigned pos=position+at;upload(b.attention.prep.position,&pos,4);submit(&b);CHECK(!status(&b));
        phase="uneven chunk residual";exact(b.output,slice(a->output,at*hs,n*hs),n*hs);phase="uneven chunk PSS";exact(b.output_pss,slice(a->output_pss,at*ps,n*ps),n*ps);at+=n;
    }
    lie_cuda_span ca[6],cb[6];cache_spans((lie_cuda_attn_layer_args*)a,ca);cache_spans(&b,cb);phase="uneven chunk cache";for(unsigned i=0;i<6;++i)exact(ca[i],cb[i],ca[i].bytes);
}
static void fault(cudaGraphExec_t exec,lie_cuda_attn_layer_args *a,lie_cuda_span point,unsigned value,unsigned expected) {
    void *saved=readback(point,point.bytes);upload(point,&value,point.bytes);fill(a->output,0xa5);fill(a->output_pss,0xa5);CUDA(cudaGraphLaunch(exec,stream));
    unsigned got=status(a);if(got!=expected)fprintf(stderr,"Layer status %u expected %u\n",got,expected);CHECK(got==expected);sentinel(a->output);sentinel(a->output_pss);upload(point,saved,point.bytes);free(saved);
}
static void faults(cudaGraphExec_t exec,lie_cuda_attn_layer_args *a) {
    fault(exec,a,a->attention.prep.position,0xffffffffu,3);
    fault(exec,a,slice(a->input,0,2),0x7fc0u,3);
    fault(exec,a,slice(a->attention.output.scales,0,2),0x7fc0u,3);
    fault(exec,a,slice(a->mlp_hc.buffers[LIE_HC_SCALE],0,4),0x7fc00000u,2);
    CUDA(cudaGraphLaunch(exec,stream));CHECK(!status(a));
    lie_cuda_span spans[]={a->output,a->output_pss};unsigned bytes[]={2,4},bits[]={LIE_ATTN_LAYER_OUTPUT,LIE_ATTN_LAYER_PSS};unsigned nan[]={0x7fc0,0x7fc00000};
    for(unsigned i=0;i<2;++i) { lie_cuda_span tail=slice(spans[i],spans[i].bytes-bytes[i],bytes[i]);void *saved=readback(tail,bytes[i]);upload(tail,nan+i,bytes[i]);ok(lie_cuda_attn_layer_check(a,&error));CHECK(status(a)==bits[i]);upload(tail,saved,bytes[i]);free(saved); }
    ok(lie_cuda_attn_layer_check(a,&error));CHECK(!status(a));
}
static void upstream_graph(lie_cuda_attn_layer_args *a,const lie_cuda_attn_layer_args *reference) {
    lie_cuda_span guard=device(4);unsigned zero=0,failed=1;upload(guard,&zero,4);initial_history(a);
    CUDA(cudaStreamSynchronize(stream));cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_attn_layer_guard_enqueue(a,guard,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    CUDA(cudaGraphLaunch(exec,stream));phase="zero upstream attention guard";candidates(a,reference);
    upload(guard,&failed,4);fill(a->output,0xa5);fill(a->output_pss,0xa5);initial_history(a);
    CUDA(cudaGraphLaunch(exec,stream));CHECK(status(a)==LIE_ATTN_LAYER_UPSTREAM);sentinel(a->output);sentinel(a->output_pss);preserved(guard,&failed,4);
    lie_cuda_span cache[6];cache_spans(a,cache);for(unsigned i=0;i<6;++i)exact(cache[i],original_cache[i],cache[i].bytes);
    upload(guard,&zero,4);CUDA(cudaGraphLaunch(exec,stream));phase="upstream attention graph recovery";candidates(a,reference);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));
}
int main(int argc,char **argv) {
    CHECK(argc==11&&(!strcmp(argv[2],"decode")||!strcmp(argv[2],"prefill")));unsigned mode=!strcmp(argv[2],"prefill"),rows=0;
    if(!strcmp(argv[3],"1"))rows=1;else if(!strcmp(argv[3],"7"))rows=7;else if(!strcmp(argv[3],"33"))rows=33;
    CHECK(rows&&(!strcmp(argv[4],"dense")||!strcmp(argv[4],"sparse")));position=!strcmp(argv[4],"dense")?0:2051;capacity=position?4096:64;
    lie_weight_index *idx=NULL;lie_qwen_mlx_config c;ok(lie_weight_index_open(argv[1],&idx,&error));ok(lie_qwen_mlx_config_load(idx,&c,&error));CHECK(c.hidden==2560&&c.experts==512&&c.top_k==10&&c.layer_types[3]==LIE_QWEN_ATTENTION);
    for(unsigned i=0;i<c.ple_count;++i)CHECK(c.ple_layers[i]!=3);
    lie_qwen_norm_convention norm;ok(lie_qwen_norm_detect(idx,&c,&norm,&error));CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));expansion_fixture();
    CUmodule modules[6];const char *names[]={"_attn_prep","_pool","_scores","_chunks","_merge","_attn_gate"};for(unsigned i=0;i<6;++i) { DRIVER(cuModuleLoad(modules+i,argv[5+i]));DRIVER(cuModuleGetFunction(refs+i,modules[i],names[i])); }
    lie_cuda_attn_layer_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.attention_hc=(lie_cuda_hc_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_hc_args),.rows=rows,.dims=c.hidden,.streams=c.hc_streams,.low=c.hc_lowrank,.has_inject=1,.prefill=mode,.epsilon=(float)c.rms_epsilon,.stream=stream};a.mlp_hc=a.attention_hc;
    a.moe=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_moe_args),.dims=c.hidden,.width=c.moe_width,.input_stride=c.hidden,.plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=c.top_k+1,.experts=c.experts+1,.prefill=mode,.stream=stream}};ok(lie_cuda_experts_prepare(&a.moe.launch,&error));runtime(&a,rows);
    uint64_t payload=hc_weights(idx,&c,norm.mode,"language_model.model.layers.3.attn_hyper_connection",&a.attention_hc);
    payload+=hc_weights(idx,&c,norm.mode,"language_model.model.layers.3.mlp_hyper_connection",&a.mlp_hc);payload+=attention_weights(idx,&c,norm.mode,&a.attention);payload+=moe_weights(idx,&c,&a.moe);
    uint16_t *input=malloc(a.input.bytes);CHECK(input);for(size_t i=0;i<a.input.bytes/2;++i)input[i]=bf16(((int)((i*73+i/2560*31)%251)-125)/64.0f);upload(a.input,input,a.input.bytes);
    lie_cuda_span cache[6];cache_spans(&a,cache);for(unsigned i=0;i<6;++i)fill(cache[i],i<2?(i?0xe7:0x19):0);
    uint16_t *sc=malloc(cache[2].bytes);CHECK(sc);for(size_t i=0;i<cache[2].bytes/2;++i)sc[i]=0x3800;
    upload(cache[2],sc,cache[2].bytes);upload(cache[3],sc,cache[3].bytes);free(sc);upload(a.attention.prep.position,&position,4);
    for(unsigned i=0;i<6;++i) { original_cache[i]=device(cache[i].bytes);copy(original_cache[i],cache[i],cache[i].bytes); }
    /* Wrong device is rejected before the first submission or status reset. */
    lie_cuda_attn_layer_args wrong=a;wrong.moe.launch.device=127;fill(a.status,0xa5);CHECK(lie_cuda_attn_layer_enqueue(&wrong,&error)==LIE_WRONG_OWNER);sentinel(a.status);
    submit(&a);CHECK(!status(&a));uint16_t *out=readback(a.output,a.output.bytes);double amplitude=0;unsigned changed=0;
    for(size_t i=0;i<a.output.bytes/2;++i) { CHECK(isfinite(f32(out[i])));if(fabs(f32(out[i]))>amplitude)amplitude=fabs(f32(out[i]));changed|=out[i]!=input[i]; }CHECK(amplitude>0&&changed);free(out);
    double ratio=router_check(&a);lie_cuda_attn_layer_args b=a;runtime(&b,rows);initial_copy(&b,&a);decomposed(&b);phase="decomposed reference layer";candidates(&a,&b);chunks(&a);upstream_graph(&a,&b);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamSynchronize(stream));CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));submit(&a);CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    initial_history(&a);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));phase="graph replay";candidates(&a,&b);preserved(a.input,input,a.input.bytes);
    faults(exec,&a);phase="fault recovery";candidates(&a,&b);preserved(a.input,input,a.input.bytes);
    for(unsigned i=0;i<6;++i) {
        size_t lo=i==5?(size_t)(position/4)*256:(size_t)position*cache[i].bytes/capacity;
        size_t hi=i==5?(size_t)((position+rows)/4)*256:(size_t)(position+rows)*cache[i].bytes/capacity;
        exact(cache[i],original_cache[i],lo);exact(slice(cache[i],hi,cache[i].bytes-hi),slice(original_cache[i],hi,original_cache[i].bytes-hi),cache[i].bytes-hi);
    }
    printf("{\"scope\":\"original-layer3-attention-synthetic-activations-history\",\"rows\":%u,\"prefill\":%u,\"capacity\":%u,\"position\":%u,\"payload_bytes\":%llu,\"norm_payload_bytes\":%llu,\"device_allocation_bytes\":%llu,\"output_max_abs\":%.9g,\"router_bound_ratio\":%.9g,\"compiled_attention_reference_exact\":true,\"decomposed_exact\":true,\"chunk_exact\":true,\"graph_replays\":2,\"inputs_prefix_immutable\":true,\"fault_bits_checked\":31,\"fault_output_preserved\":true,\"upstream_guard_graph_exact\":true}\n",rows,mode,capacity,position,(unsigned long long)payload,(unsigned long long)norm.payload_bytes,(unsigned long long)allocated_bytes,amplitude,ratio);
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));CUDA(cudaStreamSynchronize(stream));while(allocated)CUDA(cudaFree(allocations[--allocated]));for(unsigned i=0;i<6;++i)DRIVER(cuModuleUnload(modules[i]));CUDA(cudaStreamDestroy(stream));free(input);lie_weight_index_close(&idx);return 0;
}
