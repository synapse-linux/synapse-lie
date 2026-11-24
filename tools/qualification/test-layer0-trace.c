/* SPDX-License-Identifier: MIT */
/* Synthetic metadata,transfer and lifetime fixture; NOT model inference. */
#include "layer0_wrap.c"
#include "layer0_reference.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned calls,copies,drains,fail_copy,fail_drain,fail_real;
static void fill(float *out,size_t stride,float value) {
    for(size_t i=0;i<stride;++i)out[2047*stride+i]=value;
}
uint32_t hipMemcpyDtoHAsync(void *dst,void *src,size_t bytes,void *stream) {
    (void)stream;++copies;
    if(fail_copy)return 1;
    memcpy(dst,src,bytes);return 0;
}
uint32_t hipStreamSynchronize(void *stream){(void)stream;++drains;return fail_drain?1:0;}
bool __real_lie_hip_qwen_embed(const void *w,uint32_t t,const int32_t *ids,float *out,
    uint32_t rows,uint32_t hidden,uint32_t streams,void *q) {
    (void)w;(void)t;(void)ids;(void)rows;(void)hidden;(void)streams;(void)q;
    ++calls;if(fail_real)return false;fill(out,10240,1);return true;
}
bool __real_lie_hip_qwen_rms(const float *x,const float *w,float *out,uint32_t rows,
    uint32_t dim,uint32_t groups,float eps,void *q) {
    (void)x;(void)w;(void)rows;(void)dim;(void)groups;(void)eps;(void)q;
    ++calls;if(fail_real)return false;fill(out,10240,2);return true;
}
bool __real_lie_hip_qwen_silu_scale(float *x,float scale,size_t n,void *q) {
    (void)scale;(void)n;(void)q;++calls;if(fail_real)return false;fill(x,320,3);return true;
}
bool __real_lie_hip_qwen_hc_down_fixed_surface(const lie_qwen_hc_down_chain_bindings *b,void *q) {
    (void)q;++calls;if(fail_real)return false;fill(b->activated,320,3);return true;
}
bool __real_lie_hip_qwen_hc_down_silu_half(const lie_qwen_hc_down_chain_bindings *b,void *q) {
    return __real_lie_hip_qwen_hc_down_fixed_surface(b,q);
}
bool __real_lie_hip_qwen_hc_mix(const float *x,const float *g,const float *w,float *out,float *inj,
    uint32_t r,uint32_t h,uint32_t s,void *q) {
    (void)x;(void)g;(void)w;(void)inj;(void)r;(void)h;(void)s;(void)q;
    ++calls;if(fail_real)return false;fill(out,2560,4);return true;
}
bool __real_lie_hip_qwen_hc_mix_vec4(const float *x,const float *g,const float *w,float *o,float *i,
    uint32_t r,uint32_t h,uint32_t s,void *q){return __real_lie_hip_qwen_hc_mix(x,g,w,o,i,r,h,s,q);}
bool __real_lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,const void *u,const void *l,
    const void *x,const float *w,float *o,void *half,void *q8,float *i,uint32_t r,uint32_t h,uint32_t rank,void *q) {
    (void)kind;(void)u;(void)l;(void)half;(void)q8;(void)rank;
    return __real_lie_hip_qwen_hc_mix(x,NULL,w,o,i,r,h,4,q);
}
bool __real_lie_hip_qwen_hc_mix_parallel(const lie_qwen_hmp_binding *b,void *q) {
    return __real_lie_hip_qwen_hc_mix(NULL,NULL,NULL,b->span[LIE_QWEN_HMP_MIX].data,NULL,b->rows,2560,4,q);
}
typedef struct {unsigned rows;bool reject,reenter,destroy;lie_qual_layer0_trace *sink;} output;
static bool write_row(void *data,enum lie_qual_layer0_role role,const float *row,size_t count) {
    output *o=data;assert(count==lie_qual_layer0_width(role));
    for(size_t i=0;i<count;++i)assert(row[i]==(float)role+1);
    if(o->reenter)assert(!lie_qual_layer0_add(o->sink,role,row,count,0));
    if(o->destroy)assert(!lie_qual_layer0_destroy(o->sink));
    ++o->rows;return !o->reject;
}
static void wrapper_paths(float *memory) {
    for(unsigned mode=0;mode<4;++mode) {
        lie_qual_layer0_trace s={0};output out={.sink=&s};calls=copies=drains=0;
        assert(lie_qual_layer0_init(&s,write_row,&out));assert(lie_qual_layer0_begin(&s));lie_qual_layer0_wrap_bind(&s);
        assert(__wrap_lie_hip_qwen_embed(NULL,30,NULL,memory,2048,2560,4,NULL));
        assert(__wrap_lie_hip_qwen_rms(memory,NULL,memory,2048,10240,4,1e-6f,NULL));
        lie_qwen_hc_down_chain_bindings b={.activated=memory,.rows=2048,.m=320,.k=10240,.streams=4};
        if(mode==0)assert(__wrap_lie_hip_qwen_hc_down_fixed_surface(&b,NULL));
        else if(mode==1)assert(__wrap_lie_hip_qwen_hc_down_silu_half(&b,NULL));
        else assert(__wrap_lie_hip_qwen_silu_scale(memory,.25f,2048u*320,NULL));
        if(mode==0)assert(__wrap_lie_hip_qwen_f16_hc_mix(LIE_QWEN_F16_HC_MIX_RAW,NULL,NULL,NULL,NULL,memory,NULL,NULL,NULL,2048,2560,320,NULL));
        if(mode==1)assert(__wrap_lie_hip_qwen_hc_mix_vec4(NULL,NULL,NULL,memory,NULL,2048,2560,4,NULL));
        if(mode==2)assert(__wrap_lie_hip_qwen_hc_mix(NULL,NULL,NULL,memory,NULL,2048,2560,4,NULL));
        if(mode==3){lie_qwen_hmp_binding m={.rows=2048};m.span[LIE_QWEN_HMP_MIX].data=memory;assert(__wrap_lie_hip_qwen_hc_mix_parallel(&m,NULL));}
        /* Subsequent layers still execute exactly once without more capture. */
        assert(__wrap_lie_hip_qwen_rms(memory,NULL,memory,2048,10240,4,1e-6f,NULL));
        assert(calls==5&&copies==4&&drains==4&&out.rows==4);
        lie_qual_layer0_wrap_bind(NULL);assert(lie_qual_layer0_finish(&s));assert(lie_qual_layer0_wrap_retire(&s));assert(lie_qual_layer0_destroy(&s));
    }
    calls=copies=0;assert(__wrap_lie_hip_qwen_embed(NULL,30,NULL,memory,2048,2560,4,NULL));assert(calls==1&&!copies);
}
static void failures(float *memory) {
    for(unsigned mode=0;mode<6;++mode) {
        lie_qual_layer0_trace s={0};output out={.sink=&s,.reject=mode==0,.reenter=mode==1,.destroy=mode==2};
        assert(lie_qual_layer0_init(&s,write_row,&out)&&lie_qual_layer0_begin(&s));lie_qual_layer0_wrap_bind(&s);
        fail_copy=mode==3;fail_drain=mode==4;fail_real=mode==5;
        assert(!__wrap_lie_hip_qwen_embed(NULL,30,NULL,memory,2048,2560,4,NULL));
        if(fail_drain){assert(s.pending);float *old=s.scratch;assert(!lie_qual_layer0_destroy(&s)&&s.scratch==old);}
        fail_copy=fail_drain=fail_real=0;lie_qual_layer0_wrap_bind(NULL);
        assert(lie_qual_layer0_wrap_retire(&s));assert(!lie_qual_layer0_finish(&s));assert(lie_qual_layer0_destroy(&s));
    }
    lie_qual_layer0_trace s={0};output out={.sink=&s};float invalid[10240]={NAN};
    assert(lie_qual_layer0_init(&s,write_row,&out)&&lie_qual_layer0_begin(&s));
    assert(!lie_qual_layer0_add(&s,LIE_QUAL_L0_EMBED,invalid,10240,0)&&!out.rows);assert(lie_qual_layer0_destroy(&s));
}
static struct ggml_tensor tensor(const char *name,size_t first,size_t second,size_t third) {
    struct ggml_tensor t={0};t.type=GGML_TYPE_F32;snprintf(t.name,sizeof(t.name),"%s",name);
    t.ne[0]=(int64_t)first;t.ne[1]=(int64_t)second;t.ne[2]=(int64_t)third;t.ne[3]=1;
    t.nb[0]=4;t.nb[1]=4*first;t.nb[2]=t.nb[1]*second;t.nb[3]=t.nb[2]*third;return t;
}
static void reference_slices(void) {
    lie_qual_layer0_trace s={0};lie_qual_layer0_reference_slice row;
    struct ggml_tensor t=tensor("hc_init",2560,4,2048);
    assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_SELECT&&row.count==10240&&row.offset==2047*10240u*4);
    t.nb[1]=8;assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_INVALID);
    s.seen[0]=true;s.rows=1;t=tensor("hc_norm-0",10240,2048,1);
    assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_SELECT&&row.count==10240);
    t.type=GGML_TYPE_F16;assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_INVALID);
    s.seen[1]=true;s.rows=2;t=tensor("node",320,2048,1);t.op=GGML_OP_UNARY;
    enum ggml_unary_op op=GGML_UNARY_OP_SILU;memcpy(t.op_params,&op,sizeof(op));
    struct ggml_tensor scale={0},matmul={0};scale.op=GGML_OP_SCALE;matmul.op=GGML_OP_MUL_MAT;
    float factor=.25f;memcpy(scale.op_params,&factor,sizeof(factor));scale.src[0]=&matmul;t.src[0]=&scale;
    assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_SELECT&&row.count==320);
    factor=.5f;memcpy(scale.op_params,&factor,sizeof(factor));assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_INVALID);
    s.seen[2]=true;s.rows=3;t=tensor("hc_mixed-0",2560,2048,1);
    assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_SELECT&&row.count==2560);
    s.seen[3]=true;s.rows=4;assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_IGNORE);
    t=tensor("hc_norm-0 (reshaped)",10240,2048,1);assert(lie_qual_layer0_reference_select(&t,&s,&row)==LIE_QUAL_L0_IGNORE);
}
int main(void) {
    float *memory=calloc(2048u*10240,sizeof(float));assert(memory);
    wrapper_paths(memory);failures(memory);reference_slices();free(memory);
    puts("Synthetic layer0 trace checks passed; NOT-INFERENCE.");return 0;
}
