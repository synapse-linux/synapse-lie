/* SPDX-License-Identifier: MIT */
#include "prefill_storage_fixture.h"
#include "attn_layer_fixture.h"
#include "../src/cuda_attn_layer_internal.h"
#include "../src/cuda_deferred_internal.h"
#include "lie/cuda_pre_moe.h"

enum { RESET=12,HC_FIRST,HC_SECOND,MOE,LAYER_CHECK };
static const lie_cuda_attn_layer_args *layer;
static uint32_t policy;
static void layer_init(fixture *f,lie_cuda_attn_layer_args *a,uint32_t bits,uint32_t fixed,uint32_t actual,uint32_t first,uint32_t r) {
    init(f,bits,fixed,actual,first,r);
    *a=lie_test_attn_layer_make(r,fixed,1,bits,0,(void*)1,alloc);
    a->input=a->output=a->attention_hc.buffers[LIE_HC_H];a->output_pss=a->attention_hc.buffers[LIE_HC_PSS];
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i))a->mlp_hc.buffers[i]=a->attention_hc.buffers[i];
    a->moe.x=a->mlp_hc.buffers[LIE_HC_MIXED];
    f->a.input.x=a->attention_hc.buffers[LIE_HC_MIXED];f->a.input.sums=a->attention_hc.buffers[LIE_HC_MIX_SUMS];f->a.input.input_stride=a->attention_hc.dims;
    a->attention=f->a;
    lie_error e={0};lie_status st=lie_cuda_attn_layer_deferred_prefill_storage_validate(a,actual,NULL,NULL,0,f->guard,&e);
    if(st!=LIE_OK)fprintf(stderr,"Prefill layer fixture: %s\n",e.message);
    assert(st==LIE_OK);
}
static void layer_prepare(fixture *f,const lie_cuda_attn_layer_args *a,uint32_t qualified) {
    prepare(f,f->guard);layer=a;policy=qualified;
    memmove(expected+2,expected,count*sizeof(*expected));count+=2;expected[0]=RESET;expected[1]=HC_FIRST;
    expected[count++]=HC_SECOND;expected[count++]=MOE;expected[count++]=LAYER_CHECK;assert(count<=80);
}
lie_status lie_cuda_attn_layer_device(const lie_cuda_attn_layer_args *a,lie_error *e) { (void)e;assert(a==layer);return step(RESET); }
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *h,
    const lie_cuda_hc_prompt_profile *profiles,uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    assert(qualified==policy && lie_cuda_hc_prompt_block_validate(w,h,profiles,qualified,guard,e)==LIE_OK);
    if(h==&layer->attention_hc) { assert(guard.data==active->guard.data);return step(HC_FIRST); }
    assert(h==&layer->mlp_hc && guard.data==active->a.status.data && w->mode==1);return step(HC_SECOND);
}
lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span guard,lie_error *e) {
    assert(a==&layer->moe && lie_cuda_moe_pairs_guard_validate(a,guard,e)==LIE_OK && guard.data==active->a.status.data);return step(MOE);
}
lie_status lie_cuda_attn_layer_guard_check(const lie_cuda_attn_layer_args *a,lie_cuda_span guard,lie_error *e) {
    (void)e;assert(a==layer && guard.data==active->guard.data);return step(LAYER_CHECK);
}
static unsigned scenarios;
static void layer_run(fixture *f,lie_cuda_attn_layer_args *a) {
    fixture before;memcpy(&before,f,sizeof(before));lie_cuda_attn_layer_args old=*a;
    lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);
    for(unsigned qualified=0;qualified<=1;++qualified)if(!qualified || a->attention_hc.rows>16)for(unsigned prior=0;prior<2;++prior) {
        const lie_cuda_hc_writeback_args *incoming=prior?&w[2]:NULL;
        lie_cuda_hc_writeback_args sentinel,out;memset(&sentinel,0x5c,sizeof(sentinel));out=sentinel;
        layer_prepare(f,a,qualified);
        assert(lie_cuda_attn_layer_deferred_prefill_storage_enqueue(a,f->capacity,incoming,NULL,qualified,f->guard,&out,NULL)==LIE_OK && calls==count);
        assert(out.mode==2 && out.y.data==a->moe.pair_output.data && !out.y_f32);
        ++scenarios;
        layer_prepare(f,a,qualified);count-=2;
        assert(lie_cuda_attn_layer_prefill_storage_pre_moe_enqueue(a,f->capacity,incoming,NULL,qualified,f->guard,NULL)==LIE_OK && calls==count);
        for(unsigned i=1;i<=count;++i) {
            layer_prepare(f,a,qualified);count-=2;fail_at=i;
            assert(lie_cuda_attn_layer_prefill_storage_pre_moe_enqueue(a,f->capacity,incoming,NULL,qualified,f->guard,NULL)==LIE_BACKEND_FAILED && calls==i);
            assert(!memcmp(f,&before,sizeof(before)) && !memcmp(a,&old,sizeof(old)));
        }
        layer_prepare(f,a,qualified);
        for(unsigned i=1;i<=count;++i) {
            layer_prepare(f,a,qualified);fail_at=i;out=sentinel;
            assert(lie_cuda_attn_layer_deferred_prefill_storage_enqueue(a,f->capacity,incoming,NULL,qualified,f->guard,&out,NULL)==LIE_BACKEND_FAILED && calls==i);
            assert(!memcmp(&out,&sentinel,sizeof(out)) && !memcmp(f,&before,sizeof(before)) && !memcmp(a,&old,sizeof(old)));
        }
    }
    active=NULL;layer=NULL;fail_at=0;
}
static void layer_refused(fixture *f,lie_cuda_attn_layer_args *a,const lie_cuda_hc_writeback_args *incoming,lie_cuda_hc_writeback_args *pending) {
    fixture before;memcpy(&before,f,sizeof(before));lie_cuda_attn_layer_args old=*a;calls=0;lie_error e={0};
    assert(lie_cuda_attn_layer_deferred_prefill_storage_enqueue(a,f->capacity,incoming,NULL,0,f->guard,pending,&e)==LIE_INVALID);
    assert(!calls && e.message[0] && !memcmp(f,&before,sizeof(before)) && !memcmp(a,&old,sizeof(old)));
}
int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && !strcmp(argv[1],"--oracle")));int oracle=argc==2;
    fixture f;lie_cuda_attn_layer_args a;unsigned geometries=0;
    const unsigned fixed[]={128,1024,8199,262151,1048583},actual[]={17,256,8192,139264,262151,1048583},rs[]={1,33,257,513,2048,2083};
    if(oracle)printf("[");
    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned x=0;x<5;++x)for(unsigned y=0;y<6;++y)if(actual[y]<=fixed[x])
        for(unsigned r=0;r<6;++r)if(rs[r]<=actual[y])for(unsigned end=0;end<2;++end) {
            layer_init(&f,&a,bits,fixed[x],actual[y],end?actual[y]-rs[r]:0,rs[r]);layer_run(&f,&a);if(oracle)emit(&f,geometries);++geometries;
        }
    if(oracle) { puts("]");return 0; }
    layer_init(&f,&a,8,262151,8192,1024,513);
    lie_cuda_hc_writeback_args sentinel,out,w[3];memset(&sentinel,0x5c,sizeof(sentinel));lie_cuda_attn_layer_writebacks(&a,w);
    lie_cuda_span *spans[96];lie_test_attn_layer_spans(&a,spans);
    for(unsigned i=0;i<96;++i)if(spans[i]->bytes) {
        layer_refused(&f,&a,NULL,(lie_cuda_hc_writeback_args*)spans[i]->data);
        lie_cuda_span original=a.attention.index.pooled;a.attention.index.pooled.data=spans[i]->data;out=sentinel;
        if(spans[i]!=&a.attention.index.pooled)layer_refused(&f,&a,NULL,&out);
        a.attention.index.pooled=original;
    }
    const lie_cuda_span retained[]={a.attention.prep.position,a.attention.prep.k,a.attention.prep.v,a.attention.prep.k_scales,
        a.attention.prep.v_scales,a.attention.prep.index_keys,a.attention.index.pooled};
    for(unsigned i=0;i<7;++i) {
        lie_cuda_hc_writeback_args incoming=w[2];incoming.y.data=retained[i].data;out=sentinel;layer_refused(&f,&a,&incoming,&out);
    }
    layer_refused(&f,&a,NULL,NULL);layer_refused(&f,&a,NULL,(lie_cuda_hc_writeback_args*)&a);
    layer_refused(&f,&a,NULL,(lie_cuda_hc_writeback_args*)f.guard.data);
    lie_cuda_hc_writeback_args incoming=w[2];layer_refused(&f,&a,&incoming,&incoming);
    assert(!memcmp(&out,&sentinel,sizeof(out)));
    puts("Original prefill deferred layer/cache/branch/output lifetime controls PASS (HOST ONLY)");
    printf("Prefill layer geometries: %u; scenarios: %u; injected failures: %u\n",geometries,scenarios,failures);return 0;
}
