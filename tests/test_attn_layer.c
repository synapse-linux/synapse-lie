/* SPDX-License-Identifier: MIT */
/* Whole-layer wiring and ordering only; no model arithmetic/device access. */
#include "attn_layer_fixture.h"
#include "../src/cuda_attn_layer_internal.h"
#include <stdio.h>
#include <string.h>
#include "../src/cuda_deferred_internal.h"
#include "../src/cuda_output_projection.h"
static unsigned calls,fail_at,expert_prefill;static int deferred;
static lie_status step(unsigned n) { assert(++calls==n);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_attn_layer_device(const lie_cuda_attn_layer_args *a,lie_error *e) { (void)a;(void)e;return step(1); }
lie_status lie_cuda_hc_writeback_enqueue(const lie_cuda_hc_writeback_args *a,lie_error *e) { (void)e;assert(!a->mode);return step(2); }
lie_status lie_cuda_hc_enqueue(const lie_cuda_hc_args *a,lie_error *e) { (void)a;(void)e;return step(3); }
lie_status lie_cuda_attn_block_enqueue_summed(const lie_cuda_attn_block_args *a,lie_error *e) { (void)a;(void)e;return step(4); }
lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span g,lie_error *e) { (void)e;assert(g.bytes>=4);if(a->mode==2)assert(a->y_f32==!expert_prefill);if(a->mode==3)assert(a->parts==8);return step(deferred && calls==1?2:a->mode==0?2:(a->mode==1 || a->mode==3)?5:8); }
lie_status lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) { (void)a;(void)e;assert(g.bytes>=4);return step(calls==2?3:6); }
lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) { (void)e;assert(g.bytes>=4);expert_prefill=a->plan.prefill;return step(7); }
lie_status lie_cuda_attn_layer_check(const lie_cuda_attn_layer_args *a,lie_error *e) { (void)a;(void)e;return step(deferred?8:9); }
lie_status lie_cuda_attn_block_guard_enqueue_summed(const lie_cuda_attn_block_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_attn_block_enqueue_summed(a,e); }
lie_status lie_cuda_attn_layer_guard_check(const lie_cuda_attn_layer_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_attn_layer_check(a,e); }
lie_status lie_cuda_hc_prompt_guard_enqueue(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_hc_prompt_validate(a,p,g,e)==LIE_OK);
    return lie_cuda_hc_guard_enqueue(a,g,e);
}
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *a,
    const lie_cuda_hc_prompt_profile *p,uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    assert(qualified<=1 && lie_cuda_hc_prompt_block_validate(w,a,p,qualified,guard,e)==LIE_OK);
    lie_status r=lie_cuda_hc_writeback_guard_enqueue(w,guard,e);
    return r==LIE_OK?lie_cuda_hc_prompt_guard_enqueue(a,p,guard,e):r;
}
static uintptr_t address=0x10000;
static lie_cuda_span fake(size_t bytes) { if(!bytes)return (lie_cuda_span){0};uintptr_t at=address;address+=(bytes+255)/256*256+256;return (lie_cuda_span){(void*)at,bytes}; }
int main(void) {
    lie_error e={0};
    for(unsigned mode=0;mode<2;++mode) for(unsigned moe_mode=0;moe_mode<2;++moe_mode) for(unsigned bits=0;bits<=8;bits+=8) for(unsigned rope=0;rope<3;++rope) {
        lie_cuda_attn_layer_args a=lie_test_attn_layer_make_modes(33,1048576,mode,moe_mode,bits,rope,(void*)1,fake);
        calls=fail_at=0;assert(lie_cuda_attn_layer_enqueue(&a,&e)==LIE_OK&&calls==9);
        for(unsigned stop=1;stop<=9;++stop) { calls=0;fail_at=stop;assert(lie_cuda_attn_layer_enqueue(&a,&e)==LIE_BACKEND_FAILED&&calls==stop); }
        lie_cuda_span guard=fake(4);calls=fail_at=0;assert(lie_cuda_attn_layer_guard_enqueue(&a,guard,&e)==LIE_OK && calls==9);
        for(unsigned stop=1;stop<=9;++stop) { calls=0;fail_at=stop;assert(lie_cuda_attn_layer_guard_enqueue(&a,guard,&e)==LIE_BACKEND_FAILED && calls==stop); }
        calls=0;assert(lie_cuda_attn_layer_guard_enqueue(&a,(lie_cuda_span){0},&e)==LIE_INVALID && !calls);
        lie_cuda_span *spans[96];lie_test_attn_layer_spans(&a,spans);
        for(unsigned i=0;i<96;++i) if(spans[i]->bytes) {
            assert(lie_cuda_attn_layer_guard_validate(&a,*spans[i],&e)==LIE_INVALID);
            lie_cuda_span old=*spans[i];--spans[i]->bytes;calls=0;assert(lie_cuda_attn_layer_enqueue(&a,&e)==LIE_INVALID&&!calls);*spans[i]=old;
            for(unsigned j=0;j<i;++j) if(spans[j]->bytes) { spans[i]->data=spans[j]->data;calls=0;assert(lie_cuda_attn_layer_enqueue(&a,&e)==LIE_INVALID&&!calls);*spans[i]=old; }
        }
        lie_cuda_attn_layer_args d=a;d.input=d.output=d.attention_hc.buffers[LIE_HC_H];d.output_pss=d.attention_hc.buffers[LIE_HC_PSS];
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i))d.mlp_hc.buffers[i]=d.attention_hc.buffers[i];
        d.moe.x=d.mlp_hc.buffers[LIE_HC_MIXED];assert(lie_cuda_attn_layer_validate(&d,&e)==LIE_INVALID);
        lie_cuda_hc_prompt_profile inactive[2]={{1,sizeof(inactive[0]),0,{0},{0},{0}},{1,sizeof(inactive[0]),0,{0},{0},{0}}};
        lie_cuda_hc_writeback_args wb[3];lie_cuda_attn_layer_writebacks(&d,wb);lie_cuda_hc_writeback_args saved=wb[2],out,sentinel;
        memset(&sentinel,0x5c,sizeof(sentinel));deferred=1;
        for(unsigned with_incoming=0;with_incoming<2;++with_incoming) {
            const lie_cuda_hc_writeback_args *prior=with_incoming?&wb[2]:NULL;calls=fail_at=0;out=sentinel;
            assert(lie_cuda_attn_layer_deferred_enqueue(&d,prior,inactive,mode,guard,&out,&e)==LIE_OK && calls==8);
            assert(out.mode==2 && out.y.data==d.moe.pair_output.data && out.inject.data==d.mlp_hc.buffers[LIE_HC_INJECT].data);
            assert(!memcmp(&saved,&wb[2],sizeof(saved)));
            for(unsigned stop=1;stop<=8;++stop) {
                calls=0;fail_at=stop;out=sentinel;
                assert(lie_cuda_attn_layer_deferred_enqueue(&d,prior,inactive,mode,guard,&out,&e)==LIE_BACKEND_FAILED && calls==stop);
                assert(!memcmp(&out,&sentinel,sizeof(out)) && !memcmp(&saved,&wb[2],sizeof(saved)));
            }
        }
        calls=fail_at=0;assert(lie_cuda_attn_layer_deferred_enqueue(&d,NULL,inactive,2,guard,&out,&e)==LIE_INVALID && !calls);
        lie_cuda_hc_writeback_args bad_prior=saved;bad_prior.inject=d.attention_hc.buffers[LIE_HC_INJECT];
        assert(lie_cuda_attn_layer_deferred_enqueue(&d,&bad_prior,inactive,mode,guard,&out,&e)==LIE_INVALID && !calls);
        bad_prior=saved;--bad_prior.weights.bytes;
        assert(lie_cuda_attn_layer_deferred_enqueue(&d,&bad_prior,inactive,mode,guard,&out,&e)==LIE_INVALID && !calls);
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i)) {
            lie_cuda_attn_layer_args bad=d;bad.mlp_hc.buffers[i]=fake(bad.mlp_hc.buffers[i].bytes);
            assert(lie_cuda_attn_layer_deferred_enqueue(&bad,NULL,inactive,mode,guard,&out,&e)==LIE_INVALID && !calls);
        }
        lie_cuda_attn_layer_args alias=d;alias.mlp_hc.buffers[LIE_HC_SCALE]=d.attention_hc.buffers[LIE_HC_SCALE];
        assert(lie_cuda_attn_layer_deferred_enqueue(&alias,NULL,inactive,mode,guard,&out,&e)==LIE_INVALID && !calls);
        alias=d;alias.mlp_hc.buffers[LIE_HC_INJECT]=d.attention_hc.buffers[LIE_HC_INJECT];
        assert(lie_cuda_attn_layer_deferred_enqueue(&alias,NULL,inactive,mode,guard,&out,&e)==LIE_INVALID && !calls);
        alias=d;alias.output.data=(char*)d.input.data+16;
        assert(lie_cuda_attn_layer_deferred_enqueue(&alias,NULL,inactive,mode,guard,&out,&e)==LIE_INVALID && !calls);
        assert(lie_cuda_attn_layer_deferred_enqueue(&d,NULL,inactive,mode,d.input,&out,&e)==LIE_INVALID && !calls);
        deferred=0;
        lie_cuda_attn_layer_args b=a;b.mlp_hc.epsilon*=2;assert(lie_cuda_attn_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.attention.input.input_stride+=8;assert(lie_cuda_attn_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.moe.x=fake(b.moe.x.bytes);assert(lie_cuda_attn_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.attention.input.sums=fake(b.attention.input.sums.bytes);assert(lie_cuda_attn_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.moe.plan.stream=(void*)2;assert(lie_cuda_attn_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.moe.plan.prefill=2;assert(lie_cuda_attn_layer_validate(&b,&e)==LIE_INVALID);
    }
    lie_cuda_attn_layer_args a=lie_test_attn_layer_make_modes(512,1048576,1,1,8,0,(void*)1,fake);
    {
        lie_cuda_attn_layer_args partial=lie_test_attn_layer_make_modes(33,262144,0,1,8,0,(void*)1,fake);
        partial.attention.output.output_f32=1;lie_cuda_qmm_sizes z;
        assert(lie_cuda_output_plan(&partial.attention.output,&z,&e)==LIE_OK && z.split_k==8);
        partial.attention.output.output=fake(z.output_bytes);
        lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(&partial,w);
        assert(w[1].mode==3 && w[1].parts==8 && w[1].branch.bytes==z.output_bytes);
        calls=fail_at=0;assert(lie_cuda_attn_layer_enqueue(&partial,&e)==LIE_OK && calls==9);
        for(unsigned stop=1;stop<=9;++stop) { calls=0;fail_at=stop;assert(lie_cuda_attn_layer_enqueue(&partial,&e)==LIE_BACKEND_FAILED && calls==stop); }
        lie_cuda_attn_layer_args bad=partial;bad.status=(lie_cuda_span){(char*)w[1].branch.data+z.output_bytes-4,4};
        calls=fail_at=0;assert(lie_cuda_attn_layer_enqueue(&bad,&e)==LIE_INVALID && !calls);
        --partial.attention.output.output.bytes;assert(lie_cuda_attn_layer_enqueue(&partial,&e)==LIE_INVALID && !calls);
    }
    lie_cuda_span guard=fake(4);lie_cuda_hc_prompt_profile profiles[2];
    for(unsigned i=0;i<2;++i)profiles[i]=(lie_cuda_hc_prompt_profile){1,sizeof(profiles[i]),1,fake(1638400),fake(204800),fake(204800)};
    calls=fail_at=0;assert(lie_cuda_attn_layer_prompt_guard_enqueue(&a,profiles,guard,&e)==LIE_OK && calls==9);
    for(unsigned stop=1;stop<=9;++stop) { calls=0;fail_at=stop;assert(lie_cuda_attn_layer_prompt_guard_enqueue(&a,profiles,guard,&e)==LIE_BACKEND_FAILED && calls==stop); }
    calls=fail_at=0;assert(lie_cuda_attn_layer_write_norm_prompt_guard_enqueue(&a,profiles,1,guard,&e)==LIE_OK && calls==9);
    for(unsigned stop=1;stop<=9;++stop) { calls=0;fail_at=stop;assert(lie_cuda_attn_layer_write_norm_prompt_guard_enqueue(&a,profiles,1,guard,&e)==LIE_BACKEND_FAILED && calls==stop); }
    calls=fail_at=0;assert(lie_cuda_attn_layer_write_norm_prompt_guard_enqueue(&a,profiles,2,guard,&e)==LIE_INVALID && !calls);
    fail_at=0;lie_cuda_span *spans[96];lie_test_attn_layer_spans(&a,spans);
    for(unsigned which=0;which<2;++which)for(unsigned i=0;i<96;++i)if(spans[i]->bytes) {
        lie_cuda_hc_prompt_profile bad[2]={profiles[0],profiles[1]};bad[which].words.data=spans[i]->data;calls=0;
        assert(lie_cuda_attn_layer_prompt_guard_enqueue(&a,bad,guard,&e)==LIE_INVALID && !calls);
    }
    lie_cuda_hc_prompt_profile bad[2]={profiles[0],profiles[0]};calls=0;
    assert(lie_cuda_attn_layer_prompt_guard_enqueue(&a,bad,guard,&e)==LIE_INVALID && !calls);
    bad[1]=profiles[1];bad[0].words.data=guard.data;
    assert(lie_cuda_attn_layer_prompt_guard_enqueue(&a,bad,guard,&e)==LIE_INVALID && !calls);
    puts("C17 attention layer connections, extents, aliases and stopping order: PASS (CPU ONLY)");return 0;
}
