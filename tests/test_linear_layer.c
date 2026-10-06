/* SPDX-License-Identifier: MIT */
/* Whole-layer contract/order fixtures only; no CPU model forward. */
#include "lie/cuda_linear_layer.h"
#include "../src/cuda_linear_internal.h"
#include "lie/cuda_affine4.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include "../src/cuda_deferred_internal.h"
#include "lie/cuda_pre_moe.h"
static unsigned calls,fail_at,expert_prefill;static int deferred;lie_status lie_cuda_hc_prompt_guard_enqueue(const lie_cuda_hc_args *a,const lie_cuda_hc_prompt_profile *p,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_hc_prompt_validate(a,p,g,e)==LIE_OK);
    return lie_cuda_hc_guard_enqueue(a,g,e);
}
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *a,
    const lie_cuda_hc_prompt_profile *p,uint32_t qualified,lie_cuda_span guard,lie_error *e) {
    assert(qualified<=1 && lie_cuda_hc_prompt_block_validate(w,a,p,qualified,guard,e)==LIE_OK);
    lie_status r=lie_cuda_hc_writeback_guard_enqueue(w,guard,e);
    return r==LIE_OK?lie_cuda_hc_prompt_guard_enqueue(a,p,guard,e):r;
}
static uintptr_t address;
static lie_status step(unsigned n) { assert(++calls==n);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_gdn_device(const lie_cuda_gdn_args *a,lie_error *e) { (void)a;(void)e;return step(1); }
lie_status lie_cuda_hc_writeback_enqueue(const lie_cuda_hc_writeback_args *a,lie_error *e) { (void)e;assert(a->mode==0 || a->mode==1);return step(a->mode?5:2); }
lie_status lie_cuda_hc_enqueue(const lie_cuda_hc_args *a,lie_error *e) { (void)a;(void)e;return step(calls==2?3:6); }
lie_status lie_cuda_gdn_block_enqueue_summed(const lie_cuda_gdn_block_args *a,lie_error *e) { (void)a;(void)e;return step(4); }
lie_status lie_cuda_moe_pairs_enqueue(const lie_cuda_moe_args *a,lie_error *e) { (void)e;assert(!a->output.data && !a->output.bytes);expert_prefill=a->plan.prefill;return step(7); }
lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span fault,lie_error *e) {
    assert(fault.bytes==4 && lie_cuda_hc_writeback_guard_validate(a,fault,e)==LIE_OK);
    if(a->mode==2)assert(a->y_f32==!expert_prefill);
    return step(deferred && calls==1?2:a->mode==2?8:a->mode==1?5:2);
}
lie_status lie_cuda_linear_check(const lie_cuda_linear_layer_args *a,lie_error *e) { (void)e;assert(a->status.bytes==4);return step(deferred?8:9); }
lie_status lie_cuda_hc_guard_enqueue(const lie_cuda_hc_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_hc_enqueue(a,e); }
lie_status lie_cuda_gdn_block_guard_enqueue_summed(const lie_cuda_gdn_block_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_gdn_block_enqueue_summed(a,e); }
lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_moe_pairs_enqueue(a,e); }
lie_status lie_cuda_linear_guard_check(const lie_cuda_linear_layer_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_linear_check(a,e); }
static lie_cuda_span span(uint64_t n) { address+=0x10000000000ull;return n?(lie_cuda_span){(void*)address,n}:(lie_cuda_span){0}; }
static void hc(lie_cuda_hc_args *a) {
    lie_error e;lie_cuda_hc_sizes s;assert(lie_cuda_hc_layout(a,&s,&e)==LIE_OK);
    for (unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) a->buffers[i]=span(s.bytes[i]);
}
static void projection(lie_cuda_qmm_args *a) {
    lie_error e;lie_cuda_qmm_sizes s;assert(lie_cuda_qmm_plan(a,&s,&e)==LIE_OK);
    a->x=span(s.input_bytes);a->words=span(s.words_bytes);a->scales=span(s.parameter_bytes);a->biases=span(s.parameter_bytes);a->output=span(s.output_bytes);a->sums=span(s.sums_bytes);
}
int main(void) {
    lie_error e={0};
    for(unsigned rows=33;rows<=512;rows+=479) for (unsigned mode=0;mode<2;++mode) for(unsigned moe_mode=0;moe_mode<2;++moe_mode) {
        lie_cuda_linear_layer_args a={.abi_version=1,.struct_bytes=sizeof(a)};
        a.attention_hc=(lie_cuda_hc_args){.abi_version=1,.struct_bytes=sizeof(a.attention_hc),.rows=rows,.dims=2560,.streams=4,.low=320,.has_inject=1,.prefill=mode,.epsilon=1e-6f,.stream=(void*)1};
        a.mlp_hc=a.attention_hc;hc(&a.attention_hc);hc(&a.mlp_hc);
        a.gdn=(lie_cuda_gdn_block_args){.abi_version=1,.struct_bytes=sizeof(a.gdn),.gdn={.abi_version=1,.struct_bytes=sizeof(lie_cuda_gdn_args),
            .mode=mode,.rows=rows,.nk=16,.nv=48,.epsilon=1e-6f,.launch={1,sizeof(lie_cuda_gdn_launch),48,0},.stream=(void*)1}};
        lie_cuda_gdn_sizes gs;assert(lie_cuda_gdn_layout(&a.gdn.gdn,&gs,&e)==LIE_OK);
        for (unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) a.gdn.gdn.buffers[i]=span(gs.bytes[i]);
        a.gdn.input=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_qmm_args),.m=rows,.n=gs.projection_width,.k=2560,.input_stride=2560,.mode=mode,.stream=(void*)1};
        a.gdn.output=a.gdn.input;a.gdn.output.n=2560;a.gdn.output.k=a.gdn.output.input_stride=6144;projection(&a.gdn.input);projection(&a.gdn.output);
        a.gdn.input.x=a.attention_hc.buffers[LIE_HC_MIXED];a.gdn.input.sums=a.attention_hc.buffers[LIE_HC_MIX_SUMS];a.gdn.input.output=a.gdn.gdn.buffers[LIE_GDN_PROJECTION];
        a.gdn.output.x=a.gdn.gdn.buffers[LIE_GDN_OUTPUT];a.gdn.output.sums=a.gdn.gdn.buffers[LIE_GDN_SUMS];
        a.moe=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(a.moe),.dims=2560,.width=640,.input_stride=2560,
            .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=11,.experts=513,.prefill=moe_mode,.stream=(void*)1},
            .launch={1,sizeof(lie_cuda_expert_launch),128,128,0},.x=a.mlp_hc.buffers[LIE_HC_MIXED]};
        lie_cuda_moe_sizes ms;assert(lie_cuda_moe_pairs_layout(&a.moe,&ms,&e)==LIE_OK);
        a.moe.router=span(ms.router);a.moe.gate_up=span(ms.gate_up);a.moe.down=span(ms.down);a.moe.logits=span(ms.logits);a.moe.weights=span(ms.weights);a.moe.act=span(ms.act);a.moe.pair_output=span(ms.pair_output);
        a.moe.plan.picks=span(ms.plan.picks_bytes);a.moe.plan.members=span(ms.plan.members_bytes);a.moe.plan.items=span(ms.plan.items_bytes);a.moe.plan.counts=span(ms.plan.counts_bytes);a.moe.plan.rank=span(ms.plan.rank_bytes);a.moe.plan.hist=span(ms.plan.hist_bytes);
        a.input=span((uint64_t)rows*2560*4*2);a.output=span(a.input.bytes);a.output_pss=span((uint64_t)rows*10*4*4);a.status=span(4);
        calls=fail_at=0;assert(lie_cuda_linear_layer_enqueue(&a,&e)==LIE_OK && calls==9);
        for (unsigned n=1;n<=9;++n) { calls=0;fail_at=n;assert(lie_cuda_linear_layer_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==n); }
        lie_cuda_span guard=span(4);calls=fail_at=0;assert(lie_cuda_linear_layer_guard_enqueue(&a,guard,&e)==LIE_OK && calls==9);
        for(unsigned n=1;n<=9;++n) { calls=0;fail_at=n;assert(lie_cuda_linear_layer_guard_enqueue(&a,guard,&e)==LIE_BACKEND_FAILED && calls==n); }
        lie_cuda_hc_prompt_profile profiles[2]={{.abi_version=1,.struct_bytes=sizeof(profiles[0])},{.abi_version=1,.struct_bytes=sizeof(profiles[0])}};
        if(mode && rows==512)for(unsigned i=0;i<2;++i) {
            profiles[i].upmix=1;profiles[i].words=span(1638400);profiles[i].scales=span(204800);profiles[i].biases=span(204800);
        }
        calls=fail_at=0;assert(lie_cuda_linear_layer_prompt_guard_enqueue(&a,profiles,guard,&e)==LIE_OK && calls==9);
        for(unsigned n=1;n<=9;++n) { calls=0;fail_at=n;assert(lie_cuda_linear_layer_prompt_guard_enqueue(&a,profiles,guard,&e)==LIE_BACKEND_FAILED && calls==n); }
        calls=fail_at=0;
        if(mode) {
            assert(lie_cuda_linear_layer_write_norm_prompt_guard_enqueue(&a,profiles,1,guard,&e)==LIE_OK && calls==9);
            for(unsigned stop=1;stop<=9;++stop) { calls=0;fail_at=stop;assert(lie_cuda_linear_layer_write_norm_prompt_guard_enqueue(&a,profiles,1,guard,&e)==LIE_BACKEND_FAILED && calls==stop); }
        } else assert(lie_cuda_linear_layer_write_norm_prompt_guard_enqueue(&a,profiles,1,guard,&e)==LIE_INVALID && calls==1);
        calls=fail_at=0;assert(lie_cuda_linear_layer_write_norm_prompt_guard_enqueue(&a,profiles,2,guard,&e)==LIE_INVALID && !calls);
        fail_at=0;
        if(profiles[0].upmix) {
            lie_cuda_hc_prompt_profile bad[2]={profiles[0],profiles[1]};
            const lie_cuda_span extra[]={a.input,a.output,a.output_pss,a.status,a.moe.router,a.moe.gate_up,a.moe.down,a.moe.logits,a.moe.weights,a.moe.act,a.moe.pair_output,a.moe.plan.picks,a.moe.plan.members,a.moe.plan.items,a.moe.plan.counts,a.moe.plan.rank,a.moe.plan.hist,a.gdn.input.words,a.gdn.output.output,guard};
            for(unsigned which=0;which<2;++which) {
                for(unsigned i=0;i<sizeof(extra)/sizeof(*extra);++i) {
                    bad[which].words.data=extra[i].data;calls=0;assert(lie_cuda_linear_layer_prompt_guard_enqueue(&a,bad,guard,&e)==LIE_INVALID && !calls);bad[which]=profiles[which];
                }
                for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) {
                    const lie_cuda_span canon[]={a.attention_hc.buffers[i],a.mlp_hc.buffers[i]};
                    for(unsigned j=0;j<2;++j)if(canon[j].bytes) {
                        bad[which].words.data=canon[j].data;calls=0;assert(lie_cuda_linear_layer_prompt_guard_enqueue(&a,bad,guard,&e)==LIE_INVALID && !calls);bad[which]=profiles[which];
                    }
                }
                for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i)if(a.gdn.gdn.buffers[i].bytes) {
                    bad[which].words.data=a.gdn.gdn.buffers[i].data;calls=0;assert(lie_cuda_linear_layer_prompt_guard_enqueue(&a,bad,guard,&e)==LIE_INVALID && !calls);bad[which]=profiles[which];
                }
            }
            bad[1]=bad[0];calls=0;assert(lie_cuda_linear_layer_prompt_guard_enqueue(&a,bad,guard,&e)==LIE_INVALID && !calls);
        }

        /* Mutable/deferred contract: prior MoE is folded at HC1; the new
         * branch is returned without a third writeback. All failures leave
         * the output descriptor and caller-owned incoming descriptor intact. */
        lie_cuda_linear_layer_args d=a;
        d.input=d.output=d.attention_hc.buffers[LIE_HC_H];d.output_pss=d.attention_hc.buffers[LIE_HC_PSS];
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i))d.mlp_hc.buffers[i]=d.attention_hc.buffers[i];
        d.moe.x=d.mlp_hc.buffers[LIE_HC_MIXED];
        assert(lie_cuda_linear_layer_validate(&d,&e)==LIE_INVALID);
        lie_cuda_hc_writeback_args incoming[3];lie_cuda_linear_writebacks(&d,incoming);
        lie_cuda_hc_writeback_args saved=incoming[2],out,sentinel;
        memset(&sentinel,0x5c,sizeof(sentinel));deferred=1;
        for(unsigned with_incoming=0;with_incoming<2;++with_incoming) {
            const lie_cuda_hc_writeback_args *prior=with_incoming?&incoming[2]:NULL;
            calls=fail_at=0;out=sentinel;
            assert(lie_cuda_linear_layer_deferred_enqueue(&d,prior,profiles,mode,guard,&out,&e)==LIE_OK && calls==8);
            assert(out.mode==2 && out.y.data==d.moe.pair_output.data && out.inject.data==d.mlp_hc.buffers[LIE_HC_INJECT].data);
            assert(!memcmp(&saved,&incoming[2],sizeof(saved)));
            calls=fail_at=0;
            assert(lie_cuda_linear_layer_pre_moe_enqueue(&d,prior,profiles,mode,guard,&e)==LIE_OK && calls==6);
            for(unsigned stop=1;stop<=6;++stop) {
                calls=0;fail_at=stop;
                assert(lie_cuda_linear_layer_pre_moe_enqueue(&d,prior,profiles,mode,guard,&e)==LIE_BACKEND_FAILED && calls==stop);
                assert(!memcmp(&saved,&incoming[2],sizeof(saved)));
            }
            for(unsigned stop=1;stop<=8;++stop) {
                calls=0;fail_at=stop;out=sentinel;
                assert(lie_cuda_linear_layer_deferred_enqueue(&d,prior,profiles,mode,guard,&out,&e)==LIE_BACKEND_FAILED && calls==stop);
                assert(!memcmp(&out,&sentinel,sizeof(out)) && !memcmp(&saved,&incoming[2],sizeof(saved)));
            }
        }
        calls=fail_at=0;
        assert(lie_cuda_linear_layer_deferred_enqueue(&d,NULL,profiles,2,guard,&out,&e)==LIE_INVALID && !calls);
        assert(lie_cuda_linear_layer_deferred_enqueue(&d,NULL,profiles,mode,guard,NULL,&e)==LIE_INVALID && !calls);
        lie_cuda_hc_writeback_args bad_prior=saved;bad_prior.inject=d.attention_hc.buffers[LIE_HC_INJECT];
        assert(lie_cuda_linear_layer_deferred_enqueue(&d,&bad_prior,profiles,mode,guard,&out,&e)==LIE_INVALID && !calls);
        bad_prior=saved;--bad_prior.y.bytes;
        assert(lie_cuda_linear_layer_deferred_enqueue(&d,&bad_prior,profiles,mode,guard,&out,&e)==LIE_INVALID && !calls);
        bad_prior=saved;++bad_prior.rows;
        assert(lie_cuda_linear_layer_deferred_enqueue(&d,&bad_prior,profiles,mode,guard,&out,&e)==LIE_INVALID && !calls);
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i)) {
            lie_cuda_linear_layer_args bad=d;bad.mlp_hc.buffers[i]=span(bad.mlp_hc.buffers[i].bytes);
            assert(lie_cuda_linear_layer_deferred_enqueue(&bad,NULL,profiles,mode,guard,&out,&e)==LIE_INVALID && !calls);
        }
        lie_cuda_linear_layer_args alias=d;alias.mlp_hc.buffers[LIE_HC_SCALE]=d.attention_hc.buffers[LIE_HC_SCALE];
        assert(lie_cuda_linear_layer_deferred_enqueue(&alias,NULL,profiles,mode,guard,&out,&e)==LIE_INVALID && !calls);
        alias=d;alias.mlp_hc.buffers[LIE_HC_INJECT]=d.attention_hc.buffers[LIE_HC_INJECT];
        assert(lie_cuda_linear_layer_deferred_enqueue(&alias,NULL,profiles,mode,guard,&out,&e)==LIE_INVALID && !calls);
        alias=d;alias.output.data=(char*)d.input.data+16;
        assert(lie_cuda_linear_layer_deferred_enqueue(&alias,NULL,profiles,mode,guard,&out,&e)==LIE_INVALID && !calls);
        assert(lie_cuda_linear_layer_deferred_enqueue(&d,NULL,profiles,mode,d.input,&out,&e)==LIE_INVALID && !calls);
        deferred=0;
        for(unsigned i=0;i<LIE_GDN_BUFFER_COUNT;++i) if(a.gdn.gdn.buffers[i].bytes)assert(lie_cuda_linear_layer_guard_validate(&a,a.gdn.gdn.buffers[i],&e)==LIE_INVALID);
        for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) { assert(lie_cuda_linear_layer_guard_validate(&a,a.attention_hc.buffers[i],&e)==LIE_INVALID);assert(lie_cuda_linear_layer_guard_validate(&a,a.mlp_hc.buffers[i],&e)==LIE_INVALID); }
        assert(lie_cuda_linear_layer_guard_validate(&a,a.status,&e)==LIE_INVALID);calls=0;assert(lie_cuda_linear_layer_guard_enqueue(&a,(lie_cuda_span){0},&e)==LIE_INVALID && !calls);
        lie_cuda_linear_layer_args b=a;b.output=a.input;calls=0;assert(lie_cuda_linear_layer_enqueue(&b,&e)==LIE_INVALID && !calls);
        b=a;b.input=a.attention_hc.buffers[LIE_HC_H];assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.gdn.input.sums=span(a.gdn.input.sums.bytes);assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.moe.x=a.attention_hc.buffers[LIE_HC_MIXED];assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.moe.router=a.gdn.gdn.buffers[LIE_GDN_STATE_OUT];assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.mlp_hc.buffers[LIE_HC_SCALE]=a.attention_hc.buffers[LIE_HC_SCALE];assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.status.data=a.moe.plan.counts.data;assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.status.bytes=3;assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.moe.launch.device=1;assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.moe.plan.prefill=2;assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;--b.moe.pair_output.bytes;assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.output_pss.bytes--;assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
        b=a;b.mlp_hc.stream=(void*)2;assert(lie_cuda_linear_layer_validate(&b,&e)==LIE_INVALID);
    }
    lie_cuda_affine4_expand_args x={.abi_version=1,.struct_bytes=sizeof(x),.rows=7,.columns=96,.stream=(void*)1};lie_cuda_affine4_expand_sizes s;
    assert(lie_cuda_affine4_expand_layout(&x,&s,&e)==LIE_OK && s.output==7*96*2);
    x.words=span(s.words);x.scales=span(s.parameters);x.biases=span(s.parameters);x.output=span(s.output);assert(lie_cuda_affine4_expand_validate(&x,&s,&e)==LIE_OK);
    x.output.bytes--;assert(lie_cuda_affine4_expand_validate(&x,&s,&e)==LIE_INVALID);x.output.bytes++;
    x.output.data=x.words.data;assert(lie_cuda_affine4_expand_validate(&x,&s,&e)==LIE_INVALID);x.columns=95;assert(lie_cuda_affine4_expand_layout(&x,&s,&e)==LIE_INVALID);
    puts("C17 linear layer connected spans, aliases, stopping order and expansion: PASS (CPU ONLY)");return 0;
}
