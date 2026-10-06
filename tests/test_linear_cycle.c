/* SPDX-License-Identifier: MIT */
/* Actual C17 cycle composition with metadata-only numerical callbacks. */
#define main prior_cycle_fixture_main
#define lie_cuda_gdn_io_guard_enqueue fixture_io_guard
#define lie_cuda_gdn_tree_guard_enqueue fixture_tree_guard
#define lie_cuda_window_shift_enqueue fixture_window
#include "test_gdn_cycle.c"
#undef main
#undef lie_cuda_gdn_io_guard_enqueue
#undef lie_cuda_gdn_tree_guard_enqueue
#undef lie_cuda_window_shift_enqueue
#include "../src/cuda_linear_cycle_internal.h"
#include "../src/cuda_deferred_internal.h"
#include "../src/cuda_output_projection.h"
#include "lie/cuda_pre_moe.h"
static unsigned trace_calls,trace_fail;
static lie_status trace(unsigned expected) {
    assert(++trace_calls==expected);
    return trace_calls==trace_fail?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *a,
    const lie_cuda_hc_prompt_profile *p,uint32_t q,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_hc_prompt_block_validate(w,a,p,q,g,e)==LIE_OK);
    return trace(trace_calls?7:1);
}
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) {
    lie_cuda_qmm_sizes z;assert(lie_cuda_qmm_validate(a,&z,e)==LIE_OK && g.data);
    return trace(trace_calls==1?2:6);
}
lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span g,lie_error *e) {
    lie_cuda_qmm_sizes z;assert(lie_cuda_qmm_plan(a,&z,e)==LIE_OK);
    assert(a->output_f32 && a->n==2560 && a->k==3072 && parts==z.split_k);
    assert(lie_cuda_qmm_partials_guard_validate(a,parts,g,e)==LIE_OK);return trace(6);
}
lie_status lie_cuda_gdn_io_guard_enqueue(const lie_cuda_gdn_io_args *a,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_gdn_io_guard_validate(a,g,e)==LIE_OK);
    lie_status r=trace(a->kind==LIE_GDN_IO_FRONT?3:5);
    return r==LIE_OK?fixture_io_guard(a,g,e):r;
}
lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args *a,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_gdn_tree_guard_validate(a,g,e)==LIE_OK);
    lie_status r=trace(4);return r==LIE_OK?fixture_tree_guard(a,g,e):r;
}
lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_moe_pairs_guard_validate(a,g,e)==LIE_OK);
    return trace(8);
}
lie_status lie_cuda_linear_cycle_check(const lie_cuda_linear_cycle_args *a,lie_cuda_span g,lie_error *e) {
    (void)e;assert(a->status.bytes==4 && g.data);return trace(9);
}
lie_status lie_cuda_window_shift_enqueue(const lie_cuda_window_shift_args *a,lie_error *e) {
    lie_cuda_window_shift_sizes z;assert(lie_cuda_window_shift_validate(a,&z,e)==LIE_OK);
    assert((a->layers==1 || a->layers==2) && (a->streams==1 || a->streams==3) && a->taps==3);++window_calls;return LIE_OK;
}
static uintptr_t outer_address=UINT64_C(0x400000000000);
static lie_cuda_span outer(uint64_t n) {
    outer_address+=UINT64_C(0x100000000);return n?(lie_cuda_span){(void *)outer_address,n}:(lie_cuda_span){0};
}
static void single(fixture *f) {
    memset(f,0,sizeof(*f));lie_pending_rows_options o={1,4,1,SIZE_MAX};
    assert(lie_pending_rows_create(&o,&f->core,NULL)==LIE_OK);
    assert(lie_cuda_gdn_cycle_plan(&o,8,24,&f->sizes,NULL)==LIE_OK);
    f->arena=host(aligned_alloc(256,(size_t)((f->sizes.device_bytes+255u)&~UINT64_C(255))),f->sizes.device_bytes);
    assert(f->arena.data && lie_cuda_gdn_cycle_create(f->core,8,24,f->arena,(void *)16,
        f->sizes.metadata_bytes,f->sizes.pinned_bytes,&f->cycle,NULL)==LIE_OK);
    assert(lie_pending_rows_add(f->core,11,NULL)==LIE_OK);
    f->conv[0][0]=memory(1,0,3u*5120u*2u);f->state[0][0]=memory(2,0,24u*128u*128u*4u);
    f->states[0]=(lie_cuda_gdn_pending_state){11,host(f->conv[0],sizeof(lie_cuda_span)),host(f->state[0],sizeof(lie_cuda_span))};
}
static void attach(fixture *f) {
    lie_pending_rows_input in={11,1};numerical_calls=0;fail_stage=UINT_MAX;
    assert(lie_pending_rows_begin(f->core,&in,1,&f->ticket,NULL)==LIE_OK);
    assert(lie_cuda_gdn_cycle_begin(f->cycle,f->ticket,host(f->states,sizeof(*f->states)),NULL)==LIE_OK);
}
static void operands_at(fixture *f,uint32_t li,lie_cuda_linear_cycle_args *a) {
    *a=(lie_cuda_linear_cycle_args){.abi_version=1,.struct_bytes=sizeof(*a)};
    lie_cuda_gdn_cycle_weights w=weights(24);
    assert(lie_cuda_gdn_cycle_layer(f->cycle,f->ticket,li,&w,&a->round,NULL)==LIE_OK);
    uint32_t rows=a->round.front.rows;
    a->attention_hc=(lie_cuda_hc_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_hc_args),.rows=rows,.dims=2560,
        .streams=4,.low=320,.has_inject=1,.epsilon=1e-6f,.stream=(void *)16};
    a->mlp_hc=a->attention_hc;lie_cuda_hc_sizes hs;
    assert(lie_cuda_hc_layout(&a->attention_hc,&hs,NULL)==LIE_OK);
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i) {
        a->attention_hc.buffers[i]=outer(hs.bytes[i]);
        a->mlp_hc.buffers[i]=lie_cuda_deferred_role(i)?a->attention_hc.buffers[i]:outer(hs.bytes[i]);
    }
    a->input=a->output=a->attention_hc.buffers[LIE_HC_H];a->output_pss=a->attention_hc.buffers[LIE_HC_PSS];a->status=host(&f->final,4);
    a->projection=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_qmm_args),.m=rows,.n=8240,.k=2560,.input_stride=2560,.stream=(void *)16};
    a->output_projection=a->projection;a->output_projection.n=2560;a->output_projection.k=a->output_projection.input_stride=3072;
    lie_cuda_qmm_args *q[]={&a->projection,&a->output_projection};
    for(unsigned i=0;i<2;++i) {
        lie_cuda_qmm_sizes z;assert(lie_cuda_qmm_plan(q[i],&z,NULL)==LIE_OK);
        q[i]->words=outer(z.words_bytes);q[i]->scales=outer(z.parameter_bytes);q[i]->biases=outer(z.parameter_bytes);q[i]->output=outer(z.output_bytes);
    }
    a->projection.x=a->attention_hc.buffers[LIE_HC_MIXED];a->projection.sums=a->attention_hc.buffers[LIE_HC_MIX_SUMS];a->projection.output=a->round.front.buffers[LIE_GDN_IO_P];
    a->output_projection.x=a->round.back.buffers[LIE_GDN_IO_OUT];a->output_projection.sums=a->round.back.buffers[LIE_GDN_IO_XS];
    a->moe=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_moe_args),.dims=2560,.width=640,.input_stride=2560,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,.slots=11,.experts=513,.prefill=a->round.front.streams>1,.stream=(void *)16},
        .launch={1,sizeof(lie_cuda_expert_launch),128,128,0},.x=a->mlp_hc.buffers[LIE_HC_MIXED]};
    lie_cuda_moe_sizes z;assert(lie_cuda_moe_pairs_layout(&a->moe,&z,NULL)==LIE_OK);
    a->moe.router=outer(z.router);a->moe.gate_up=outer(z.gate_up);a->moe.down=outer(z.down);a->moe.logits=outer(z.logits);
    a->moe.weights=outer(z.weights);a->moe.act=outer(z.act);a->moe.pair_output=outer(z.pair_output);
    a->moe.plan.picks=outer(z.plan.picks_bytes);a->moe.plan.members=outer(z.plan.members_bytes);a->moe.plan.items=outer(z.plan.items_bytes);
    a->moe.plan.counts=outer(z.plan.counts_bytes);a->moe.plan.rank=outer(z.plan.rank_bytes);a->moe.plan.hist=outer(z.plan.hist_bytes);
}
static void operands(fixture *f,lie_cuda_linear_cycle_args *a) { operands_at(f,0,a); }
static void cohort(void) {
    fixture f;create(&f,24);lie_error e={0};
    for(unsigned round=0;round<2;++round) {
        begin(&f,round);numerical_calls=0;fail_stage=UINT_MAX;
        for(unsigned li=0;li<2;++li) {
            lie_cuda_linear_cycle_args a;operands_at(&f,li,&a);lie_cuda_span guard=host(&f.guard,4);
            assert(a.round.front.streams==3 && a.round.front.rows==6);
            assert(a.round.front.conv_loans.bytes==3*sizeof(lie_cuda_span));
            assert(a.round.tree.state_loans.bytes==3*sizeof(lie_cuda_span));
            if(round)assert(a.round.tree.pending_nodes==6 && a.round.tree.pending_width==2);
            lie_cuda_hc_writeback_args sentinel,out;memset(&sentinel,0x5a,sizeof(sentinel));out=sentinel;
            const lie_cuda_span *conv=a.round.front.conv_loans.data,*states=a.round.tree.state_loans.data;
            trace_calls=trace_fail=0;
            for(unsigned s=0;s<3;++s) {
                lie_cuda_linear_cycle_args bad=a;bad.status=states[s];bad.status.bytes=4;
                assert(lie_cuda_linear_cycle_enqueue(&bad,f.cycle,f.ticket,li,NULL,NULL,0,guard,&out,&e)==LIE_INVALID && !trace_calls);
                bad=a;bad.status=conv[s];bad.status.bytes=4;
                assert(lie_cuda_linear_cycle_pre_moe_enqueue(&bad,f.cycle,f.ticket,li,NULL,NULL,0,guard,&e)==LIE_INVALID && !trace_calls);
                assert(!memcmp(&out,&sentinel,sizeof(out)));
                lie_cuda_hc_writeback_args w[3];lie_cuda_linear_cycle_writebacks(&a,w);
                w[2].y.data=states[s].data;
                assert(lie_cuda_linear_cycle_pre_moe_enqueue(&a,f.cycle,f.ticket,li,&w[2],NULL,0,guard,&e)==LIE_INVALID && !trace_calls);
            }
            lie_cuda_linear_cycle_args bad=a;
            bad.status=(lie_cuda_span){(char*)a.round.front.conv_loans.data+a.round.front.conv_loans.bytes-4,4};
            assert(lie_cuda_linear_cycle_pre_moe_enqueue(&bad,f.cycle,f.ticket,li,NULL,NULL,0,guard,&e)==LIE_INVALID && !trace_calls);
            assert(lie_cuda_linear_cycle_enqueue(&a,f.cycle,f.ticket,li,NULL,NULL,0,guard,&out,&e)==LIE_OK && trace_calls==9);
            assert(out.rows==6 && out.y.data==a.moe.pair_output.data && out.weights.data==a.moe.weights.data);
        }
        assert(numerical_calls==6);finish(&f,LIE_PENDING_EXECUTED);
        const int32_t counts[3]={2,1,0};lie_cuda_gdn_cycle_commit c;uint32_t done=0;
        assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,counts,3,&c,&e)==LIE_OK && c.streams==3 && c.layers==2);
        assert(lie_cuda_gdn_cycle_accept_convolution(f.cycle,f.ticket,&e)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_seal(f.cycle,f.ticket,host(&f.final,4),&e)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,&e)==LIE_OK && done);
    }
    destroy(&f);
    for(unsigned split=0;split<2;++split)for(unsigned stage=1;stage<=(split?7u:9u);++stage) {
        create(&f,24);begin(&f,0);numerical_calls=0;fail_stage=UINT_MAX;
        lie_cuda_linear_cycle_args a;operands(&f,&a);lie_cuda_hc_writeback_args sentinel,out;
        memset(&sentinel,0x5a,sizeof(sentinel));out=sentinel;trace_calls=0;trace_fail=stage;
        lie_status r=split?lie_cuda_linear_cycle_pre_moe_enqueue(&a,f.cycle,f.ticket,0,NULL,NULL,0,host(&f.guard,4),&e):
            lie_cuda_linear_cycle_enqueue(&a,f.cycle,f.ticket,0,NULL,NULL,0,host(&f.guard,4),&out,&e);
        assert(r==LIE_BACKEND_FAILED && trace_calls==stage && !memcmp(&out,&sentinel,sizeof(out)));
        if(f.cycle->phase==LIE_GDN_CYCLE_ACTIVE) {
            assert(lie_cuda_gdn_cycle_seal(f.cycle,f.ticket,(lie_cuda_span){0},LIE_PENDING_UNCERTAIN,&e)==LIE_OK);
            uint32_t done=0;assert(lie_cuda_gdn_cycle_poll(f.cycle,f.ticket,&done,&e)==LIE_BACKEND_FAILED && done);
        } else assert(f.cycle->phase==LIE_GDN_CYCLE_FAILED);
        destroy(&f);
    }
    create(&f,24);begin(&f,0);numerical_calls=0;fail_stage=UINT_MAX;
    for(unsigned li=0;li<2;++li) {
        lie_cuda_linear_cycle_args a;operands_at(&f,li,&a);trace_calls=trace_fail=0;
        assert(lie_cuda_linear_cycle_pre_moe_enqueue(&a,f.cycle,f.ticket,li,NULL,NULL,0,host(&f.guard,4),&e)==LIE_OK && trace_calls==7);
        assert(lie_cuda_moe_pairs_guard_enqueue(&a.moe,host(&f.guard,4),&e)==LIE_OK && trace_calls==8);
        assert(lie_cuda_linear_cycle_check(&a,host(&f.guard,4),&e)==LIE_OK && trace_calls==9);
    }
    finish(&f,LIE_PENDING_EXECUTED);assert(lie_cuda_gdn_cycle_discard(f.cycle,f.ticket,&e)==LIE_OK);destroy(&f);
    puts("Three-context/two-layer cohort linear-cycle, reordered folds, all state/HOST loan aliases, 16 partial failures and pre-MoE boundary PASS (HOST ONLY)");
}
int main(void) {
    fixture f;single(&f);lie_cuda_hc_writeback_args result,sentinel;memset(&sentinel,0x5a,sizeof(sentinel));
    for(unsigned round=0;round<2;++round) {
        attach(&f);lie_cuda_linear_cycle_args a;operands(&f,&a);lie_cuda_span guard=host(&f.guard,4);lie_error e={0};
        if(round) {
            a.output_projection.output_f32=1;lie_cuda_qmm_sizes z;
            assert(lie_cuda_output_plan(&a.output_projection,&z,&e)==LIE_OK && z.split_k==4);
            a.output_projection.output=outer(z.output_bytes);
            lie_cuda_hc_writeback_args w[3];lie_cuda_linear_cycle_writebacks(&a,w);
            assert(w[1].mode==3 && w[1].parts==4 && w[1].branch.data==a.output_projection.output.data);
            lie_cuda_linear_cycle_args bad=a;--bad.output_projection.output.bytes;trace_calls=0;
            assert(lie_cuda_linear_cycle_enqueue(&bad,f.cycle,f.ticket,0,NULL,NULL,0,guard,&result,&e)==LIE_INVALID && !trace_calls);
            bad=a;bad.status=(lie_cuda_span){(char*)a.output_projection.output.data+z.output_bytes-4,4};
            assert(lie_cuda_linear_cycle_enqueue(&bad,f.cycle,f.ticket,0,NULL,NULL,0,guard,&result,&e)==LIE_INVALID && !trace_calls);
        }
        assert(a.round.tree.pending_nodes==round);
        assert(lie_cuda_linear_cycle_validate(&a,NULL,NULL,0,guard,&e)==LIE_OK);
        lie_pending_rows_ticket stale=f.ticket;stale.generation++;
        trace_calls=trace_fail=0;result=sentinel;
        assert(lie_cuda_linear_cycle_enqueue(&a,f.cycle,stale,0,NULL,NULL,0,guard,&result,&e)==LIE_INVALID);
        assert(!trace_calls && !memcmp(&result,&sentinel,sizeof(result)) && !status(&f).layers_attempted);
        lie_cuda_linear_cycle_args bad=a;bad.status.data=f.state[0][0].data;
        assert(lie_cuda_linear_cycle_enqueue(&bad,f.cycle,f.ticket,0,NULL,NULL,0,guard,&result,&e)==LIE_INVALID && !trace_calls);
        bad=a;lie_cuda_span changed=outer(a.round.front.buffers[LIE_GDN_IO_P].bytes);
        bad.round.front.buffers[LIE_GDN_IO_P]=bad.round.back.buffers[LIE_GDN_IO_P]=bad.projection.output=changed;
        assert(lie_cuda_linear_cycle_enqueue(&bad,f.cycle,f.ticket,0,NULL,NULL,0,guard,&result,&e)==LIE_INVALID && !trace_calls);
        assert(!memcmp(&result,&sentinel,sizeof(result)) && !status(&f).layers_attempted);
        assert(lie_cuda_linear_cycle_enqueue(&a,f.cycle,f.ticket,0,NULL,NULL,0,guard,&result,&e)==LIE_OK && trace_calls==9 && numerical_calls==3);
        assert(result.mode==2 && result.y.data==a.moe.pair_output.data && result.weights.data==a.moe.weights.data);
        finish(&f,LIE_PENDING_EXECUTED);int32_t keep=1;lie_cuda_gdn_cycle_commit commit;unsigned done=0;
        assert(lie_cuda_gdn_cycle_accept_begin(f.cycle,f.ticket,&keep,1,&commit,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_convolution(f.cycle,f.ticket,NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_seal(f.cycle,f.ticket,host(&f.final,4),NULL)==LIE_OK);
        assert(lie_cuda_gdn_cycle_accept_poll(f.cycle,f.ticket,&done,NULL)==LIE_OK && done);
    }
    destroy(&f);
    for(unsigned slices=0;slices<2;++slices)for(unsigned stage=1;stage<=9;++stage) {
        single(&f);attach(&f);lie_cuda_linear_cycle_args a;operands(&f,&a);result=sentinel;trace_calls=0;trace_fail=stage;
        if(slices) {
            a.output_projection.output_f32=1;lie_cuda_qmm_sizes z;
            assert(lie_cuda_output_plan(&a.output_projection,&z,NULL)==LIE_OK);a.output_projection.output=outer(z.output_bytes);
        }
        assert(lie_cuda_linear_cycle_enqueue(&a,f.cycle,f.ticket,0,NULL,NULL,0,host(&f.guard,4),&result,NULL)==LIE_BACKEND_FAILED);
        assert(trace_calls==stage && !memcmp(&result,&sentinel,sizeof(result)) && status(&f).layers_attempted==(stage>=3));
        /* Failure never fabricates a successful model frontier. Drain/poison
         * the real owner; retained loans remain alive through retirement. */
        if(f.cycle->phase==LIE_GDN_CYCLE_ACTIVE) {
            assert(lie_cuda_gdn_cycle_seal(f.cycle,f.ticket,(lie_cuda_span){0},LIE_PENDING_UNCERTAIN,NULL)==LIE_OK);
            unsigned done=0;assert(lie_cuda_gdn_cycle_poll(f.cycle,f.ticket,&done,NULL)==LIE_BACKEND_FAILED && done);
        }
        destroy(&f);
    }
    trace_fail=0;cohort();
    puts("Complete original linear-cycle binding/order, retained fold and nine partial failures: PASS (CPU metadata only)");return 0;
}
