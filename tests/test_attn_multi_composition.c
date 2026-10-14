/* SPDX-License-Identifier: MIT */
/* HOST contracts and stopping order only. Opaque fake DEVICE addresses are
 * never read: this fixture is not numerical inference or GPU qualification. */
#include "attn_layer_fixture.h"
#include "../src/cuda_attn_internal.h"
#include "../src/cuda_attn_layer_internal.h"
#include "../src/cuda_attn_multi_internal.h"
#include "../src/cuda_deferred_internal.h"
#include "../src/cuda_output_projection.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    lie_cuda_attn_layer_args a;
    lie_cuda_attn_multi_binding b;
    lie_row_tables_segment segments[3];
    lie_row_pointer_loan loans[3][12];
    lie_cuda_span positions[3],guard;
} fixture;
static uintptr_t next;
static lie_cuda_span alloc(size_t n) {
    if(!n)return (lie_cuda_span){0};
    uintptr_t p=next;next+=(n+255)/256*256+256;
    return (lie_cuda_span){(void*)p,n};
}
static lie_row_tables_span host(void *p,size_t n) { return (lie_row_tables_span){p,n}; }
static void init(fixture *f,unsigned bits,unsigned cap,unsigned streams,unsigned parts,unsigned moe_mode) {
    memset(f,0,sizeof(*f));next=UINT64_C(0x100000000);
    f->a=lie_test_attn_layer_make_modes(6,cap,0,moe_mode,bits,0,(void*)1,alloc);
    lie_cuda_attn_layer_args *a=&f->a;
    a->input=a->output=a->attention_hc.buffers[LIE_HC_H];a->output_pss=a->attention_hc.buffers[LIE_HC_PSS];
    for(unsigned i=0;i<LIE_HC_BUFFER_COUNT;++i)if(lie_cuda_deferred_role(i))a->mlp_hc.buffers[i]=a->attention_hc.buffers[i];
    a->moe.x=a->mlp_hc.buffers[LIE_HC_MIXED];
    if(parts) {
        a->attention.output.output_f32=1;lie_cuda_qmm_sizes z;
        assert(lie_cuda_output_plan(&a->attention.output,&z,NULL)==LIE_OK && z.split_k==8);
        a->attention.output.output=alloc(z.output_bytes);
    }
    a->attention.index.pool_status=alloc(streams*4);
    f->b=(lie_cuda_attn_multi_binding){.abi_version=1,.struct_bytes=sizeof(f->b),.layer=1,
        .tables={1,sizeof(lie_row_tables_args),streams,2,6,0,16,host(f->segments,streams*sizeof(*f->segments))},
        .positions=host(f->positions,streams*sizeof(*f->positions))};
    const lie_cuda_span cache[]={a->attention.prep.k,a->attention.prep.v,a->attention.prep.k_scales,
        a->attention.prep.v_scales,a->attention.prep.index_keys,a->attention.index.pooled};
    const unsigned lengths[]={1,3,2},first[]={0,cap>2048?2049:21,cap-3};
    for(unsigned s=0;s<streams;++s) {
        f->positions[s]=s?alloc(4):a->attention.prep.position;
        f->segments[s]=(lie_row_tables_segment){streams==1?cap-6:first[s],streams==1?6:lengths[s],host(f->loans[s],sizeof(f->loans[s])),{0}};
        for(unsigned li=0;li<2;++li)for(unsigned k=0;k<6;++k) {
            lie_cuda_span p=li==1 && !s?cache[k]:alloc(cache[k].bytes);
            f->loans[s][li*6+k]=(lie_row_pointer_loan){(uintptr_t)p.data,p.bytes};
        }
    }
    lie_row_tables_info z;assert(lie_row_tables_layout(&f->b.tables,&z,NULL)==LIE_OK);
    f->b.device_ints=alloc(z.i32_bytes);f->b.device_pointers=alloc(z.i64_bytes);f->guard=alloc(4);
    assert(lie_cuda_attn_block_multi_validate(&a->attention,&f->b,f->guard,NULL)==LIE_OK);
    assert(lie_cuda_attn_layer_deferred_multi_validate(a,&f->b,NULL,NULL,0,f->guard,NULL)==LIE_OK);
}
enum { RESET=1,HC_FIRST,INPUT,PREP,POOL,ROWS,SELECT,ATTN,GATE,OUTPUT,CHECK,HC_SECOND,MOE,LAYER_CHECK };
static unsigned expected[24],expected_n,calls,fail_at;
static const fixture *active;
static lie_cuda_span upstream;
static lie_status step(unsigned kind) {
    assert(calls<expected_n && expected[calls]==kind);++calls;
    return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
static unsigned stream_for(void *position) {
    for(unsigned s=0;s<active->b.tables.streams;++s)if(active->positions[s].data==position)return s;
    assert(0);return 0;
}
static void prepare(const fixture *f,int layer) {
    active=f;calls=fail_at=expected_n=0;upstream=f->guard;
    if(layer) { expected[expected_n++]=RESET;expected[expected_n++]=HC_FIRST; }
    expected[expected_n++]=INPUT;expected[expected_n++]=PREP;expected[expected_n++]=POOL;
    for(unsigned s=0;s<f->b.tables.streams;++s)if((f->segments[s].first+f->segments[s].rows)/4>512) {
        expected[expected_n++]=ROWS;expected[expected_n++]=SELECT;
    }
    expected[expected_n++]=ATTN;expected[expected_n++]=GATE;expected[expected_n++]=OUTPUT;expected[expected_n++]=CHECK;
    if(layer) { expected[expected_n++]=HC_SECOND;expected[expected_n++]=MOE;expected[expected_n++]=LAYER_CHECK; }
}
lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) {
    assert(!upstream.data && lie_cuda_qmm_validate(a,&(lie_cuda_qmm_sizes){0},e)==LIE_OK);
    assert(a->output.data==active->a.attention.prep.projected.data);return step(INPUT);
}
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_qmm_guard_validate(a,g,e)==LIE_OK);
    if(a->output.data==active->a.attention.prep.projected.data) { assert(g.data==upstream.data);return step(INPUT); }
    assert(!a->output_f32 && a->output.data==active->a.attention.output.output.data && g.data==active->a.attention.gate.status.data);
    return step(OUTPUT);
}
lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span g,lie_error *e) {
    assert(a->output_f32 && parts==8 && lie_cuda_output_guard_validate(a,g,e)==LIE_OK);
    assert(a->output.bytes==8u*6u*2560u*4u && g.data==active->a.attention.gate.status.data);return step(OUTPUT);
}
lie_status lie_cuda_attn_prep_multi_enqueue(const lie_cuda_attn_multi_args *m,lie_cuda_span g,lie_error *e) {
    assert(m->prep.rows==6 && m->prep.context==m->prep.capacity && m->tables.segments.data==active->segments);
    assert(m->device_ints.data==active->b.device_ints.data && m->device_pointers.data==active->b.device_pointers.data);
    assert(m->layer==1 && g.data==upstream.data);
    assert((g.data?lie_cuda_attn_multi_guard_validate(m,g,e):lie_cuda_attn_multi_validate(m,e))==LIE_OK);return step(PREP);
}
lie_status lie_cuda_qsa_pool_multi_enqueue(const lie_cuda_attn_multi_args *m,lie_error *e) {
    (void)e;assert(m->index.pool_status.bytes==active->b.tables.streams*4 && m->index.rows==6);return step(POOL);
}
lie_status lie_cuda_qsa_rows_guarded_enqueue(const lie_cuda_qsa_score_args *q,lie_cuda_span g,lie_error *e) {
    unsigned s=stream_for(q->position.data),at=0;for(unsigned i=0;i<s;++i)at+=active->segments[i].rows;
    assert(lie_cuda_qsa_score_guard_validate(q,g,e)==LIE_OK && q->rows==active->segments[s].rows);
    assert(q->context==active->segments[s].first+q->rows && q->context/4>512);
    assert(g.data==active->a.attention.prep.status.data);
    assert(q->scores.data==(char*)active->a.attention.index.scores.data+(size_t)at*((q->capacity+3)/4)*4);
    assert(q->keys.data==(void*)(uintptr_t)active->loans[s][10].address);
    assert(q->pooled.data==(void*)(uintptr_t)active->loans[s][11].address);return step(ROWS);
}
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *k,lie_cuda_span p,lie_cuda_span r,lie_error *e) {
    unsigned s=stream_for(k->position.data);
    assert(lie_cuda_qsa_select_guard_validate(k,p,r,e)==LIE_OK && k->rows==active->segments[s].rows);
    assert(k->context==active->segments[s].first+k->rows && p.data==(char*)active->a.attention.index.pool_status.data+s*4);return step(SELECT);
}
lie_status lie_cuda_attention_multi_enqueue(const lie_cuda_attn_multi_args *m,lie_error *e) {
    (void)e;assert(m->attention.rows==6 && m->attention.context==m->attention.capacity);return step(ATTN);
}
lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *a,lie_error *e) {
    assert(lie_cuda_attn_gate_validate(a,&(lie_cuda_attn_gate_sizes){0},e)==LIE_OK);
    assert(a->upstream_status.data==active->a.attention.attention.status.data);return step(GATE);
}
lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *a,lie_error *e) {
    (void)e;assert(a==&active->a.attention);return step(CHECK);
}
lie_status lie_cuda_attn_layer_device(const lie_cuda_attn_layer_args *a,lie_error *e) {
    (void)e;assert(a==&active->a);return step(RESET);
}
lie_status lie_cuda_hc_prompt_block_guard_enqueue(const lie_cuda_hc_writeback_args *w,const lie_cuda_hc_args *h,
    const lie_cuda_hc_prompt_profile *p,uint32_t qualified,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_hc_prompt_block_validate(w,h,p,qualified,g,e)==LIE_OK);
    if(h==&active->a.attention_hc) { assert(g.data==upstream.data);return step(HC_FIRST); }
    assert(h==&active->a.mlp_hc && g.data==active->a.attention.status.data);
    assert(w->mode==(active->a.attention.output.output_f32?3u:1u));return step(HC_SECOND);
}
lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) {
    assert(lie_cuda_moe_pairs_guard_validate(a,g,e)==LIE_OK && g.data==active->a.attention.status.data);return step(MOE);
}
lie_status lie_cuda_attn_layer_guard_check(const lie_cuda_attn_layer_args *a,lie_cuda_span g,lie_error *e) {
    (void)e;assert(a==&active->a && g.data==upstream.data);return step(LAYER_CHECK);
}
static void run(fixture *f) {
    fixture before;memcpy(&before,f,sizeof(before));
    prepare(f,0);assert(lie_cuda_attn_block_multi_enqueue_summed(&f->a.attention,&f->b,upstream,NULL)==LIE_OK && calls==expected_n);
    calls=0;upstream=(lie_cuda_span){0};
    assert(lie_cuda_attn_block_multi_enqueue_summed(&f->a.attention,&f->b,upstream,NULL)==LIE_OK && calls==expected_n);
    for(unsigned stop=1;stop<=expected_n;++stop) {
        calls=0;fail_at=stop;upstream=f->guard;
        assert(lie_cuda_attn_block_multi_enqueue_summed(&f->a.attention,&f->b,upstream,NULL)==LIE_BACKEND_FAILED && calls==stop);
        assert(!memcmp(&before,f,sizeof(before)));
    }
    lie_cuda_hc_writeback_args sentinel,out,w[3];memset(&sentinel,0x5c,sizeof(sentinel));lie_cuda_attn_layer_writebacks(&f->a,w);
    for(unsigned incoming=0;incoming<2;++incoming) {
        const unsigned qualified=0; /* Prompt write/norm fusion is ineligible in decode. */
        const lie_cuda_hc_writeback_args *prior=incoming?&w[2]:NULL;
        prepare(f,1);out=sentinel;
        assert(lie_cuda_attn_layer_deferred_multi_enqueue(&f->a,&f->b,prior,NULL,qualified,upstream,&out,NULL)==LIE_OK && calls==expected_n);
        assert(out.mode==2 && out.y.data==f->a.moe.pair_output.data && out.y_f32==!f->a.moe.plan.prefill);
        for(unsigned stop=1;stop<=expected_n;++stop) {
            calls=0;fail_at=stop;out=sentinel;
            assert(lie_cuda_attn_layer_deferred_multi_enqueue(&f->a,&f->b,prior,NULL,qualified,upstream,&out,NULL)==LIE_BACKEND_FAILED && calls==stop);
            assert(!memcmp(&sentinel,&out,sizeof(out)) && !memcmp(&before,f,sizeof(before)));
        }
    }
    active=NULL;fail_at=0;
}
static void refused(fixture *f,int block,unsigned line) {
    fixture before;memcpy(&before,f,sizeof(before));calls=0;lie_error e={0};
    lie_status admission=block?lie_cuda_attn_block_multi_validate(&f->a.attention,&f->b,f->guard,&e):
        lie_cuda_attn_layer_deferred_multi_validate(&f->a,&f->b,NULL,NULL,0,f->guard,&e);
    if(admission!=LIE_INVALID)fprintf(stderr,"Invalid composed descriptor admitted at fixture line %u: %d %s\n",line,admission,e.message);
    assert(admission==LIE_INVALID);
    lie_cuda_hc_writeback_args sentinel,out;memset(&sentinel,0x5c,sizeof(sentinel));out=sentinel;
    lie_status st=block?lie_cuda_attn_block_multi_enqueue_summed(&f->a.attention,&f->b,f->guard,&e):
        lie_cuda_attn_layer_deferred_multi_enqueue(&f->a,&f->b,NULL,NULL,0,f->guard,&out,&e);
    if(st!=LIE_INVALID)fprintf(stderr,"Invalid composed descriptor admitted: %d %s\n",st,e.message);
    assert(st==LIE_INVALID && !calls && e.message[0]);
    assert(!memcmp(&sentinel,&out,sizeof(out)) && !memcmp(&before,f,sizeof(before)));
}
static void refused_incoming(fixture *f,lie_cuda_hc_writeback_args *prior,int require_old_admission) {
    calls=0;lie_error e={0};lie_cuda_hc_writeback_args out,sentinel;memset(&sentinel,0x5c,sizeof(sentinel));out=sentinel;
    /* The old deferred scratch reuse contract admits this branch. The new
     * retained-loan rule must refuse it before the first HC consumes it. */
    lie_status old=lie_cuda_attn_layer_deferred_validate(&f->a,prior,NULL,0,f->guard,&e);
    if(require_old_admission && old!=LIE_OK)fprintf(stderr,"Old deferred admission refused prior Y %p: %s\n",prior->y.data,e.message);
    assert(!require_old_admission || old==LIE_OK);
    assert(lie_cuda_attn_layer_deferred_multi_enqueue(&f->a,&f->b,prior,NULL,0,f->guard,&out,&e)==LIE_INVALID);
    assert(!calls && e.message[0] && !memcmp(&sentinel,&out,sizeof(out)));
}
int main(void) {
    fixture f;const unsigned caps[]={128,8192,262144,1048576};
    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned c=0;c<4;++c)for(unsigned n=1;n<=3;n+=2)
        for(unsigned parts=0;parts<2;++parts)for(unsigned moe_mode=0;moe_mode<2;++moe_mode) {
            init(&f,bits,caps[c],n,parts,moe_mode);run(&f);
        }
#define REFUSE(change,block) do { init(&f,8,8192,3,1,1);change;refused(&f,block,__LINE__); }while(0)
    REFUSE(f.b.abi_version=0,1);REFUSE(f.b.struct_bytes--,1);REFUSE(f.b.layer=2,1);
    REFUSE(f.b.device_ints.bytes--,1);REFUSE(f.b.device_pointers.bytes--,1);
    REFUSE(f.b.positions.bytes--,1);REFUSE(f.positions[2].bytes--,1);
    REFUSE(f.loans[2][11].bytes--,1);REFUSE(f.a.attention.index.pool_status.bytes=8,1);
    REFUSE(f.b.device_ints.data=f.a.attention.input.words.data,1);
    REFUSE(f.b.device_pointers.data=f.a.attention.output.output.data,1);
    REFUSE(f.positions[2].data=f.a.attention.gate.out.data,1);
    REFUSE(f.loans[2][11].address=(uintptr_t)f.a.attention.output.output.data+f.a.attention.output.output.bytes-16,1);
    REFUSE(f.loans[2][5].address=(uintptr_t)f.a.attention.input.words.data,1);
    REFUSE(f.a.attention.index.pool_status.data=(char*)f.a.attention.gate.status.data-8,1);
    REFUSE((f.guard=(lie_cuda_span){NULL,4}),1);
    /* Layers must reject loans that standalone multi/block contracts permit. */
    REFUSE(f.b.device_ints.data=f.a.attention_hc.buffers[LIE_HC_SCALE].data,0);
    REFUSE(f.b.device_pointers.data=f.a.moe.plan.counts.data,0);
    REFUSE(f.positions[2].data=f.a.output.data,0);
    REFUSE(f.loans[2][11].address=(uintptr_t)f.a.moe.pair_output.data+f.a.moe.pair_output.bytes-16,0);
    REFUSE(f.loans[2][5].address=(uintptr_t)f.a.moe.down.data,0);
    REFUSE(f.a.attention.index.pool_status.data=(char*)f.a.status.data-8,0);
    REFUSE((f.guard=(lie_cuda_span){&f.b,4}),0);
    REFUSE(f.a.moe.plan.counts.data=f.loans[2],0);
    REFUSE(f.a.moe.plan.counts.data=f.segments,0);
    REFUSE(f.a.moe.plan.counts.data=f.positions,0);
    REFUSE(f.a.moe.plan.counts.data=&f.b,0);
    /* Exhaust outer canonical loans, including second HC injection, statuses,
     * MoE plan/output, mutable residual and FP32 projection's final slice. */
    init(&f,8,8192,3,1,1);lie_cuda_span *spans[96];lie_test_attn_layer_spans(&f.a,spans);
    for(unsigned i=0;i<96;++i)if(spans[i]->bytes) {
        lie_row_pointer_loan old=f.loans[2][5];
        f.loans[2][5].address=(uintptr_t)spans[i]->data;refused(&f,0,__LINE__);f.loans[2][5]=old;
        lie_cuda_span pos=f.positions[2];f.positions[2].data=spans[i]->data;refused(&f,0,__LINE__);f.positions[2]=pos;
    }
    /* The common bound need not equal a later stream's real end. */
    f.a.attention.prep.context=f.a.attention.index.context=f.a.attention.selection.context=f.a.attention.attention.context=6;
    run(&f);
    lie_cuda_hc_writeback_args wb[3];lie_cuda_attn_layer_writebacks(&f.a,wb);
    for(unsigned s=0;s<3;++s)for(unsigned li=0;li<2;++li)for(unsigned k=0;k<6;++k)if(f.loans[s][li*6+k].bytes) {
        lie_cuda_hc_writeback_args prior=wb[2];prior.y.data=(void*)(uintptr_t)f.loans[s][li*6+k].address;
        refused_incoming(&f,&prior,1);
    }
    for(unsigned s=0;s<3;++s) {
        lie_cuda_hc_writeback_args prior=wb[2];prior.y.data=f.positions[s].data;refused_incoming(&f,&prior,0);
    }
    lie_cuda_hc_writeback_args prior=wb[2];prior.y.data=f.b.device_ints.data;refused_incoming(&f,&prior,0);
    prior=wb[2];prior.y.data=f.b.device_pointers.data;refused_incoming(&f,&prior,0);
    /* Preserve the explicit full-window/decode scope. Old valid tiled and
     * prompt blocks cannot silently select multi through this binding. */
    lie_cuda_attn_block_args prompt=lie_test_attn_block_make(6,8192,1,8,0,(void*)1,alloc);
    assert(lie_cuda_attn_block_validate(&prompt,NULL)==LIE_OK);
    assert(lie_cuda_attn_block_multi_enqueue_summed(&prompt,&f.b,f.guard,NULL)==LIE_INVALID);
    lie_cuda_attn_block_args tiled=f.a.attention;tiled.tile_rows=3;tiled.tile_control=alloc(8);
    tiled.index.rows=tiled.selection.rows=tiled.attention.rows=3;
    tiled.index.position=tiled.selection.position=tiled.attention.position=(lie_cuda_span){tiled.tile_control.data,4};
    tiled.gate.upstream_status=(lie_cuda_span){(char*)tiled.tile_control.data+4,4};
    assert(lie_cuda_attn_block_validate(&tiled,NULL)==LIE_OK);
    assert(lie_cuda_attn_block_multi_enqueue_summed(&tiled,&f.b,f.guard,NULL)==LIE_INVALID);
    calls=0;lie_cuda_hc_writeback_args out;
    assert(lie_cuda_attn_layer_deferred_multi_enqueue(&f.a,&f.b,NULL,NULL,2,f.guard,&out,NULL)==LIE_INVALID && !calls);
    assert(lie_cuda_attn_layer_deferred_multi_enqueue(&f.a,&f.b,NULL,NULL,1,f.guard,&out,NULL)==LIE_INVALID && !calls);
    assert(lie_cuda_attn_layer_deferred_multi_enqueue(&f.a,&f.b,NULL,NULL,0,f.guard,NULL,NULL)==LIE_INVALID && !calls);
    puts("multi attention block/deferred layer loans and stopping order: PASS (HOST ONLY, no CUDA/model inference)");
    return 0;
}
