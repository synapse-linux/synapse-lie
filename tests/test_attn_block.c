/* SPDX-License-Identifier: MIT */
/* Shapes, connections, aliases and submission order only; no device access. */
#include "attn_tile_fixture.h"
#include "../src/cuda_output_projection.h"
#include <stdio.h>
static unsigned calls,fail_at,tiled_mode,order[128],order_n;
static const lie_cuda_attn_prep_args *piece;
static unsigned tile_offset,window_context;
static lie_status step(unsigned id) { if(tiled_mode) { assert(calls<order_n && order[calls]==id);++calls; }else assert(++calls==id);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_qmm_enqueue(const lie_cuda_qmm_args *a,lie_error *e) { (void)e;assert(a->n==13952);return step(1); }
lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) { return lie_cuda_qmm_enqueue(a,e); }
lie_status lie_cuda_attn_prep_enqueue(const lie_cuda_attn_prep_args *a,lie_error *e) { (void)e;assert(a->rows==33 || tiled_mode);piece=a;return step(2); }
lie_status lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span b,lie_error *e) { assert(lie_cuda_qsa_score_guard_validate(a,b,e)==LIE_OK);return step(3); }
lie_status lie_cuda_qsa_pool_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span b,lie_error *e) {
    lie_cuda_qsa_score_sizes z;assert(tiled_mode && piece && a->rows==piece->rows && a->position.data==piece->position.data && a->context==piece->context);
    assert(b.data==piece->status.data && lie_cuda_qsa_pool_guard_validate(a,b,e)==LIE_OK);
    assert(lie_cuda_qsa_pool_layout(a,&z,e)==LIE_OK && !z.queries && !z.scores && !z.row_status);return step(10);
}
lie_status lie_cuda_qsa_rows_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span b,lie_error *e) {
    assert(tiled_mode && piece && lie_cuda_qsa_score_guard_validate(a,b,e)==LIE_OK);
    window_context=piece->context-piece->rows+tile_offset+a->rows;
    assert(a->context==window_context && a->queries.data==(char*)piece->iq.data+(size_t)tile_offset*1024);
    return step(3);
}
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span p,lie_cuda_span r,lie_error *e) { (void)e;assert(p.data && r.data);if(tiled_mode)assert(a->context==window_context);return step(4); }
lie_status lie_cuda_attention_enqueue(const lie_cuda_attention_args *a,lie_error *e) { (void)e;assert(a->rows==33 || tiled_mode);if(tiled_mode)assert(a->context==window_context);return step(5); }
lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *a,lie_error *e) { (void)e;assert(a->rows==33 || tiled_mode);return step(6); }
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span p,lie_error *e) { (void)e;assert(p.data);return step(a->n==2560?7:1); }
lie_status lie_cuda_qmm_partials_guard_enqueue(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span p,lie_error *e) {
    assert(a->n==2560 && a->k==6144 && a->output_f32 && parts==8);
    assert(lie_cuda_qmm_partials_guard_validate(a,parts,p,e)==LIE_OK);return step(7);
}
lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *a,lie_error *e) { (void)e;assert(a->status.data);return step(8); }
lie_status lie_cuda_qmm_guarded_enqueue(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_qmm_enqueue(a,e); }
lie_status lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_attn_prep_enqueue(a,e); }
lie_status lie_cuda_attn_tile_control(const lie_cuda_attn_block_args *a,uint32_t offset,uint32_t previous,uint32_t finish,lie_error *e) {
    (void)e;assert(tiled_mode && a->tile_rows && offset<=a->prep.rows && previous<=a->tile_rows);
    assert((finish && offset==a->prep.rows) || (!finish && offset<a->prep.rows));
    assert(offset?previous>0:!previous);tile_offset=offset;return step(9);
}
static uintptr_t next=0x10000;
static lie_cuda_span span(size_t n) { if (!n) return (lie_cuda_span){0};uintptr_t at=next;next+=(n+255)/256*256+256;return (lie_cuda_span){(void*)at,n}; }
static void no_release(lie_cuda_span s) { (void)s; }
int main(void) {
    lie_error e={0};
    for (unsigned mode=0;mode<2;++mode) for (unsigned bits=0;bits<=8;bits+=8) for (unsigned rope=0;rope<3;++rope) {
        lie_cuda_attn_block_args a=lie_test_attn_block_make(33,1048576,mode,bits,rope,(void*)1,span);
        calls=fail_at=0;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_OK && calls==8);
        calls=fail_at=0;assert(lie_cuda_attn_block_enqueue_summed(&a,&e)==LIE_OK && calls==8);
        for (unsigned i=1;i<=8;++i) { calls=0;fail_at=i;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==i); }
        lie_cuda_span guard=span(4);calls=fail_at=0;assert(lie_cuda_attn_block_guard_enqueue(&a,guard,&e)==LIE_OK && calls==8);
        calls=0;assert(lie_cuda_attn_block_guard_enqueue_summed(&a,guard,&e)==LIE_OK && calls==8);
        for(unsigned i=1;i<=8;++i) { calls=0;fail_at=i;assert(lie_cuda_attn_block_guard_enqueue_summed(&a,guard,&e)==LIE_BACKEND_FAILED && calls==i); }
        calls=0;assert(lie_cuda_attn_block_guard_enqueue(&a,(lie_cuda_span){0},&e)==LIE_INVALID && !calls);
        lie_cuda_span *p[45];lie_test_attn_block_spans(&a,p);
        for (unsigned i=0;i<45;++i) if (p[i]->bytes) {
            assert(lie_cuda_attn_block_guard_validate(&a,*p[i],&e)==LIE_INVALID);
            lie_cuda_span saved=*p[i];--p[i]->bytes;calls=0;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_INVALID && !calls);*p[i]=saved;
            for (unsigned j=0;j<i;++j) if (p[j]->bytes) { p[i]->data=p[j]->data;calls=0;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_INVALID && !calls);*p[i]=saved; }
        }
        lie_cuda_attn_block_args b=a;b.index.epsilon*=2;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.output.mode=!mode;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.gate.stream=(void*)2;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.selection.budget=1024;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.index.keys.data=span(b.index.keys.bytes).data;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.status.data=b.gate.status.data;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
    }
    const unsigned row_counts[]={33,257,513},tiles[]={7,256,256};
    /* Actual branch shape: all eight slices, including the last slice, are
     * owned/guarded before submission. Prefill never interprets FP32 as slices. */
    for(unsigned mode=0;mode<2;++mode) {
        lie_cuda_attn_block_args a=lie_test_attn_block_make(33,262144,mode,8,0,(void*)1,span);
        a.output.output_f32=1;
        if(mode) { calls=0;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_INVALID && !calls);continue; }
        lie_cuda_qmm_sizes z;assert(lie_cuda_output_plan(&a.output,&z,&e)==LIE_OK);
        assert(z.split_k==8 && z.output_bytes==8u*33u*2560u*4u);a.output.output=span(z.output_bytes);
        calls=fail_at=0;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_OK && calls==8);
        for(unsigned stop=1;stop<=8;++stop) { calls=0;fail_at=stop;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==stop); }
        lie_cuda_attn_block_args bad=a;--bad.output.output.bytes;calls=fail_at=0;
        assert(lie_cuda_attn_block_enqueue(&bad,&e)==LIE_INVALID && !calls);
        bad=a;bad.status=(lie_cuda_span){(char*)a.output.output.data+z.output_bytes-4,4};
        assert(lie_cuda_attn_block_enqueue(&bad,&e)==LIE_INVALID && !calls);
        lie_cuda_span last={(char*)a.output.output.data+z.output_bytes-4,4};
        assert(lie_cuda_attn_block_guard_enqueue(&a,last,&e)==LIE_INVALID && !calls);
    }
    for(unsigned mode=0;mode<2;++mode)for(unsigned bits=0;bits<=8;bits+=8)for(unsigned t=0;t<3;++t) {
        lie_cuda_attn_block_args a=lie_test_attn_block_make(row_counts[t],4096,mode,bits,0,(void*)1,span);
        lie_test_attn_tile(&a,tiles[t],span,no_release);
        assert(lie_cuda_attn_block_validate(&a,&e)==LIE_OK);
        lie_cuda_attn_block_args b=a;b.tile_control.bytes=7;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.tile_control.data=b.prep.position.data;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.index.position=b.prep.position;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        b=a;b.gate.upstream_status=b.attention.status;assert(lie_cuda_attn_block_validate(&b,&e)==LIE_INVALID);
        order_n=0;order[order_n++]=1;order[order_n++]=2;order[order_n++]=10;
        for(unsigned at=0;at<a.prep.rows;at+=a.tile_rows) { order[order_n++]=9;order[order_n++]=3;order[order_n++]=4;order[order_n++]=5; }
        order[order_n++]=9;order[order_n++]=6;order[order_n++]=7;order[order_n++]=8;
        tiled_mode=1;calls=fail_at=0;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_OK && calls==order_n);
        for(unsigned stop=1;stop<=order_n;++stop) { calls=0;fail_at=stop;assert(lie_cuda_attn_block_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==stop); }
        tiled_mode=0;
    }
    puts("Attention branch connections, canonical extents and submission order: PASS (CPU ONLY)");return 0;
}
