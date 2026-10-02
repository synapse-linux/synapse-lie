/* SPDX-License-Identifier: MIT */
/* Shapes, connections, aliases and submission order only; no device access. */
#include "attn_block_fixture.h"
#include <stdio.h>
static unsigned calls,fail_at;
static lie_status step(unsigned id) { assert(++calls==id);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_qmm_enqueue(const lie_cuda_qmm_args *a,lie_error *e) { (void)e;assert(a->n==13952);return step(1); }
lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) { return lie_cuda_qmm_enqueue(a,e); }
lie_status lie_cuda_attn_prep_enqueue(const lie_cuda_attn_prep_args *a,lie_error *e) { (void)e;assert(a->rows==33);return step(2); }
lie_status lie_cuda_qsa_score_guarded_enqueue(const lie_cuda_qsa_score_args *a,lie_cuda_span b,lie_error *e) { (void)a;(void)e;assert(b.data);return step(3); }
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span p,lie_cuda_span r,lie_error *e) { (void)a;(void)e;assert(p.data && r.data);return step(4); }
lie_status lie_cuda_attention_enqueue(const lie_cuda_attention_args *a,lie_error *e) { (void)e;assert(a->rows==33);return step(5); }
lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *a,lie_error *e) { (void)e;assert(a->rows==33);return step(6); }
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span p,lie_error *e) { (void)e;assert(p.data);return step(a->n==2560?7:1); }
lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *a,lie_error *e) { (void)e;assert(a->status.data);return step(8); }
lie_status lie_cuda_qmm_guarded_enqueue(const lie_cuda_qmm_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_qmm_enqueue(a,e); }
lie_status lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_attn_prep_enqueue(a,e); }
static uintptr_t next=0x10000;
static lie_cuda_span span(size_t n) { if (!n) return (lie_cuda_span){0};uintptr_t at=next;next+=(n+255)/256*256+256;return (lie_cuda_span){(void*)at,n}; }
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
    puts("Attention branch connections, canonical extents and submission order: PASS (CPU ONLY)");return 0;
}
