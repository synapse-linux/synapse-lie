/* SPDX-License-Identifier: MIT */
/* Contract/order fixture only: fake device addresses are never dereferenced. */
#include "lie/cuda_moe.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
static unsigned calls,fail_at;
static lie_status step(unsigned n) { assert(++calls==n);return n==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_moe_router(const lie_cuda_moe_args *a,lie_error *e) { (void)a;(void)e;return step(1); }
lie_status lie_cuda_moe_select(const lie_cuda_moe_args *a,lie_error *e) { (void)a;(void)e;return step(2); }
lie_status lie_cuda_experts_route_enqueue(const lie_cuda_expert_plan *p,lie_error *e) { (void)e;assert(p->slots==11);return step(3); }
lie_status lie_cuda_experts_enqueue(const lie_cuda_expert_args *a,lie_error *e) {
    (void)e;
    if (calls==3) { assert(a->epilogue==2 && a->k==2560 && a->n==640);return step(4); }
    assert(a->epilogue==(a->plan.prefill?3u:0u) && a->k==640 && a->n==2560);return step(5);
}
lie_status lie_cuda_moe_combine(const lie_cuda_moe_args *a,lie_error *e) { (void)a;(void)e;return step(6); }
lie_status lie_cuda_moe_router_guard(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_moe_router(a,e); }
lie_status lie_cuda_moe_select_guard(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) { assert(g.data);return lie_cuda_moe_select(a,e); }
int main(void) {
    lie_cuda_moe_args a={.abi_version=1,.struct_bytes=sizeof(a),.dims=2560,.width=640,.input_stride=2568,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=129,.slots=11,.experts=513,.stream=(void*)1},
        .launch={1,sizeof(lie_cuda_expert_launch),128,128,0}};
    lie_cuda_span *spans[]={&a.x,&a.router,&a.gate_up,&a.down,&a.logits,&a.weights,&a.act,&a.pair_output,&a.output,
        &a.plan.picks,&a.plan.members,&a.plan.items,&a.plan.counts,&a.plan.rank,&a.plan.hist};
    for (unsigned i=0;i<sizeof(spans)/sizeof(*spans);++i) *spans[i]=(lie_cuda_span){(void*)((uintptr_t)(i+1)*0x1000000000ull),0x1000000000ull};
    lie_cuda_moe_sizes s;lie_error e={0};assert(lie_cuda_moe_validate(&a,&s,&e)==LIE_OK);
    assert(s.router==513*2560*2 && s.plan.pairs==1419 && s.gate_up==1050624000ull && s.down==525312000ull);
    for (unsigned mode=0;mode<2;++mode) { a.plan.prefill=mode;
        calls=fail_at=0;assert(lie_cuda_moe_enqueue(&a,&e)==LIE_OK && calls==6);
        for (unsigned stop=1;stop<=6;++stop) { calls=0;fail_at=stop;assert(lie_cuda_moe_enqueue(&a,&e)==LIE_BACKEND_FAILED && calls==stop); }
        lie_cuda_moe_args pairs=a;pairs.output=(lie_cuda_span){0};
        calls=fail_at=0;assert(lie_cuda_moe_pairs_enqueue(&pairs,&e)==LIE_OK && calls==5);
        assert(lie_cuda_moe_pairs_layout(&pairs,&s,&e)==LIE_OK && !s.output);
        for (unsigned stop=1;stop<=5;++stop) { calls=0;fail_at=stop;assert(lie_cuda_moe_pairs_enqueue(&pairs,&e)==LIE_BACKEND_FAILED && calls==stop); }
        lie_cuda_span guard={(void*)0x70000000000ull,4};calls=fail_at=0;
        assert(lie_cuda_moe_pairs_guard_enqueue(&pairs,guard,&e)==LIE_OK && calls==5);
        for(unsigned stop=1;stop<=5;++stop) { calls=0;fail_at=stop;assert(lie_cuda_moe_pairs_guard_enqueue(&pairs,guard,&e)==LIE_BACKEND_FAILED && calls==stop); }
        for(unsigned i=0;i<15;++i) if(i!=8) assert(lie_cuda_moe_pairs_guard_validate(&pairs,*spans[i],&e)==LIE_INVALID);
        guard.bytes=3;calls=0;assert(lie_cuda_moe_pairs_guard_enqueue(&pairs,guard,&e)==LIE_INVALID && !calls);
        calls=0;assert(lie_cuda_moe_pairs_enqueue(&a,&e)==LIE_INVALID && !calls);
    }
    calls=0;lie_cuda_moe_args b=a;b.output.data=a.x.data;assert(lie_cuda_moe_enqueue(&b,&e)==LIE_INVALID && !calls);
    b=a;b.router.bytes=s.router-1;assert(lie_cuda_moe_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.plan.slots=34;assert(lie_cuda_moe_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.plan.slots=1;assert(lie_cuda_moe_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.plan.experts=1025;assert(lie_cuda_moe_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.width=31;assert(lie_cuda_moe_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.limit=NAN;assert(lie_cuda_moe_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.logits.data=(void*)(UINTPTR_MAX-3);assert(lie_cuda_moe_validate(&b,&s,&e)==LIE_INVALID);
    puts("MoE C contracts and enqueue ordering: PASS (CPU ONLY)");return 0;
}
