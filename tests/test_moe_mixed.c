/* SPDX-License-Identifier: MIT */
/* Actual C17 joined-expert pipeline over metadata-only numerical callbacks. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "lie/cuda_moe_mixed.h"
#include "lie/cuda_copy.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
static unsigned calls,fail_at;
static uintptr_t address=UINT64_C(0x1000000000);
static const lie_cuda_moe_mixed_args *active;
static lie_cuda_span memory(uint64_t bytes) {
    address+=UINT64_C(0x1000000000);return (lie_cuda_span){(void*)address,bytes};
}
static lie_status step(unsigned n) { assert(++calls==n);return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK; }
lie_status lie_cuda_copy_guard_enqueue(lie_cuda_span input,lie_cuda_span output,uint64_t bytes,lie_cuda_span guard,void *stream,lie_error *e) {
    assert(lie_cuda_copy_guard_validate(input,output,bytes,guard,stream,e)==LIE_OK);
    assert(input.data==active->decode_input.data && bytes==(uint64_t)active->decode_rows*active->joined->dims*2);
    assert(output.data==(char*)active->joined->x.data+(uint64_t)active->prefill_rows*active->joined->dims*2);
    assert(guard.data==active->guard.data && stream==active->joined->plan.stream);return step(1);
}
lie_status lie_cuda_moe_router(const lie_cuda_moe_args *a,lie_error *e) { (void)e;assert(a==active->joined);return step(2); }
lie_status lie_cuda_moe_select(const lie_cuda_moe_args *a,lie_error *e) { (void)e;assert(a==active->joined);return step(3); }
lie_status lie_cuda_moe_router_guard(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) { assert(g.data==active->guard.data);return lie_cuda_moe_router(a,e); }
lie_status lie_cuda_moe_select_guard(const lie_cuda_moe_args *a,lie_cuda_span g,lie_error *e) { assert(g.data==active->guard.data);return lie_cuda_moe_select(a,e); }
lie_status lie_cuda_experts_route_enqueue(const lie_cuda_expert_plan *p,lie_error *e) {
    lie_cuda_expert_plan_sizes z;assert(lie_cuda_expert_plan_layout(p,&z,e)==LIE_OK && z.tile==64);
    assert(p->prefill==1 && p->rows==active->prefill_rows+active->decode_rows);return step(4);
}
lie_status lie_cuda_experts_enqueue(const lie_cuda_expert_args *a,lie_error *e) {
    (void)e;assert(a->plan.rows==active->joined->plan.rows && a->plan.prefill==1);
    if(calls==4) { assert(a->epilogue==2 && a->x.data==active->joined->x.data);return step(5); }
    assert(a->epilogue==3 && a->output.data==active->joined->pair_output.data);return step(6);
}
lie_status lie_cuda_moe_combine(const lie_cuda_moe_args *a,lie_error *e) { (void)a;(void)e;assert(0);return LIE_INVALID; }
static void create(uint32_t rp,uint32_t rd,lie_cuda_moe_args *m,lie_cuda_moe_mixed_args *a) {
    *m=(lie_cuda_moe_args){.abi_version=1,.struct_bytes=sizeof(*m),.dims=2560,.width=640,.input_stride=2560,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rp+rd,.slots=11,.experts=513,.prefill=1,.stream=(void*)16},
        .launch={1,sizeof(lie_cuda_expert_launch),128,128,0}};
    lie_cuda_moe_sizes z;assert(lie_cuda_moe_pairs_layout(m,&z,NULL)==LIE_OK);
    m->x=memory(z.x);m->router=memory(z.router);m->gate_up=memory(z.gate_up);m->down=memory(z.down);
    m->logits=memory(z.logits);m->weights=memory(z.weights);m->act=memory(z.act);m->pair_output=memory(z.pair_output);
    m->plan.picks=memory(z.plan.picks_bytes);m->plan.members=memory(z.plan.members_bytes);m->plan.items=memory(z.plan.items_bytes);
    m->plan.counts=memory(z.plan.counts_bytes);m->plan.rank=memory(z.plan.rank_bytes);m->plan.hist=memory(z.plan.hist_bytes);
    *a=(lie_cuda_moe_mixed_args){.abi_version=1,.struct_bytes=sizeof(*a),.prefill_rows=rp,.decode_rows=rd,.joined=m,
        .decode_input=memory((uint64_t)rd*2560*2),.guard=memory(4)};
    a->decode=(lie_cuda_moe_mixed_window){4,memory((uint64_t)rd*2560*4*2),memory((uint64_t)rd*10*4*4),memory((uint64_t)rd*4*2)};
    a->prefill=(lie_cuda_moe_mixed_window){4,memory((uint64_t)rp*2560*4*2),memory((uint64_t)rp*10*4*4),memory((uint64_t)rp*4*2)};
}
static void refused(const lie_cuda_moe_mixed_args *a,lie_cuda_moe_mixed_result *out) {
    calls=fail_at=0;lie_error e={0};lie_cuda_moe_mixed_result before=*out;
    assert(lie_cuda_moe_mixed_enqueue(a,out,&e)==LIE_INVALID && !calls && e.message[0]);
    assert(!memcmp(out,&before,sizeof(before)));
}
int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && !strcmp(argv[1],"--oracle")));unsigned oracle=argc==2,case_id=0;
    const uint32_t prompt[]={1,33,256,513,2048},decode[]={1,5,7,35};
    if(oracle)puts("[");
    for(unsigned p=0;p<5;++p)for(unsigned d=0;d<4;++d) {
        lie_cuda_moe_args m;lie_cuda_moe_mixed_args a;create(prompt[p],decode[d],&m,&a);active=&a;
        lie_cuda_moe_mixed_result sentinel,out;memset(&sentinel,0x5a,sizeof(sentinel));out=sentinel;
        calls=fail_at=0;assert(lie_cuda_moe_mixed_validate(&a,&out,NULL)==LIE_OK && !calls && !memcmp(&out,&sentinel,sizeof(out)));
        assert(lie_cuda_moe_mixed_enqueue(&a,&out,NULL)==LIE_OK && calls==6);
        assert(out.decode.rows==a.decode_rows && out.prefill.rows==a.prefill_rows && !out.decode.y_f32 && !out.prefill.y_f32);
        assert(out.decode.h.data==a.decode.residual.data && out.prefill.h.data==a.prefill.residual.data);
        assert(out.decode.inject.data==a.decode.inject.data && out.prefill.inject.data==a.prefill.inject.data);
        assert(out.prefill.y.data==m.pair_output.data && out.prefill.weights.data==m.weights.data);
        assert(out.fault.data==(char*)m.plan.counts.data+8 && out.fault.bytes==4);
        if(oracle) {
            lie_cuda_expert_plan_sizes z;assert(lie_cuda_expert_plan_layout(&m.plan,&z,NULL)==LIE_OK);
            printf("%s{\"prefill_rows\":%u,\"decode_rows\":%u,\"dims\":2560,\"slots\":11,\"group_tile\":%u,\"copy_bytes\":%llu,\"decode_y_offset\":%llu,\"decode_y_bytes\":%llu,\"decode_weights_offset\":%llu,\"decode_weights_bytes\":%llu,\"prefill_y_bytes\":%llu,\"prefill_weights_bytes\":%llu,\"trace\":[\"copy\",\"router\",\"select\",\"group\",\"gate_up\",\"down\"]}",
                case_id?",\n":"",a.prefill_rows,a.decode_rows,z.tile,(unsigned long long)a.decode_input.bytes,
                (unsigned long long)((uintptr_t)out.decode.y.data-(uintptr_t)m.pair_output.data),(unsigned long long)out.decode.y.bytes,
                (unsigned long long)((uintptr_t)out.decode.weights.data-(uintptr_t)m.weights.data),(unsigned long long)out.decode.weights.bytes,
                (unsigned long long)out.prefill.y.bytes,(unsigned long long)out.prefill.weights.bytes);
        }
        ++case_id;
        for(unsigned stage=1;stage<=6;++stage) {
            calls=0;fail_at=stage;out=sentinel;
            assert(lie_cuda_moe_mixed_enqueue(&a,&out,NULL)==LIE_BACKEND_FAILED && calls==stage && !memcmp(&out,&sentinel,sizeof(out)));
        }
        lie_cuda_moe_mixed_args bad=a;out=sentinel;bad.decode_rows++;refused(&bad,&out);
        bad=a;bad.prefill_rows=0;refused(&bad,&out);
        bad=a;bad.decode_input.bytes--;refused(&bad,&out);
        bad=a;bad.decode_input=m.x;refused(&bad,&out);
        bad=a;bad.decode_input.data=&bad;calls=fail_at=0;lie_error e={0};
        assert(lie_cuda_moe_mixed_enqueue(&bad,&out,&e)==LIE_INVALID && !calls && strstr(e.message,"immutable metadata overlaps"));
        assert(!memcmp(&out,&sentinel,sizeof(out)));
        bad=a;bad.prefill.residual=a.decode.residual;bad.prefill.residual.bytes=a.prefill.residual.bytes;refused(&bad,&out);
        bad=a;bad.decode.pss=a.guard;bad.decode.pss.bytes=a.decode.pss.bytes;refused(&bad,&out);
        bad=a;bad.guard=(lie_cuda_span){0};refused(&bad,&out);
        bad=a;bad.decode.inject=m.weights;bad.decode.inject.bytes=a.decode.inject.bytes;refused(&bad,&out);
        bad=a;bad.prefill.hc_streams=2;refused(&bad,&out);
        lie_cuda_moe_args old=m;m.plan.prefill=0;refused(&a,&out);m=old;
        m.input_stride+=8;refused(&a,&out);m=old;
        lie_cuda_moe_mixed_args before=a;calls=0;
        assert(lie_cuda_moe_mixed_enqueue(&a,(lie_cuda_moe_mixed_result*)(void*)&a,NULL)==LIE_INVALID && !calls && !memcmp(&a,&before,sizeof(a)));
        calls=0;assert(lie_cuda_moe_mixed_enqueue(&a,NULL,NULL)==LIE_INVALID && !calls);
    }
    if(oracle)puts("\n]");
    else puts("Original mixed expert join: 20 row geometries, one copy/router/group/gate-up/down, BF16 pending views, disjoint loan/output refusals and 120 partial faults PASS (HOST ONLY)");
    return 0;
}
