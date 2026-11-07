/* SPDX-License-Identifier: MIT */
/* Actual C17 observation contract; no model or device work. */
#include "lie/qwen_matrix.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned cases=0,eligible=0;
    const char *roles[]={"ssm.input.stack","attn.qkv.stack","unrelated"};
    const uint32_t widths[]={2560,2592};
    const uint32_t outputs[]={16384,13312,16383};
    const uint32_t rows[]={0,1,2,8,9,2048};
    for(unsigned role=0;role<3;++role)for(unsigned k=0;k<2;++k)
    for(unsigned m=0;m<3;++m)for(unsigned source=0;source<2;++source)
    for(unsigned device=0;device<2;++device) {
        lie_qwen_matrix_observer o;
        lie_qwen_matrix_observer_init(&o,4096);
        uint16_t indices[2];
        const uint32_t st=source?LIE_GGUF_F16:LIE_GGUF_Q8_0;
        const uint32_t dt=device?LIE_GGUF_F16:LIE_GGUF_Q8_0;
        assert(lie_qwen_matrix_observer_bind(&o,roles[role],st,dt,
            widths[k],outputs[m],indices,NULL)==LIE_OK);
        const lie_qwen_matrix_observer initial=o;
        lie_qwen_dense_request unbound={dt,widths[k],outputs[m],1,false,4096};
        lie_qwen_matrix_observer_record(&o,indices[1],&unbound,LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT);
        assert(o.failed); /* Shape eligibility alone is not plan admission. */
        o=initial;
        const bool allowed=role<2&&k==0&&m==role&&!source&&!device;
        assert(lie_qwen_matrix_observer_bind_q8_weight_hint(&o,NULL)==
            (allowed?LIE_OK:LIE_UNSUPPORTED));
        if(allowed) {
            ++eligible;
            assert(o.plan.fingerprint!=initial.plan.fingerprint);
            assert(o.plan.entries[indices[0]].selected_variant==LIE_QWEN_POLICY_Q8);
            assert(o.plan.entries[indices[1]].selected_variant==LIE_QWEN_POLICY_Q8_WEIGHT_HINT);
            const lie_qwen_matrix_observer once=o;
            assert(lie_qwen_matrix_observer_bind_q8_weight_hint(&o,NULL)==LIE_OK);
            assert(!memcmp(&o,&once,sizeof o));
        } else assert(!memcmp(&o,&initial,sizeof o));
        const lie_qwen_matrix_observer prepared=o;
        for(unsigned phase=0;phase<2;++phase)for(unsigned prefill=0;prefill<2;++prefill)
        for(unsigned n=0;n<sizeof(rows)/sizeof(*rows);++n) {
            o=prepared;
            const lie_qwen_dense_request r={dt,widths[k],outputs[m],rows[n],prefill!=0,4096};
            lie_qwen_matrix_observer_record(&o,indices[phase],&r,LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT);
            const bool expected=allowed&&phase==1&&!prefill&&rows[n]==1;
            assert(o.failed!=expected);
            lie_kernel_plan_info snapshot;lie_kernel_plan_info_init(&snapshot);
            const lie_kernel_plan_info empty=snapshot;
            assert(lie_qwen_matrix_observer_snapshot(&o,&snapshot,NULL)==
                (expected?LIE_OK:LIE_BACKEND_FAILED));
            if(expected) {
                assert(snapshot.entries[indices[1]].dispatch_count==1);
                assert(snapshot.entries[indices[1]].observed_route_mask==
                    (UINT64_C(1)<<LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT));
                const lie_qwen_matrix_observer after=o;
                assert(lie_qwen_matrix_observer_bind_q8_weight_hint(&o,NULL)==LIE_BACKEND_FAILED);
                assert(!memcmp(&o,&after,sizeof o));
            } else assert(!memcmp(&snapshot,&empty,sizeof snapshot));
            ++cases;
        }
        if(!allowed)continue;
        o=prepared;
        /* MTP/batched and prefill callers keep native routes despite the
         * ordinary-AR hint policy. The semantic caller, not row count alone,
         * decides whether the hint is requested. */
        lie_qwen_dense_request r={LIE_GGUF_Q8_0,2560,outputs[m],1,false,4096};
        lie_qwen_matrix_observer_record(&o,indices[1],&r,LIE_QWEN_DENSE_Q8_VEC);
        r.rows=2;
        lie_qwen_matrix_observer_record(&o,indices[1],&r,LIE_QWEN_DENSE_Q8_VEC);
        r.rows=9;
        lie_qwen_matrix_observer_record(&o,indices[1],&r,LIE_QWEN_DENSE_Q8_F16);
        r.rows=2048;r.prefill=true;
        lie_qwen_matrix_observer_record(&o,indices[0],&r,LIE_QWEN_DENSE_Q8_F16);
        assert(!o.failed&&o.plan.entries[indices[1]].dispatch_count==3&&
            o.plan.entries[indices[0]].dispatch_count==1);
        const lie_qwen_matrix_observer dispatched=o;
        assert(lie_qwen_matrix_observer_bind_q8_weight_hint(&o,NULL)==LIE_BACKEND_FAILED);
        assert(!memcmp(&o,&dispatched,sizeof o));
        o=prepared;
        lie_qwen_matrix_observer_record(&o,UINT16_MAX,&r,LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT);
        assert(o.failed);
        o=prepared;
        lie_qwen_matrix_observer_record(&o,indices[1],NULL,LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT);
        assert(o.failed);
        o=prepared;r.prefill=false;r.rows=1;r.max_half_cols=0;
        lie_qwen_matrix_observer_record(&o,indices[1],&r,LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT);
        assert(o.failed);
    }
    lie_qwen_matrix_observer empty;lie_qwen_matrix_observer_init(&empty,4096);
    assert(lie_qwen_matrix_observer_bind_q8_weight_hint(&empty,NULL)==LIE_UNSUPPORTED);
    assert(lie_qwen_matrix_observer_bind_q8_weight_hint(NULL,NULL)==LIE_BACKEND_FAILED);
    empty.failed=true;
    assert(lie_qwen_matrix_observer_bind_q8_weight_hint(&empty,NULL)==LIE_BACKEND_FAILED);
    assert(eligible==2&&cases==1728);
    printf("{\"passed\":true,\"GPU_used\":false,\"observer_cases\":%u,"
        "\"eligible_role_shapes\":%u,\"native_fallbacks_preserved\":true}\n",cases,eligible);
    return 0;
}
