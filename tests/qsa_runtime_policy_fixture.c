/* SPDX-License-Identifier: MIT */
/* Exercise the runtime's actual descriptor updates without CUDA calls. */
#include <assert.h>
#include "../src/cuda_qwen4exp_runtime.c"

uint32_t lie_cuda_qwen4exp_weights_gate_up_kind(const lie_cuda_qwen4exp_weights *w) {
    (void)w;
    abort(); /* The fixture never lends a packed expert span. */
}

/* Use the two observed layouts at each frontier as inputs to the real
 * retry and budget checks. No simulated planner, allocation or forward. */
static void check_window_budget(lie_cuda_qwen4exp_runtime *r,
    uint32_t position,uint32_t rows,uint64_t generic,uint64_t refined) {
    const uint32_t native=r->qsa_native_prefill,deep=r->qsa_refine_prefill;
    const uint32_t mask=native|(deep?LIE_CUDA_QWEN4EXP_QSA_REFINE:0u);
    const uint64_t first=deep?refined:generic;
    const uint64_t budgets[]={refined,refined-1u,generic,generic-1u,refined};
    for(size_t i=0;i<sizeof(budgets)/sizeof(*budgets);++i) {
        const uint64_t budget=budgets[i];
        r->active_slot=(uint32_t)i%r->state_slots;
        r->options.workspace_device_budget_bytes=budget;
        bind_phase_policy(r,LIE_CUDA_QMM_PREFILL,r->qsa_refine_prefill);
        const int retry=retry_without_refinement(r,LIE_CUDA_QMM_PREFILL,
            rows,position,262144u,first);
        assert(retry==(deep&&budget<refined));
        for(unsigned j=3;j<LIE_QWEN4EXP_Q2_LAYERS;j+=4)
            assert(r->attention[j].attention.qsa_prefill_variants==(retry?native:mask));
        assert(workspace_require_budget(r,retry?generic:first,NULL)==
            (budget<generic?LIE_RESOURCE_LIMIT:LIE_OK));
        assert(r->qsa_refine_prefill==deep&&r->qsa_native_prefill==native);
        assert(r->active_slot==(uint32_t)i%r->state_slots);
        bind_phase_policy(r,LIE_CUDA_QMM_DECODE,0u);
        assert(!retry_without_refinement(r,LIE_CUDA_QMM_DECODE,rows,position,
            262144u,budget+1u));
        for(unsigned j=3;j<LIE_QWEN4EXP_Q2_LAYERS;j+=4)
            assert(!r->attention[j].attention.qsa_prefill_variants);
    }
    /* A short tile alone, the exact 128K end and unaligned windows are
     * generic already. They cannot buy space with a refinement retry. */
    bind_phase_policy(r,LIE_CUDA_QMM_PREFILL,deep);
    assert(!retry_without_refinement(r,LIE_CUDA_QMM_PREFILL,31u,147456u,262144u,refined+1u));
    assert(!retry_without_refinement(r,LIE_CUDA_QMM_PREFILL,2048u,129024u,262144u,refined+1u));
    assert(!retry_without_refinement(r,LIE_CUDA_QMM_PREFILL,2048u,131073u,262144u,refined+1u));
}

void lie_test_qsa_phase_binding(uint32_t slots,uint32_t native,uint32_t refine) {
    lie_cuda_qwen4exp_runtime *r=calloc(1,sizeof(*r));
    assert(r);
    r->state_slots=slots;
    r->qsa_native_prefill=native;
    r->qsa_refine_prefill=refine;
    for(unsigned i=0;i<LIE_QWEN4EXP_Q2_LAYERS;i++)
        r->layers[i].kind=i%4u==3u?LIE_QWEN4EXP_QSA_ATTENTION:LIE_QWEN4EXP_RECURRENT;
    /* A tight workspace can require a second, generic deep prefill plan.
     * The next slot must recover the capability. No decode may inherit it. */
    for(unsigned slot=0;slot<slots;slot++) {
        r->active_slot=slot;
        const uint32_t full=native|(refine?LIE_CUDA_QWEN4EXP_QSA_REFINE:0u);
        bind_phase_policy(r,LIE_CUDA_QMM_PREFILL,r->qsa_refine_prefill);
        for(unsigned i=3;i<LIE_QWEN4EXP_Q2_LAYERS;i+=4)
            assert(r->attention[i].attention.qsa_prefill_variants==full);
        if(slot%2u==0u) {
            bind_phase_policy(r,LIE_CUDA_QMM_PREFILL,0u);
            for(unsigned i=3;i<LIE_QWEN4EXP_Q2_LAYERS;i+=4)
                assert(r->attention[i].attention.qsa_prefill_variants==native);
        }
        bind_phase_policy(r,LIE_CUDA_QMM_DECODE,r->qsa_refine_prefill);
        for(unsigned i=3;i<LIE_QWEN4EXP_Q2_LAYERS;i+=4)
            assert(!r->attention[i].attention.qsa_prefill_variants);
        assert(r->active_slot==slot&&r->state_slots==slots);
    }
    /* g01-spark-deep-http-20261218-r1, positions 133120 and 149067. */
    check_window_budget(r,131072u,2048u,741090560u,778842368u);
    check_window_budget(r,147456u,1611u,601977856u,643923968u);
    free(r);
}
