/* SPDX-License-Identifier: MIT */
/* Exercise the runtime's actual descriptor updates without CUDA calls. */
#include <assert.h>
#include "../src/cuda_qwen4exp_runtime.c"

uint32_t lie_cuda_qwen4exp_weights_gate_up_kind(const lie_cuda_qwen4exp_weights *w) {
    (void)w;
    abort(); /* The fixture never lends a packed expert span. */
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
    free(r);
}
