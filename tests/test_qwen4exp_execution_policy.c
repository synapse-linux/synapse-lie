/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_admission.h"
#include <assert.h>
#include <string.h>

int main(void) {
    lie_error e={{0}};
    lie_cuda_qwen4exp_admission_options source=lie_cuda_qwen4exp_policy_defaults(),out;
    source.context=8192;source.chunk=2048;source.memory_budget=UINT64_C(112000000000);
    assert(lie_cuda_qwen4exp_policy_resolve(&source,&out,&e)==LIE_OK);
    assert(source.fp8_prefill_budget == 0 && out.fp8_prefill_budget == 0);
    const lie_cuda_qwen4exp_admission_options native = out;
    const uint64_t forbidden[] = {1u, UINT64_C(4096)*1048576u, UINT64_MAX};
    for(size_t i=0; i<sizeof(forbidden)/sizeof(forbidden[0]); ++i) {
        lie_cuda_qwen4exp_admission_options attempted = source;
        attempted.fp8_prefill_budget = forbidden[i];
        assert(lie_cuda_qwen4exp_policy_resolve(&attempted,&out,&e)==LIE_UNSUPPORTED);
        assert(strstr(e.message,"requantization is prohibited"));
        assert(!memcmp(&out,&native,sizeof(out)));
        const lie_cuda_qwen4exp_admission_options unchanged=attempted;
        assert(lie_cuda_qwen4exp_policy_resolve(&attempted,&attempted,NULL)==LIE_UNSUPPORTED);
        assert(!memcmp(&attempted,&unchanged,sizeof(attempted)));
    }
    /* Regression: the shared-core caller omitted joint packing while the
     * direct client enabled it, although both selected fused decode. */
    assert(out.packed_joint_decode==1&&out.packed_dense_decode==1);
    assert(out.context==8192&&out.chunk==2048&&out.memory_budget==source.memory_budget);
    assert(source.packed_joint_decode==LIE_QWEN4EXP_PACKED_JOINT_AUTO);
    source.gdn_projection_fusion=source.qsa_projection_fusion=1;
    assert(lie_cuda_qwen4exp_policy_resolve(&source,&out,&e)==LIE_OK);
    assert(out.packed_joint_decode==0); /* Prefill fusion must not select decode packing. */
    source.gdn_projection_fusion=2;
    assert(lie_cuda_qwen4exp_policy_resolve(&source,&out,&e)==LIE_OK);
    assert(out.packed_joint_decode==1);
    source.packed_dense_decode=0;
    assert(lie_cuda_qwen4exp_policy_resolve(&source,&out,&e)==LIE_OK);
    assert(out.packed_joint_decode==0);
    source.packed_joint_decode=1;
    lie_cuda_qwen4exp_admission_options saved=out;
    assert(lie_cuda_qwen4exp_policy_resolve(&source,&out,&e)==LIE_INVALID);
    assert(!memcmp(&out,&saved,sizeof(out)));
    source=lie_cuda_qwen4exp_policy_defaults();source.packed_joint_decode=0;
    assert(lie_cuda_qwen4exp_policy_resolve(&source,&source,&e)==LIE_OK);
    assert(source.packed_joint_decode==0); /* Explicit diagnostic override remains effective. */
    source.shared_expert_fusion=4;
    saved=source;
    assert(lie_cuda_qwen4exp_policy_resolve(&source,&source,&e)==LIE_INVALID);
    assert(!memcmp(&source,&saved,sizeof(source)));
    return 0;
}
