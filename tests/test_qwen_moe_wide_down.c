/* SPDX-License-Identifier: MIT */
#include "lie/qwen_moe_vector.h"
#include "lie/gguf.h"
#include <assert.h>
#include <stdint.h>
int main(void) {
    assert(!lie_qwen_experts_wide_down_candidate(NULL));
    assert(!lie_qwen_experts_cohort_down_candidate(NULL));
    lie_qwen_moe_scratch_plan plan;
    assert(lie_qwen_moe_scratch_plan_make(LIE_GGUF_Q2_K,768,640,160,512,1,false,&plan));
    assert(plan.padded_k==1024 && plan.q8_bytes==160*32*36 && !plan.group_bytes);
    assert(plan.total_bytes==plan.q8_bytes);
    for (uint32_t type=0;type<64;++type)
      for (uint32_t tokens=0;tokens<=17;++tokens)
        for (uint32_t used=0;used<=2;++used)
          for (uint32_t k=767;k<=769;++k)
            for (uint32_t m=2559;m<=2561;++m)
              for (uint32_t experts=511;experts<=513;++experts)
                for (uint32_t ff=639;ff<=641;++ff)
                  for (unsigned prefill=0;prefill<2;++prefill)
                    for (int delta=-1;delta<=1;++delta) {
                        const uint32_t rows=tokens*10+(uint32_t)delta;
                        const lie_qwen_experts_request r={{type,k,m,experts},rows,used,tokens,ff,prefill!=0};
                        const bool want=type==LIE_GGUF_Q2_K && tokens>=4 && tokens<=8 &&
                            used==1 && k==768 && m==2560 && experts==512 && ff==640 &&
                            !prefill && delta==0;
                        assert(lie_qwen_experts_wide_down_candidate(&r)==want);
                        const bool cohort=type==LIE_GGUF_Q2_K && tokens==16 && used==1 &&
                            k==768 && m==2560 && experts==512 && ff==640 && !prefill && delta==0;
                        assert(lie_qwen_experts_cohort_down_candidate(&r)==cohort);
                        if(want)assert(lie_qwen_experts_route_select(&r)==LIE_QWEN_EXPERTS_VECTOR);
                    }
    lie_qwen_experts_request r={{LIE_GGUF_Q2_K,768,2560,512},10,1,1,640,false};
    assert(lie_qwen_experts_route_select(&r)==LIE_QWEN_EXPERTS_FIXED_Q2_DOWN);
    assert(!lie_qwen_experts_wide_down_candidate(&r));
    r.tokens=UINT32_MAX;r.rows=UINT32_MAX;
    assert(!lie_qwen_experts_wide_down_candidate(&r));
    return 0;
}
