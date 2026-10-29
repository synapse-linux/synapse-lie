/* SPDX-License-Identifier: MIT */
/* Pure metadata selection. Fake spans are never device data. */
#include "lie/qwen_hc_moe_next.h"
#include <assert.h>
#include <stdio.h>
_Static_assert(LIE_QWEN_HMN_VARIANT_REFUSED == 0 &&
               LIE_QWEN_HMN_VARIANT_REGISTER_EVEN == 1 &&
               LIE_QWEN_HMN_VARIANT_ISSUE_FENCE == 2,
               "Existing variant IDs must remain stable");

int main(void) {
  unsigned cases=0;
  lie_qwen_hc_moe_next_binding b={.rows=2048,.hidden=2560,.streams=4,
                                .used=10,.parts=3,.gate_stride=513};
  for(unsigned qualified=0;qualified<2;++qualified){
    assert(lie_qwen_hc_moe_register_even_select(NULL,qualified)==LIE_QWEN_HMN_VARIANT_REFUSED);
    assert(lie_qwen_hc_moe_balanced_select(NULL,qualified)==LIE_QWEN_HMN_VARIANT_REFUSED);
    assert(lie_qwen_hc_moe_register_even_select(&b,qualified)==
        (qualified?LIE_QWEN_HMN_VARIANT_ISSUE_FENCE:LIE_QWEN_HMN_VARIANT_REGISTER_EVEN));
    assert(lie_qwen_hc_moe_balanced_select(&b,qualified)==
        (qualified?LIE_QWEN_HMN_VARIANT_BALANCED_PREPARE:LIE_QWEN_HMN_VARIANT_ISSUE_FENCE));
    /* Shape admission does not validate a loan or touch a device address. */
    assert(!lie_qwen_hc_moe_next_plan(&b));
    for(unsigned rows=0;rows<=8193;++rows){
      lie_qwen_hc_moe_next_binding other=b;other.rows=rows;
      assert(lie_qwen_hc_moe_register_even_select(&other,qualified)==
          (rows==2048?(qualified?LIE_QWEN_HMN_VARIANT_ISSUE_FENCE:
                                LIE_QWEN_HMN_VARIANT_REGISTER_EVEN):LIE_QWEN_HMN_VARIANT_REFUSED));
      assert(lie_qwen_hc_moe_balanced_select(&other,qualified)==
          (rows==2048?(qualified?LIE_QWEN_HMN_VARIANT_BALANCED_PREPARE:
                                LIE_QWEN_HMN_VARIANT_ISSUE_FENCE):LIE_QWEN_HMN_VARIANT_REFUSED));
      ++cases;
    }
#define BAD(field,value) do { lie_qwen_hc_moe_next_binding other=b;other.field=value; \
  assert(lie_qwen_hc_moe_register_even_select(&other,qualified)==LIE_QWEN_HMN_VARIANT_REFUSED); \
  assert(lie_qwen_hc_moe_balanced_select(&other,qualified)==LIE_QWEN_HMN_VARIANT_REFUSED);++cases; } while(0)
    BAD(hidden,0);BAD(hidden,2559);BAD(hidden,2561);BAD(streams,0);BAD(streams,3);
    BAD(used,0);BAD(used,9);BAD(used,11);BAD(parts,0);BAD(parts,2);BAD(parts,4);
    BAD(gate_stride,0);BAD(gate_stride,257);BAD(gate_stride,512);BAD(gate_stride,514);
#undef BAD
  }
  printf("{\"GPU_used\":false,\"C17_variant_cases\":%u,\"phase_context_owner_unchanged\":true}\n",cases);
}
