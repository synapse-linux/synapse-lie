/* SPDX-License-Identifier: MIT */
/* Validate borrowed numerical/diagnostic spans without dereferencing them. */
#include "ssm-current-stages-probe.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
  const lie_scm_binding b={(void *)(uintptr_t)0x100000000ULL,
    (void *)(uintptr_t)0x200000000ULL,(void *)(uintptr_t)0x300000000ULL,
    (void *)(uintptr_t)0x400000000ULL,(void *)(uintptr_t)0x500000000ULL,
    (void *)(uintptr_t)0x600000000ULL,2048};
  uint64_t *stamps=(uint64_t *)(uintptr_t)0x700000000ULL;
  unsigned accepted=0,refused=0;
  for(unsigned n=1024;n<=2049;++n) {
    lie_scm_binding v=b;v.rows=n;lie_qwen_f16_projection_plan p;
    const size_t required=(size_t)((n+127)/128)*64*8*8;
    assert(lie_ssm_current_stage_plan(&v,stamps,LIE_SSM_CURRENT_STAGE_WORDS,&p));
    assert(p.grid_x==(n+127)/128 && p.grid_y==64 && p.threads==256);++accepted;
    memset(&p,0xa5,sizeof p);const lie_qwen_f16_projection_plan poison=p;
    assert(!lie_ssm_current_stage_plan(&v,stamps,required-1,&p));
    assert(memcmp(&p,&poison,sizeof p)==0);++refused;
  }
  lie_qwen_f16_projection_plan p;
  for(unsigned slot=0;slot<6;++slot) {
    const void *parts[6]={b.weights,b.input,b.conv,b.history,b.qkv,b.convolved};
    assert(!lie_ssm_current_stage_plan(&b,(const uint64_t *)parts[slot],LIE_SSM_CURRENT_STAGE_WORDS,&p));++refused;
  }
  assert(!lie_ssm_current_stage_plan(NULL,stamps,LIE_SSM_CURRENT_STAGE_WORDS,&p));
  assert(!lie_ssm_current_stage_plan(&b,NULL,LIE_SSM_CURRENT_STAGE_WORDS,&p));
  assert(!lie_ssm_current_stage_plan(&b,stamps,LIE_SSM_CURRENT_STAGE_WORDS,NULL));
  assert(!lie_ssm_current_stage_plan(&b,stamps,LIE_SSM_CURRENT_STAGE_WORDS+1,&p));
  assert(!lie_ssm_current_stage_plan(&b,(uint64_t *)((uintptr_t)stamps+1),LIE_SSM_CURRENT_STAGE_WORDS,&p));
  assert(!lie_ssm_current_stage_plan(&b,(uint64_t *)(UINTPTR_MAX&~(uintptr_t)7),LIE_SSM_CURRENT_STAGE_WORDS,&p));
  refused+=6;
  for(unsigned n=0;n<=8193;++n)if(n<1024 || n>2049) {
    lie_scm_binding v=b;v.rows=n;
    assert(!lie_ssm_current_stage_plan(&v,stamps,LIE_SSM_CURRENT_STAGE_WORDS,&p));++refused;
  }
  printf("{\"GPU_used\":false,\"valid_bounded_shapes\":%u,\"invalid_bindings\":%u,\"marks_per_wave\":8}\n",accepted,refused);
}
