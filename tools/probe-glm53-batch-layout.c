/* SPDX-License-Identifier: MIT */
#include "batch_internal.h"
#include <stdio.h>
int main(void) {
  const unsigned contexts[]={2048,16384,32768,65536,131072,262144,524288,1048576};
  for(unsigned i=0;i<sizeof(contexts)/sizeof(contexts[0]);++i) {
    lie_glm53_batch_plan p={0};lie_error e={{0}};
    lie_status s=lie_glm53_batch_plan_make(contexts[i],2048,&p,&e);
    printf("context=%u status=%d total=%zu scores=%zu expert=%zu scratch=%zu selected=%zu\n",
      contexts[i],s,p.total_bytes,p.bytes[GB_SCORES],p.bytes[GB_EXPERT],
      p.bytes[GB_SCRATCH],p.bytes[GB_SELECTED]);
    if(s!=LIE_OK)return 1;
  }
  return 0;
}
