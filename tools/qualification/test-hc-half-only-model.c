/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include "lie/kernel_plan.h"
#include "lie/gguf.h"
#include <assert.h>
#include <stdio.h>
#include <stdint.h>
int main(void) {
 lie_qwen_hc_projection_request r={2048,8192,10240,2560,4,320,10240,
   {LIE_GGUF_F16,320,10240},{LIE_GGUF_F16,10240,320},
   {LIE_GGUF_F32,4,10240},false,true,true,true,false};
 lie_qwen_hc_half_only_scope s={0,2048,262273,true,false,false,false,false,false,false};
 unsigned cases=0,accepted=0;
 for(uint32_t prefix=0;prefix<=8193;++prefix)for(unsigned flags=0;flags<128;++flags) {
  s.prefix=prefix;s.prefill=(flags&1)!=0;s.mtp=(flags&2)!=0;
  s.speculative=(flags&4)!=0;s.batched=(flags&8)!=0;s.vision=(flags&16)!=0;
  s.steering=(flags&32)!=0;s.observed=(flags&64)!=0;
  bool want=flags==1 && prefix<=6144;
  assert(lie_qwen_hc_half_only_model_eligible(&r,LIE_QWEN_HC_EPILOGUE_RAW_Q8,&s)==want);
  ++cases;accepted+=want;
 }
 assert(accepted==6145);
 s=(lie_qwen_hc_half_only_scope){0,2048,262273,true,false,false,false,false,false,false};
 for(uint32_t rows=0;rows<=8193;++rows) {
  s.rows=rows;assert(lie_qwen_hc_half_only_model_eligible(&r,LIE_QWEN_HC_EPILOGUE_RAW_Q8,&s)==(rows==2048));++cases;
 }
 s.rows=2048;
 assert(!lie_qwen_hc_half_only_model_eligible(NULL,LIE_QWEN_HC_EPILOGUE_RAW_Q8,&s));++cases;
 assert(!lie_qwen_hc_half_only_model_eligible(&r,LIE_QWEN_HC_EPILOGUE_RAW_Q8,NULL));++cases;
 for(uint32_t capacity=0;capacity<=8193;++capacity) {
  s.capacity=capacity;assert(lie_qwen_hc_half_only_model_eligible(&r,LIE_QWEN_HC_EPILOGUE_RAW_Q8,&s)==(capacity>=2048));++cases;
 }
 s.capacity=UINT32_MAX;
 for(uint32_t prefix=UINT32_MAX-4096;prefix!=UINT32_MAX;++prefix) {
  s.prefix=prefix;assert(!lie_qwen_hc_half_only_model_eligible(&r,LIE_QWEN_HC_EPILOGUE_RAW_Q8,&s));++cases;
 }
 s.prefix=UINT32_MAX;assert(!lie_qwen_hc_half_only_model_eligible(&r,LIE_QWEN_HC_EPILOGUE_RAW_Q8,&s));++cases;
 s.prefix=0;
 for(int consumer=-1;consumer<=8;++consumer) {
  bool want=consumer==LIE_QWEN_HC_EPILOGUE_RAW_Q8||consumer==LIE_QWEN_HC_EPILOGUE_RAW_F16||consumer==LIE_QWEN_HC_EPILOGUE_DEFERRED;
  assert(lie_qwen_hc_half_only_model_eligible(&r,(lie_qwen_hc_epilogue_kind)consumer,&s)==want);++cases;
 }
 for(unsigned compiled=0;compiled<2;++compiled) {
  const char *values[]={NULL,"","0","1","01","10","true"," 1","1 ","-1"};
  for(unsigned i=0;i<sizeof(values)/sizeof(values[0]);++i) {
   assert((compiled&&lie_kernel_variant_enabled(false,values[i]))==(compiled&&i==3));++cases;
  }
 }
 printf("HC half-only model: %u phase/context/observer/consumer/override cases, %u eligible scopes; no GPU/model admission\n",cases,accepted);
}
