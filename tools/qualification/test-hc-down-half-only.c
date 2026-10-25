/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include "lie/gguf.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
 lie_qwen_hc_projection_request r={2048,8192,10240,2560,4,320,10240,
   {LIE_GGUF_F16,320,10240},{LIE_GGUF_F16,10240,320},
   {LIE_GGUF_F32,4,10240},false,true,true,true,false};
 const lie_qwen_hc_projection_request good=r;unsigned cases=0,accepted=0;
 for(unsigned rows=0;rows<=8193;++rows)for(unsigned ordinary=0;ordinary<2;++ordinary)
  for(unsigned observed=0;observed<2;++observed)for(int kind=-1;kind<=8;++kind) {
   r=good;r.rows=rows;
   const bool want=rows==2048&&ordinary&&!observed&&
      (kind==LIE_QWEN_HC_EPILOGUE_RAW_Q8||kind==LIE_QWEN_HC_EPILOGUE_RAW_F16||kind==LIE_QWEN_HC_EPILOGUE_DEFERRED);
   assert(lie_qwen_hc_down_half_only_eligible(&r,ordinary,(lie_qwen_hc_epilogue_kind)kind,observed)==want);
   ++cases;accepted+=want;
  }
 assert(accepted==3);
 assert(!lie_qwen_hc_down_half_only_eligible(NULL,true,LIE_QWEN_HC_EPILOGUE_RAW_Q8,false));++cases;
#define BAD(field,value) do { r=good;r.field=value; \
 assert(!lie_qwen_hc_down_half_only_eligible(&r,true,LIE_QWEN_HC_EPILOGUE_RAW_Q8,false));++cases; } while(0)
 BAD(max_batch,2047);BAD(max_half_cols,10239);BAD(hidden,1280);
 BAD(streams,3);BAD(rank,319);BAD(hc_dim,10208);BAD(xn_half,true);
 BAD(down.storage_type,LIE_GGUF_Q8_0);BAD(down.rows,319);BAD(down.cols,10208);
 BAD(up.storage_type,LIE_GGUF_Q8_0);BAD(up.rows,10208);BAD(up.cols,319);
 BAD(inject.storage_type,LIE_GGUF_F16);
#undef BAD
 r=good;
 /* Resolve the actual C17 producer/consumer policy across all norm/Q8 states;
  * an eligible producer cannot reach an F32 low-rank scalar consumer here. */
 unsigned routes=0;
 for(unsigned normed=0;normed<2;++normed)for(unsigned q8=0;q8<2;++q8)
  for(unsigned deferred=0;deferred<2;++deferred) {
   lie_qwen_hc_projection_route projection;
   assert(lie_qwen_hc_projection_route_make(&r,&projection));
   lie_qwen_hc_epilogue_request req={2560,4,LIE_GGUF_F32,true,true,false,true,
    normed,q8,deferred,projection.fused_projection,projection.fused_raw_projection,
    projection.fused_scalar_projection,false};
   lie_qwen_hc_epilogue_route consumer;
   assert(lie_qwen_hc_epilogue_route_make(&req,&consumer));
   assert(lie_qwen_hc_down_half_only_eligible(&r,true,consumer.kind,false));
   assert(!lie_qwen_hc_down_half_only_eligible(&r,true,consumer.kind,true));
   ++routes;
  }
 printf("HC half-only policy: %u phase/observer/shape cases, %u valid raw consumers, %u resolved norm/Q8 states; no model/GPU admission\n",cases,accepted,routes);
}
