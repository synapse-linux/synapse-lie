/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include <assert.h>
#include <string.h>
static lie_qwen_hc_projection_request request(void) {
 const lie_qwen_hc_projection_request r={
  .rows=2,.max_batch=2048,.max_half_cols=10240,.hidden=2560,
  .streams=4,.rank=320,.hc_dim=10240,
  .down={1,320,10240},.up={1,10240,320},.inject={0,4,10240},
  .inject_output=true,.has_inject=true,.exact_verify_pair=true};
 return r;
}
static void rejected(const lie_qwen_hc_projection_request *r) {
 lie_qwen_hc_pair_plan p;memset(&p,0x5a,sizeof p);
 const lie_qwen_hc_pair_plan saved=p;
 assert(!lie_qwen_hc_pair_plan_make(r,&p));assert(!memcmp(&p,&saved,sizeof p));
}
int main(void) {
 for(unsigned rows=0;rows<129;++rows)for(unsigned type=0;type<32;++type) {
  lie_qwen_hc_projection_request r=request();r.rows=rows;r.down.storage_type=type;
  lie_qwen_hc_pair_plan p;
  if(rows>=2&&rows<=8&&type==1) {
   assert(lie_qwen_hc_pair_plan_make(&r,&p));
   assert(p.rows==rows&&p.down_grid==320&&p.down_threads==512&&
          p.up_grid==320&&p.up_threads==256&&p.inject_parts==10);
  }else rejected(&r);
 }
 for(unsigned field=0;field<16;++field) {
  lie_qwen_hc_projection_request r=request();
  switch(field) {
   case 0:r.hc_dim--;break;case 1:r.hidden--;break;case 2:r.streams--;break;
   case 3:r.rank--;break;case 4:r.down.rows--;break;case 5:r.down.cols--;break;
   case 6:r.up.rows--;break;case 7:r.up.cols--;break;case 8:r.up.storage_type=8;break;
   case 9:r.inject.storage_type=1;break;case 10:r.inject.rows--;break;
   case 11:r.inject.cols--;break;case 12:r.xn_half=true;break;
   case 13:r.matrix_rows=true;break;case 14:r.exact_verify_pair=false;break;
   case 15:r.max_batch=1;break;
  }rejected(&r);
 }
 lie_qwen_hc_projection_request r=request();lie_qwen_hc_pair_plan p;
 r.has_inject=false;assert(lie_qwen_hc_pair_plan_make(&r,&p));
 r=request();r.inject_output=false;r.inject.storage_type=8;
 assert(lie_qwen_hc_pair_plan_make(&r,&p));
 rejected(0);assert(!lie_qwen_hc_pair_plan_make(&r,0));return 0;
}
