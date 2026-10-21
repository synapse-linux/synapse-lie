/* SPDX-License-Identifier: MIT */
#include "hc-mix-parallel-probe.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  lie_qwen_hmp_binding b={0}; b.rows=2048; b.deferred=true; b.q8=true;
  for (unsigned i=0;i<LIE_QWEN_HMP_COUNT;++i)
    b.span[i]=(lie_qwen_hmp_span){(void*)((uintptr_t)0x10000000+i*(uintptr_t)0x10000000),0x10000000};
  assert(lie_qwen_hmp_valid(&b));
  unsigned refused=0;
  for (unsigned i=0;i<LIE_QWEN_HMP_COUNT;++i) {
    lie_qwen_hmp_binding x=b; x.span[i].data=NULL; assert(!lie_qwen_hmp_valid(&x)); ++refused;
    x=b; x.span[i].data=(char*)x.span[i].data+1; assert(!lie_qwen_hmp_valid(&x)); ++refused;
    x=b; x.span[i].bytes=1; assert(!lie_qwen_hmp_valid(&x)); ++refused;
    x=b; x.span[i].data=(void*)(UINTPTR_MAX-15); assert(!lie_qwen_hmp_valid(&x)); ++refused;
    for (unsigned j=0;j<i;++j) {
      x=b; x.span[i].data=x.span[j].data;
      assert(!lie_qwen_hmp_valid(&x)); ++refused;
    }
  }
  for (unsigned n=0;n<16;++n) {
    lie_qwen_hmp_binding x=b; x.rows=n; assert(!lie_qwen_hmp_valid(&x)); ++refused;
  }
  b.rows=8193; assert(!lie_qwen_hmp_valid(&b)); ++refused;
  b.rows=2048; b.deferred=false; b.q8=false;
  b.span[LIE_QWEN_HMP_SCALES]=(lie_qwen_hmp_span){0};
  b.span[LIE_QWEN_HMP_GAMMA]=(lie_qwen_hmp_span){0};
  b.span[LIE_QWEN_HMP_Q8]=(lie_qwen_hmp_span){0}; assert(lie_qwen_hmp_valid(&b));
  lie_qwen_hc_projection_request p={2048,2048,10240,2560,4,320,10240,
      {1,320,10240},{1,10240,320},{0,4,10240},false,true,true,true,false};
  assert(lie_qwen_hmp_eligible(&p,true,false,true,true));
  assert(lie_qwen_hmp_eligible(&p,true,true,false,true));
  assert(!lie_qwen_hmp_eligible(&p,false,false,true,true));
  assert(!lie_qwen_hmp_eligible(&p,true,false,true,false));
  assert(!lie_qwen_hmp_eligible(&p,true,true,true,true));
  assert(!lie_qwen_hmp_eligible(&p,true,false,false,true));
  p.rows=1;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));p.rows=2048;
  p.xn_half=true;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));p.xn_half=false;
  p.exact_verify_pair=true;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));p.exact_verify_pair=false;
  p.up.storage_type=8;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));p.up.storage_type=1;
  p.up.cols=352;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));p.up.cols=320;
  p.down.storage_type=8;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));p.down.storage_type=1;
  p.matrix_rows=false;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));p.matrix_rows=true;
  p.max_half_cols=2560;assert(!lie_qwen_hmp_eligible(&p,true,false,true,true));
  printf("HC binding refusals: %u; optional spans and valid geometry passed\n",refused);
  return 0;
}
