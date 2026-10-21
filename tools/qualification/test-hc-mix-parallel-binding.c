/* SPDX-License-Identifier: MIT */
#include "hc-mix-parallel-probe.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  lie_hmp_binding b={0}; b.rows=2048; b.deferred=true; b.q8=true;
  for (unsigned i=0;i<LIE_HMP_COUNT;++i)
    b.span[i]=(lie_hmp_span){(void*)((uintptr_t)0x10000000+i*(uintptr_t)0x10000000),0x10000000};
  assert(lie_hmp_valid(&b));
  unsigned refused=0;
  for (unsigned i=0;i<LIE_HMP_COUNT;++i) {
    lie_hmp_binding x=b; x.span[i].data=NULL; assert(!lie_hmp_valid(&x)); ++refused;
    x=b; x.span[i].data=(char*)x.span[i].data+1; assert(!lie_hmp_valid(&x)); ++refused;
    x=b; x.span[i].bytes=1; assert(!lie_hmp_valid(&x)); ++refused;
    x=b; x.span[i].data=(void*)(UINTPTR_MAX-15); assert(!lie_hmp_valid(&x)); ++refused;
    for (unsigned j=0;j<i;++j) {
      x=b; x.span[i].data=x.span[j].data;
      assert(!lie_hmp_valid(&x)); ++refused;
    }
  }
  for (unsigned n=0;n<16;++n) {
    lie_hmp_binding x=b; x.rows=n; assert(!lie_hmp_valid(&x)); ++refused;
  }
  b.rows=8193; assert(!lie_hmp_valid(&b)); ++refused;
  b.rows=2048; b.deferred=false; b.q8=false;
  b.span[LIE_HMP_SCALES]=(lie_hmp_span){0};
  b.span[LIE_HMP_GAMMA]=(lie_hmp_span){0};
  b.span[LIE_HMP_Q8]=(lie_hmp_span){0}; assert(lie_hmp_valid(&b));
  printf("HC binding refusals: %u; optional spans and valid geometry passed\n",refused);
  return 0;
}
