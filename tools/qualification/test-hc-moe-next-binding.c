/* SPDX-License-Identifier: MIT */
#include "hc-moe-next-probe.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  lie_hmn_binding b = {.rows=2048,.hidden=2560,.streams=4,.used=10,
                       .parts=3,.gate_stride=257};
  for (unsigned i=0;i<LIE_HMN_BUFFERS;++i)
    b.buffer[i]=(lie_hmn_buffer){(void*)(uintptr_t)(0x100000000ull*(i+1)),1ull<<30};
  assert(lie_hmn_plan(&b));
  b.buffer[LIE_HMN_NEXT]=b.buffer[LIE_HMN_INJECT];
  assert(lie_hmn_plan(&b));
  const size_t gate_bytes=((size_t)(b.rows-1)*b.gate_stride+1)*sizeof(float);
  b.buffer[LIE_HMN_GATE].bytes=gate_bytes;
  assert(lie_hmn_plan(&b));
  b.buffer[LIE_HMN_GATE].bytes=gate_bytes-1;
  assert(!lie_hmn_plan(&b));
  b.buffer[LIE_HMN_GATE].bytes=1ull<<30;
  for(unsigned n=1;n<=8192;++n)
    for(unsigned state=0;state<8;++state)
      assert(lie_qwen_hc_moe_next_rows(n,state&1,state&2,state&4)==
             (n==2048&&(state&1)&&(state&2)&&!(state&4)));
  unsigned negative=0;
#define BAD(change) do { lie_hmn_binding x=b; change; assert(!lie_hmn_plan(&x)); ++negative; } while(0)
  BAD(x.rows=0); BAD(x.rows=15); BAD(x.rows=8193); BAD(x.rows=UINT32_MAX);
  BAD(x.hidden=2559); BAD(x.streams=3); BAD(x.used=0); BAD(x.used=33);
  BAD(x.parts=2); BAD(x.gate_stride=0); BAD(x.gate_stride=4097);
  for (unsigned i=0;i<LIE_HMN_BUFFERS;++i) {
    BAD(x.buffer[i].data=NULL); BAD(x.buffer[i].bytes=1);
    BAD(x.buffer[i].data=(char*)x.buffer[i].data+1);
    BAD(x.buffer[i].data=(void*)(UINTPTR_MAX-15));
  }
  BAD(x.buffer[LIE_HMN_NEXT].data=(char*)x.buffer[LIE_HMN_INJECT].data+16);
  BAD(x.buffer[LIE_HMN_HALF]=x.buffer[LIE_HMN_RES]);
  for (unsigned n=16;n<=8192;n*=2) { b.rows=n; assert(lie_hmn_plan(&b)); }
  assert(!lie_hmn_plan(NULL)); ++negative;
  printf("{\"passed\":true,\"invalid_bindings_refused\":%u}\n",negative);
}
