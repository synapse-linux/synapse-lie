/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_moe_next.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>

int main(void) {
  lie_qwen_hc_moe_next_binding b={.rows=2048,.hidden=2560,.streams=4,
                                .used=10,.parts=3,.gate_stride=513};
  assert(lie_qwen_hc_moe_register_even_shape(&b));
  assert(!lie_qwen_hc_moe_next_plan(&b)); /* Shape never validates null spans. */
  assert(!lie_qwen_hc_moe_register_even_shape(NULL));
  for(unsigned i=0;i<LIE_QWEN_HMN_BUFFERS;++i)
    b.buffer[i]=(lie_qwen_hc_moe_next_buffer){
        (void*)(uintptr_t)(0x100000000ull*(i+1)),1ull<<30};
  assert(lie_qwen_hc_moe_next_plan(&b));
  b.buffer[LIE_QWEN_HMN_NEXT]=b.buffer[LIE_QWEN_HMN_INJECT];
  assert(lie_qwen_hc_moe_next_plan(&b));
  for(unsigned n=0;n<=8193;++n) {
    lie_qwen_hc_moe_next_binding q=b;q.rows=n;
    assert(lie_qwen_hc_moe_register_even_shape(&q)==(n==2048));
  }
#define BAD(field,value) do { lie_qwen_hc_moe_next_binding q=b; q.field=value; \
  assert(!lie_qwen_hc_moe_register_even_shape(&q)); } while(0)
  BAD(rows,UINT32_MAX); BAD(hidden,0); BAD(hidden,2559); BAD(hidden,2561);
  BAD(streams,0); BAD(streams,3); BAD(streams,5); BAD(used,0); BAD(used,1);
  BAD(used,9); BAD(used,11); BAD(used,32); BAD(parts,0); BAD(parts,2);
  BAD(parts,4); BAD(gate_stride,0); BAD(gate_stride,257);
  BAD(gate_stride,512); BAD(gate_stride,514); BAD(gate_stride,4096);
#undef BAD
  b.buffer[LIE_QWEN_HMN_NEXT].data=(char*)b.buffer[LIE_QWEN_HMN_INJECT].data+16;
  assert(lie_qwen_hc_moe_register_even_shape(&b));
  assert(!lie_qwen_hc_moe_next_plan(&b)); /* Partial overlap never enqueues. */
  puts("HC private model shape and borrowed-binding isolation pass; no GPU work");
}
