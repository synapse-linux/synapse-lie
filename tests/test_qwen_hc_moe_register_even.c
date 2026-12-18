/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc_moe_next.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>

int main(void) {
  assert(lie_qwen_hc_moe_register_even_enabled(true,NULL));
  assert(!lie_qwen_hc_moe_register_even_enabled(false,NULL));
  for(unsigned d=0;d<2;++d) {
    assert(lie_qwen_hc_moe_register_even_enabled(d,"1"));
    const char *invalid[]={"","0","true","01","10"," 1","1 ","off"};
    for(unsigned i=0;i<sizeof(invalid)/sizeof(invalid[0]);++i)
      assert(!lie_qwen_hc_moe_register_even_enabled(d,invalid[i]));
  }
  for(uint32_t prefix=0;prefix<262144;prefix+=2048)
    assert(lie_qwen_hc_moe_register_even_context_allowed(prefix,2048,262273));
  assert(lie_qwen_hc_moe_register_even_context_allowed(260096,2048,262144));
  assert(!lie_qwen_hc_moe_register_even_context_allowed(260096,2048,262143));
  assert(!lie_qwen_hc_moe_register_even_context_allowed(260097,2048,262273));
  assert(!lie_qwen_hc_moe_register_even_context_allowed(262144,2048,264192));
  assert(!lie_qwen_hc_moe_register_even_context_allowed(UINT32_MAX,2048,UINT32_MAX));
  assert(!lie_qwen_hc_moe_register_even_context_allowed(UINT32_MAX-1024,2048,UINT32_MAX));
  assert(!lie_qwen_hc_moe_register_even_context_allowed(2048,2048,0));
  assert(!lie_qwen_hc_moe_register_even_context_allowed(8192,2048,4096));
  const uint32_t rows[]={0,1,2,4,8,16,128,2047,2049,4096};
  for(unsigned i=0;i<sizeof(rows)/sizeof(rows[0]);++i)
    assert(!lie_qwen_hc_moe_register_even_context_allowed(8192,rows[i],262273));
  for (uint32_t prefix = 0; prefix < 262144; prefix += 2048)
    assert(lie_qwen_hc_moe_half_resume_default(prefix, 2048, 262273));
  assert(lie_qwen_hc_moe_half_resume_default(260096, 2048, 262144));
  assert(!lie_qwen_hc_moe_half_resume_default(260096, 2048, 262143));
  assert(!lie_qwen_hc_moe_half_resume_default(262144, 2048, 264192));
  assert(!lie_qwen_hc_moe_half_resume_default(129024, 2048, 131071));
  assert(!lie_qwen_hc_moe_half_resume_default(131073, 2048, 262273));
  assert(!lie_qwen_hc_moe_half_resume_default(1, 2048, 8192));
  assert(!lie_qwen_hc_moe_half_resume_default(0, 2047, 8192));
  assert(lie_qwen_q2_mtp_short_hc(true, 0, 2048, 4096));
  assert(!lie_qwen_q2_mtp_short_hc(false, 0, 2048, 4096));
  assert(!lie_qwen_q2_mtp_short_hc(true, 2048, 2048, 4096));
  assert(!lie_qwen_q2_mtp_short_hc(true, 0, 2047, 4096));
  assert(!lie_qwen_q2_mtp_short_hc(true, 0, 2048, 16384));
  assert(!lie_qwen_q2_mtp_short_hc(true, 0, 2048, 262273));
  assert(!lie_qwen_q2_mtp_first_enabled(true, true, NULL));
  assert(!lie_qwen_q2_mtp_first_enabled(true, true, "0"));
  assert(!lie_qwen_q2_mtp_first_enabled(false, true, "1"));
  assert(!lie_qwen_q2_mtp_first_enabled(true, false, "1"));
  assert(lie_qwen_q2_mtp_first_enabled(true, true, "1"));
  assert(lie_qwen_q2_mtp_release_first(true, 0, 2048, 262273));
  assert(!lie_qwen_q2_mtp_release_first(false, 0, 2048, 262273));
  assert(!lie_qwen_q2_mtp_release_first(true, 2048, 2048, 262273));
  assert(!lie_qwen_q2_mtp_release_first(true, 0, 2047, 262273));
  assert(!lie_qwen_q2_mtp_release_first(true, 0, 1, 262273));
  assert(!lie_qwen_q2_mtp_release_first(true, 0, 2048, 4096));
  assert(lie_qwen_hc_moe_half_resume_mtp_default(2048, 2048, 262273));
  assert(!lie_qwen_hc_moe_half_resume_mtp_default(0, 2048, 262273));
  assert(!lie_qwen_hc_moe_half_resume_mtp_default(4096, 2048, 262273));
  assert(!lie_qwen_hc_moe_half_resume_mtp_default(2048, 2047, 262273));
  assert(!lie_qwen_hc_moe_half_resume_mtp_default(2048, 2048, 16384));
  assert(lie_qwen_q2_mtp_later_full_chunk(4096, 2048, 262273));
  assert(lie_qwen_q2_mtp_later_full_chunk(6144, 2048, 262273));
  assert(!lie_qwen_q2_mtp_later_full_chunk(2048, 2048, 262273));
  assert(!lie_qwen_q2_mtp_later_full_chunk(8192, 2048, 262273));
  assert(!lie_qwen_q2_mtp_later_full_chunk(4096, 2047, 262273));
  assert(!lie_qwen_q2_mtp_later_full_chunk(4096, 2048, 16384));
  for (uint32_t p = 0; p <= 262144; ++p)
    assert(lie_qwen_q2_mtp_extended_chunk(p, 2048, 262273) == (p == 8192 || p == 10240));
  for (uint32_t p = 8192; p <= 10240; p += 2048) {
    assert(!lie_qwen_q2_mtp_extended_chunk(p, 1, 262273));
    assert(!lie_qwen_q2_mtp_extended_chunk(p, 2047, 262273));
    assert(!lie_qwen_q2_mtp_extended_chunk(p, 2049, 262273));
    assert(!lie_qwen_q2_mtp_extended_chunk(p, 2048, 16384));
    assert(!lie_qwen_q2_mtp_extended_chunk(p, 2048, 262272));
    assert(!lie_qwen_q2_mtp_extended_chunk(p, 2048, 262274));
  }
  assert(lie_qwen_q2_mtp_limit(true, NULL, NULL) == 12288);
  assert(lie_qwen_q2_mtp_limit(true, "1", "0") == 12288);
  assert(lie_qwen_q2_mtp_limit(true, NULL, "1") == 32768);
  assert(lie_qwen_q2_mtp_limit(true, "0", "1") == 0);
  assert(lie_qwen_q2_mtp_limit(false, "1", "1") == 12288);
  assert(lie_qwen_q2_mtp_limit(false, NULL, "1") == 0);
  for (uint32_t p = 0; p <= 262144; ++p) {
    const bool full = p >= 8192 && p % 2048 == 0;
    assert(lie_qwen_q2_mtp_continuation(12288, p, 2048, 262273) == (full && p < 12288));
    assert(lie_qwen_q2_mtp_continuation(32768, p, 2048, 262273) == (full && p < 32768));
    assert(!lie_qwen_q2_mtp_continuation(0, p, 2048, 262273));
    assert(!lie_qwen_q2_mtp_continuation(32769, p, 2048, 262273));
    assert(!lie_qwen_q2_mtp_continuation(32768, p, 2048, 262272));
    assert(!lie_qwen_q2_mtp_continuation(32768, p, 2048, 262274));
    assert(!lie_qwen_q2_mtp_continuation(32768, p, 2048, 16384));
    assert(!lie_qwen_q2_mtp_continuation(32768, p, 2047, 262273));
    assert(!lie_qwen_q2_mtp_continuation(32768, p, 2049, 262273));
    assert(!lie_qwen_q2_mtp_continuation(32768, p, 1, 262273));
  }
  for (uint32_t p = 0; p <= 6144; p += 2048) {
    assert(lie_qwen_q2_mtp_c8_prompt(true, true, p, 2048, 16384));
    assert(!lie_qwen_q2_mtp_c8_prompt(true, true, p, 2048, 4096));
    assert(!lie_qwen_q2_mtp_c8_prompt(false, true, p, 2048, 16384));
    assert(!lie_qwen_q2_mtp_c8_prompt(true, false, p, 2048, 16384));
    assert(!lie_qwen_q2_mtp_c8_prompt(true, true, p, 2048, 262273));
    assert(!lie_qwen_q2_mtp_c8_prompt(true, true, p, 2047, 16384));
    assert(!lie_qwen_q2_mtp_c8_prompt(true, true, p+1, 2048, 16384));
  }
  assert(!lie_qwen_q2_mtp_c8_prompt(true, true, 8192, 2048, 16384));
  for (uint32_t width = 1; width <= 8; ++width) {
    assert(lie_qwen_q2_mtp_12k_default(width, 262273, 2048, false) == (width == 1));
    assert(!lie_qwen_q2_mtp_12k_default(width, 262273, 2048, true));
    assert(!lie_qwen_q2_mtp_12k_default(width, 262272, 2048, false));
    assert(!lie_qwen_q2_mtp_12k_default(width, 262274, 2048, false));
    assert(!lie_qwen_q2_mtp_12k_default(width, 262273, 4096, false));
    assert(!lie_qwen_q2_mtp_12k_default(width, 262273, 1024, false));
    bool selected = lie_qwen_q2_mtp_c8_default(width, 16384, 2048, false);
    assert(selected == (width == 8));
    assert(lie_kernel_variant_enabled(selected, NULL) == selected);
    assert(!lie_kernel_variant_enabled(selected, "0"));
    assert(!lie_qwen_q2_mtp_c8_default(width, 16384, 2048, true));
    assert(!lie_qwen_q2_mtp_c8_default(width, 262273, 2048, false));
    assert(!lie_qwen_q2_mtp_c8_default(width, 16384, 1024, false));
    assert(!lie_qwen_q2_mtp_c8_default(width, 16384, 4096, false));
  }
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
  const lie_qwen_hc_moe_next_buffer prior_row = {
      (void *)(uintptr_t)0x10000000000ull, 2048u * 2560u * sizeof(float)};
  const lie_qwen_hc_moe_next_buffer prior_weights = {
      (void *)(uintptr_t)0x20000000000ull, 2048u * 4u * sizeof(float)};
  assert(lie_qwen_hc_moe_half_resume_plan(&b, prior_row, prior_weights));
  lie_qwen_hc_moe_next_buffer short_row = prior_row;
  --short_row.bytes;
  assert(!lie_qwen_hc_moe_half_resume_plan(&b, short_row, prior_weights));
  lie_qwen_hc_moe_next_buffer intersect = prior_weights;
  for (unsigned i = 0; i < LIE_QWEN_HMN_BUFFERS; ++i) {
    intersect.data = b.buffer[i].data;
    assert(!lie_qwen_hc_moe_half_resume_plan(&b, prior_row, intersect));
  }
  intersect.data = prior_row.data;
  assert(!lie_qwen_hc_moe_half_resume_plan(&b, prior_row, intersect));
  intersect.data = (void *)(UINTPTR_MAX & ~(uintptr_t)15);
  assert(!lie_qwen_hc_moe_half_resume_plan(&b, prior_row, intersect));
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
  puts("HC model context/shape and borrowed-binding isolation pass; no GPU work");
}
