/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_weight_address.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint16_t scale; uint16_t codes[32]; } original_iq2_block;
_Static_assert(sizeof(original_iq2_block)==66,"Original IQ2 block size");
_Static_assert(offsetof(original_iq2_block,codes)==2,"Original code offset");

static uint64_t refusals;
static void refuse(uint32_t f,uint32_t t,uint32_t k) {
  const lie_iq2_weight_offsets saved={UINT32_C(0xaabbccdd),UINT32_C(0x12345678)};
  lie_iq2_weight_offsets out=saved;
  assert(!lie_iq2_weight_offsets_make(f,t,k,&out));
  assert(out.scale==saved.scale && out.codes==saved.codes);++refusals;
}
int main(void) {
  uint8_t *coverage=calloc(LIE_IQ2_WEIGHT_EXPERT_BYTES,1);assert(coverage);
  uint64_t checks=0,absolute_checks=0;
  const uint32_t experts[]={0,1,2,255,65535};
  for(uint32_t feature=0;feature<640;feature+=128)
    for(uint32_t tid=0;tid<256;++tid)
      for(uint32_t stage=0;stage<80;stage+=2) {
        lie_iq2_weight_offsets out;
        assert(lie_iq2_weight_offsets_make(feature,tid,stage,&out));
        const uint64_t logical_row=(uint64_t)feature+tid/2;
        const uint64_t group=(uint64_t)stage+tid%2;
        const uint64_t block=logical_row*(2560/256)+group/8;
        const uint64_t scale=block*sizeof(original_iq2_block);
        const uint64_t code=scale+offsetof(original_iq2_block,codes)+group%8*8;
        const uint32_t row=lie_iq2_weight_row_offset(feature,tid);
        assert(lie_iq2_weight_scale_offset(row,(uint32_t)group)==out.scale);
        assert(lie_iq2_weight_code_offset(out.scale,(uint32_t)group)==out.codes);
        assert(out.scale==scale && out.codes==code);
        assert(out.scale%2==0 && out.codes%2==0);
        assert((uint64_t)out.scale+2<=LIE_IQ2_WEIGHT_EXPERT_BYTES);
        assert((uint64_t)out.codes+8<=LIE_IQ2_WEIGHT_EXPERT_BYTES);
        for(uint32_t b=0;b<2;++b)++coverage[out.scale+b];
        for(uint32_t b=0;b<8;++b)++coverage[out.codes+b];
        for(size_t e=0;e<sizeof(experts)/sizeof(experts[0]);++e)
          for(uint32_t phase=0;phase<8;++phase) {
            const uint64_t base=UINT64_C(0x100000000)+phase*2;
            const uint64_t expert_base=base+(uint64_t)experts[e]*640*660;
            const uint64_t native=(uint64_t)experts[e]*640*660+base+scale;
            assert(native==expert_base+out.scale);
            assert(native+offsetof(original_iq2_block,codes)+group%8*8==expert_base+out.codes);
            ++absolute_checks;
          }
        ++checks;
      }
  uint64_t code_bytes=0,scale_bytes=0;
  for(uint32_t i=0;i<LIE_IQ2_WEIGHT_EXPERT_BYTES;++i) {
    assert(coverage[i]==1 || coverage[i]==8);
    if(coverage[i]==1)++code_bytes;else++scale_bytes;
  }
  assert(code_bytes==409600 && scale_bytes==12800 && checks==51200);
  assert(absolute_checks==2048000);free(coverage);
  assert(!lie_iq2_weight_offsets_make(0,0,0,NULL));++refusals;
  for(uint32_t f=0;f<640;++f)if(f%128)refuse(f,0,0);
  refuse(640,0,0);refuse(UINT32_MAX,0,0);
  refuse(0,256,0);refuse(0,UINT32_MAX,0);
  for(uint32_t k=1;k<80;k+=2)refuse(0,0,k);
  refuse(0,0,80);refuse(0,0,UINT32_MAX);
  printf("{\"GPU_used\":false,\"original_block_bytes\":66,\"coordinates\":%" PRIu64
    ",\"absolute_addresses\":%" PRIu64 ",\"unchanged_output_refusals\":%" PRIu64
    ",\"code_bytes\":%" PRIu64 ",\"scale_bytes\":%" PRIu64 "}\n",
    checks,absolute_checks,refusals,code_bytes,scale_bytes);
  return 0;
}
