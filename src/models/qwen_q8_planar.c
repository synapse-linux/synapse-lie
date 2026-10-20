/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_planar.h"
#include <limits.h>
bool lie_qwen_q8_planar_plan_make(size_t m,size_t k,size_t budget,
    lie_qwen_q8_planar_plan *out) {
    if(!out||!m||!k||m>INT_MAX||k>INT_MAX||k%32)return false;
    const size_t row_blocks=k/32;
    /* Numerical word indexing remains signed32; also bound every byte span. */
    if(m>(size_t)INT_MAX/8/row_blocks||m>SIZE_MAX/34/row_blocks)return false;
    const size_t blocks=m*row_blocks,bytes=blocks*34;
    if(bytes>budget)return false;
    lie_qwen_q8_planar_plan p={.abi_version=1,.m=(uint32_t)m,.k=(uint32_t)k,
      .blocks=(uint32_t)blocks,.pack_grid=(uint32_t)((blocks+255)/256),
      .vector_grid=(uint32_t)m,.input_stride=(uint32_t)(((k+511)/512)*16),
      .source_bytes=bytes,.codes_bytes=blocks*32,.scales_offset=blocks*32,
      .scales_bytes=blocks*2,.mirror_bytes=bytes};
    *out=p;return true;
}
bool lie_qwen_q8_planar_plan_valid(const lie_qwen_q8_planar_plan *p) {
    lie_qwen_q8_planar_plan expected;
    if(!p||!lie_qwen_q8_planar_plan_make(p->m,p->k,SIZE_MAX,&expected))return false;
    return p->abi_version==expected.abi_version&&p->m==expected.m&&p->k==expected.k&&
      p->blocks==expected.blocks&&p->pack_grid==expected.pack_grid&&
      p->vector_grid==expected.vector_grid&&p->input_stride==expected.input_stride&&
      p->source_bytes==expected.source_bytes&&p->codes_bytes==expected.codes_bytes&&
      p->scales_offset==expected.scales_offset&&p->scales_bytes==expected.scales_bytes&&
      p->mirror_bytes==expected.mirror_bytes;
}
bool lie_qwen_q8_planar_vocabulary_eligible(const lie_qwen_dense_request *r,
    const lie_qwen_q8_planar_plan *p) {
    return r&&p&&!r->prefill&&r->rows==1&&r->storage_type==LIE_GGUF_Q8_0&&
      r->m==248320&&r->k==2560&&r->m==p->m&&r->k==p->k&&
      lie_qwen_q8_planar_plan_valid(p);
}
