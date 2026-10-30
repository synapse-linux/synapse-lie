// SPDX-License-Identifier: MIT
#include "q8-ar-weight-loads.hpp"
#include "q8-ar-weight-address.h"
#include "q8-ar-weight-raw-probe.h"
namespace {
__launch_bounds__(64,1) __global__
void Q8ArWeightRaw(const void *base,lie_q8_ar_raw_packet *out,uint32_t m) {
  using namespace lie::qwen_hip::vector;
  const auto resource=Q8ArWeightResource(base);
  const uint32_t row=blockIdx.x<1024?blockIdx.x:m-1;
  const uint32_t lane=threadIdx.x%32,wave=threadIdx.x/32;
  for(uint32_t j=0;j<5;++j) {
    const uint32_t offset=lie_q8_ar_weight_block_offset(row,lane,wave,j);
    const uint2 codes=Q8ArWeightCodes(resource,offset+2+4*(2*(lane%4)));
    out[(blockIdx.x*64+threadIdx.x)*5+j]={offset,Q8ArWeightScale(resource,offset),codes.x,codes.y};
  }
}
}
extern "C" int lie_qualify_q8_ar_weight_raw(const lie_q8_compact_scales_binding *b,
    const lie_qwen_dense_request *r,size_t packets,void *queue) {
  lie_qwen_vector_plan plan{};
  if(!lie_q8_compact_scales_bind(b,r,&plan)||packets!=LIE_Q8_AR_RAW_PACKETS||
      b->output_bytes!=packets*sizeof(lie_q8_ar_raw_packet))return -1;
  hipLaunchKernelGGL(Q8ArWeightRaw,dim3(LIE_Q8_AR_RAW_ROWS),dim3(64),0,
      static_cast<hipStream_t>(queue),b->weights,
      reinterpret_cast<lie_q8_ar_raw_packet *>(b->output),r->m);
  return hipGetLastError()==hipSuccess?0:-3;
}
