// SPDX-License-Identifier: MIT
// Lossless local Q8_0 panel adapter; no arithmetic or model conversion.
#include "lie/hip_qwen_ssm_operand.h"
#include <hip/hip_runtime.h>
namespace lie::qwen_hip::ssm_panel {
__launch_bounds__(256) static __global__ void PackQ8Panel8Kernel(
    const unsigned char* __restrict__ source,
    unsigned char* __restrict__ mirror,uint32_t blocks) {
  const uint32_t b=blockIdx.x*blockDim.x+threadIdx.x;
  if(b>=blocks)return;
  unsigned char* panel=mirror+size_t(b/8)*272;
  // Bit copy all scale encodings, including signed zero/subnormal/NaN.
  __builtin_memcpy(panel+2*(b%8),source+size_t(b)*34,2);
#pragma unroll
  for(unsigned word=0;word<8;++word)
    __builtin_memcpy(panel+16+32*(b%8)+4*word,
      source+size_t(b)*34+2+4*word,4);
}
}
extern "C" int lie_hip_qwen_ssm_panel_pack(const void* source,size_t source_bytes,
    void* mirror,size_t mirror_bytes,const lie_qwen_ssm_panel_plan* p,
    void* stream) {
  if(!lie_qwen_ssm_panel_pack_valid(source,source_bytes,mirror,mirror_bytes,p))
    return -1;
  hipLaunchKernelGGL(lie::qwen_hip::ssm_panel::PackQ8Panel8Kernel,
    dim3(p->pack_grid),dim3(256),0,static_cast<hipStream_t>(stream),
    static_cast<const unsigned char*>(source),static_cast<unsigned char*>(mirror),p->blocks);
  return hipGetLastError()==hipSuccess?0:-3;
}
