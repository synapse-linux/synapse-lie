// SPDX-License-Identifier: MIT
// Gufo f783fedb CodesToHalves; exact existing Q8/F16 SSM operand preparation.
// Provenance: third_party/gufo/qwen-ssm-operand.json.
#include "lie/hip_qwen_ssm_operand.h"
#include "f16_math.hpp"
namespace lie::qwen_hip::ssm_operand {
__launch_bounds__(256) static __global__ void PrepareSsmOperandKernel(
    const unsigned char *__restrict__ source,uint4 *__restrict__ operand,
    uint32_t blocks) {
    const uint32_t b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=blocks)return;
    const auto *block=source+size_t(b)*34;
    uint16_t scale;__builtin_memcpy(&scale,block,2);
    const __half2 scale2=__half2half2(__builtin_bit_cast(__half,scale));
    const __half2 magic=__floats2half2_rn(-1152.0f,-1152.0f);
    const __half2 zero2=__floats2half2_rn(0.0f,0.0f);
    __half2 h[16];
#pragma unroll
    for(int word=0;word<8;++word){
        uint32_t codes;__builtin_memcpy(&codes,block+2+word*4,4);
        f16_math::CodesToHalves(codes^0x80808080u,magic,scale2,zero2,
          h[2*word],h[2*word+1]);
    }
#pragma unroll
    for(int c=0;c<4;++c){
        uint4 v;__builtin_memcpy(&v,&h[4*c],16);operand[size_t(b)*4+c]=v;
    }
}
}
extern "C" int lie_hip_qwen_ssm_operand_pack(const void *source,size_t source_bytes,
    void *operand,size_t operand_bytes,const lie_qwen_ssm_operand_plan *p,void *queue) {
    if(!lie_qwen_ssm_operand_pack_valid(source,source_bytes,operand,operand_bytes,p))return -1;
    lie::qwen_hip::ssm_operand::PrepareSsmOperandKernel<<<p->pack_grid,256,0,
      static_cast<hipStream_t>(queue)>>>(static_cast<const unsigned char *>(source),
      static_cast<uint4 *>(operand),p->blocks);
    return hipGetLastError()==hipSuccess?0:-3;
}
