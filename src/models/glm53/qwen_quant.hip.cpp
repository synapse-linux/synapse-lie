/* SPDX-License-Identifier: MIT */
/* Exact selected Qwen numerical bodies. Provenance and hashes are in
 * config/glm53-qwen-quant-port.json; no Gufo executor or allocator is linked. */
#include "qwen_quant_internal.h"
#include "qfn_mmq_prelude.h"
namespace glm53_qwen {
#include "mmvq.hpp"
#include "vecdotq.hpp"
#define HIP_QUANTIZE_BLOCK_SIZE 256
#include "quantizer.inc"
#undef HIP_QUANTIZE_BLOCK_SIZE
#include "vector.inc"
#include "down_rows4.inc"
}
extern "C" int lie_glm53_qwen_pack_launch(void *stream,const float *x,
    void *packed,uint32_t columns) {
    if(!stream || !x || !packed || !columns || columns>16384 || columns%256)
        return static_cast<int>(hipErrorInvalidValue);
    /* One contiguous token: all strides match its actual width, no padding
     * tokens or host activation quantization. Same original Q8_1 kernel. */
    hipLaunchKernelGGL(glm53_qwen::quantize_q8_1,dim3((columns+255)/256),dim3(256),
        0,static_cast<hipStream_t>(stream),x,packed,columns,columns,columns,
        columns,columns,1,glm53_qwen::init_fastdiv_values(1));
    return static_cast<int>(hipGetLastError());
}
template<glm53_qwen::ggml_type type> static void project(hipStream_t stream,
    const void *weights,const void *packed,const int32_t *ids,float *out,
    uint32_t columns,uint32_t rows,uint32_t row_group) {
    constexpr unsigned qk=glm53_qwen::ggml_hip_type_traits<type>::qk;
    if(row_group==4) {
        hipLaunchKernelGGL((glm53_qwen::Q2DownRowsKernel<type,4>),
            dim3((rows+3)/4),dim3(32),0,stream,weights,packed,ids,out,
            columns,rows,columns/qk,columns/32,rows,rows*(columns/qk),rows,
            1,1,nullptr);
    } else {
        hipLaunchKernelGGL((glm53_qwen::mul_mat_vec_q_moe<type,1>),
            dim3(rows),dim3(32),0,stream,weights,packed,ids,out,
            columns,rows,columns/qk,columns/32,rows,rows*(columns/qk),rows,
            1,1,nullptr);
    }
}
extern "C" int lie_glm53_qwen_project_launch(void *stream,const void *weights,
    const void *packed,const int32_t *ids,float *out,uint32_t type,
    uint32_t columns,uint32_t rows,uint32_t row_group) {
    if(!stream || !weights || !packed || !ids || !out || !columns ||
       columns>16384 || columns%256 || !rows || rows>154880 ||
       (row_group!=1 && row_group!=4))return static_cast<int>(hipErrorInvalidValue);
    switch(type) {
    case 8:project<glm53_qwen::GGML_TYPE_Q8_0>(static_cast<hipStream_t>(stream),weights,packed,ids,out,columns,rows,row_group);break;
    case 10:project<glm53_qwen::GGML_TYPE_Q2_K>(static_cast<hipStream_t>(stream),weights,packed,ids,out,columns,rows,row_group);break;
    case 12:project<glm53_qwen::GGML_TYPE_Q4_K>(static_cast<hipStream_t>(stream),weights,packed,ids,out,columns,rows,row_group);break;
    case 16:project<glm53_qwen::GGML_TYPE_IQ2_XXS>(static_cast<hipStream_t>(stream),weights,packed,ids,out,columns,rows,row_group);break;
    default:return static_cast<int>(hipErrorInvalidValue);
    }
    return static_cast<int>(hipGetLastError());
}
