/* SPDX-License-Identifier: MIT */
/* Exact selected Qwen numerical bodies. Provenance and hashes are in
 * config/glm53-qwen-quant-port.json; no Gufo executor or allocator is linked. */
#include "qwen_quant_internal.h"
#include "packed_dot.hpp"
#include "quantized_dot.hpp"
#include "quantized_formats.hpp"
#include "quantized_codebooks.hpp"
#include "qfn_mmq_prelude.h"
namespace glm53_qwen {
#include "quantized-formats-compat.hpp"
#include "mmvq.hpp"
#include "vecdotq.hpp"
#define HIP_QUANTIZE_BLOCK_SIZE 256
#include "quantizer.inc"
#undef HIP_QUANTIZE_BLOCK_SIZE
#include "vector.inc"
#include "down_rows4.inc"
#include "q8_decode_pipeline.hip.inc"
}
extern "C" int lie_glm53_qwen_q8_pipeline_launch(void *stream,
    const void *weights,const void *packed,float *out,uint32_t columns,
    uint32_t rows) {
    if(!stream || !weights || !packed || !out || !rows || rows>154880)
        return static_cast<int>(hipErrorInvalidValue);
#if LIE_GLM53_Q8_DECODE_ROWS2
    if(columns==4096) {
        hipLaunchKernelGGL((glm53_qwen::q8_decode_pipeline_rows2<4096>),
            dim3((rows+1)/2),dim3(32),0,static_cast<hipStream_t>(stream),
            static_cast<const glm53_qwen::block_q8_0 *>(weights),
            static_cast<const glm53_qwen::block_q8_1 *>(packed),out,rows);
        return static_cast<int>(hipGetLastError());
    }
#endif
#if LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS
    if(columns==4096) {
        hipLaunchKernelGGL((glm53_qwen::q8_decode_pipeline_triple<4096>),
            dim3(rows),dim3(32),0,static_cast<hipStream_t>(stream),
            static_cast<const glm53_qwen::block_q8_0 *>(weights),
            static_cast<const glm53_qwen::block_q8_1 *>(packed),out,rows);
        return static_cast<int>(hipGetLastError());
    }
#endif
#if LIE_GLM53_Q8_DECODE_TRIPLE_LONG
    if(columns==8192 || columns==16384) {
        if(columns==8192)
            hipLaunchKernelGGL((glm53_qwen::q8_decode_pipeline_triple<8192>),
                dim3(rows),dim3(32),0,static_cast<hipStream_t>(stream),
                static_cast<const glm53_qwen::block_q8_0 *>(weights),
                static_cast<const glm53_qwen::block_q8_1 *>(packed),out,rows);
        else hipLaunchKernelGGL((glm53_qwen::q8_decode_pipeline_triple<16384>),
                dim3(rows),dim3(32),0,static_cast<hipStream_t>(stream),
                static_cast<const glm53_qwen::block_q8_0 *>(weights),
                static_cast<const glm53_qwen::block_q8_1 *>(packed),out,rows);
        return static_cast<int>(hipGetLastError());
    }
#endif
#define Q8_PIPE(K) case K: hipLaunchKernelGGL((glm53_qwen::q8_decode_pipeline<K>), \
    dim3(rows),dim3(32),0,static_cast<hipStream_t>(stream), \
    static_cast<const glm53_qwen::block_q8_0 *>(weights), \
    static_cast<const glm53_qwen::block_q8_1 *>(packed),out,rows);break
    switch(columns) {
    Q8_PIPE(2048);Q8_PIPE(4096);Q8_PIPE(8192);Q8_PIPE(16384);
    default:return static_cast<int>(hipErrorInvalidValue);
    }
#undef Q8_PIPE
    return static_cast<int>(hipGetLastError());
}
extern "C" int lie_glm53_qwen_pack_decode_down_launch(void *stream,
    const float *x,void *packed) {
    if(!stream || !x || !packed)return static_cast<int>(hipErrorInvalidValue);
    hipLaunchKernelGGL(glm53_qwen::quantize_q8_1,dim3(8,8),dim3(256),0,
        static_cast<hipStream_t>(stream),x,packed,2048,2048,16384,16384,
        2048,8,glm53_qwen::init_fastdiv_values(1));
    return static_cast<int>(hipGetLastError());
}
extern "C" int lie_glm53_qwen_decode_experts_launch(void *stream,
    const void *weights,const void *packed,const int32_t *ids,float *out,int down) {
    if(!stream || !weights || !packed || !ids || !out || (down!=0 && down!=1))
        return static_cast<int>(hipErrorInvalidValue);
    if(down) {
        /* Slots are distinct input columns here, with one expert ID per column.
         * The original four-output-row body is decode-only. */
        hipLaunchKernelGGL((glm53_qwen::Q2DownRowsKernel<glm53_qwen::GGML_TYPE_Q2_K,4>),
            dim3(1024,1,8),dim3(32),0,static_cast<hipStream_t>(stream),
            weights,packed,ids,out,2048,4096,8,64,4096,32768,4096,8,1,nullptr);
    } else {
        /* All eight expert channels consume the same single packed input. */
        hipLaunchKernelGGL((glm53_qwen::mul_mat_vec_q_moe<glm53_qwen::GGML_TYPE_IQ2_XXS,1>),
            dim3(2048,8),dim3(32),0,static_cast<hipStream_t>(stream),
            weights,packed,ids,out,4096,2048,16,128,2048,32768,2048,1,8,nullptr);
    }
    return static_cast<int>(hipGetLastError());
}
extern "C" int lie_glm53_qwen_pack_launch(void *stream,const float *x,
    void *packed,uint32_t columns) {
    if(!stream || !x || !packed || !columns || columns>16384 ||
       (columns%256 && columns!=128))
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
       columns>16384 || (columns%256 && (type!=8 || columns!=128)) ||
       !rows || rows>154880 ||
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
extern "C" int lie_glm53_qwen_pack_decode_heads_launch(void *stream,
    const float *x,void *packed,uint32_t columns) {
    if(!stream || !x || !packed || (columns!=256 && columns!=512))
        return static_cast<int>(hipErrorInvalidValue);
    /*64 contiguous head rows. Unlike MMQ, this original vector quantizer
     * needs no K256 padding: each row is an exact multiple of its256 lanes. */
    hipLaunchKernelGGL(glm53_qwen::quantize_q8_1,dim3(columns/256,64),dim3(256),
        0,static_cast<hipStream_t>(stream),x,packed,columns,columns,64*columns,
        64*columns,columns,64,glm53_qwen::init_fastdiv_values(1));
    return static_cast<int>(hipGetLastError());
}
extern "C" int lie_glm53_qwen_decode_heads_launch(void *stream,
    const void *weights,const void *packed,const int32_t *head_ids,float *out,
    uint32_t columns,uint32_t rows) {
    if(!stream || !weights || !packed || !head_ids || !out ||
       !((columns==256 && rows==512) || (columns==512 && rows==256)))
        return static_cast<int>(hipErrorInvalidValue);
    /* Head=h is input column h and weight bank h. One output channel has64
     * columns; grid.z maps them without transposing [head,K/M] or changing
     * the already-selected original Q8 vector body/reduction. */
    hipLaunchKernelGGL((glm53_qwen::mul_mat_vec_q_moe<glm53_qwen::GGML_TYPE_Q8_0,1>),
        dim3(rows,1,64),dim3(32),0,static_cast<hipStream_t>(stream),
        weights,packed,head_ids,out,columns,rows,columns/32,columns/32,rows,
        rows*(columns/32),64*rows,64,1,nullptr);
    return static_cast<int>(hipGetLastError());
}
