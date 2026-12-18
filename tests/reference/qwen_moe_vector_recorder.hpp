// SPDX-License-Identifier: MIT
#ifndef LIE_QWEN_MOE_VECTOR_RECORDER_HPP
#define LIE_QWEN_MOE_VECTOR_RECORDER_HPP
#include "lie/qwen_moe_vector.h"
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <algorithm>
#include <type_traits>
#include <stdexcept>
namespace lie::moe_vector_reference {
using hipStream_t=void*;
struct alignas(4) block_q8_1{unsigned char bytes[36];};
enum class QuantType:uint32_t{Q5_1=7,Q8_0=8,Q2_K=10,Q4_K=12,Q5_K=13,IQ2_XXS=16,MXFP4=39};
using ggml_type=QuantType;
inline constexpr auto GGML_TYPE_Q5_1=QuantType::Q5_1,GGML_TYPE_Q8_0=QuantType::Q8_0,GGML_TYPE_Q2_K=QuantType::Q2_K,GGML_TYPE_Q4_K=QuantType::Q4_K,GGML_TYPE_Q5_K=QuantType::Q5_K,GGML_TYPE_IQ2_XXS=QuantType::IQ2_XXS;
constexpr int MMVQ_MAX_BATCH_SIZE=8,MMVQ_MAX_ROUTED_BATCH=64;
inline int ggml_blck_size(QuantType t){return t==QuantType::Q5_1||t==QuantType::Q8_0||t==QuantType::MXFP4?32:256;}
inline int mmvq_moe_max_batch(QuantType t){return t==QuantType::Q4_K||t==QuantType::Q5_K?4:8;}
struct MoeBatchGroup{int expert,anchor,token[8];uint32_t slots[8];};
struct dim3{uint32_t x,y,z;dim3(uint32_t a=1,uint32_t b=1,uint32_t c=1):x(a),y(b),z(c){}};
struct Tag{const char* name;uint32_t type,rows,tokens;bool gated,single;};
template<QuantType T,int Rows,bool Gated=false>inline constexpr Tag mul_mat_vec_q_moe{"mul_mat_vec_q_moe",uint32_t(T),Rows,0,Gated,false};
inline constexpr Tag Mxfp4Plane128MoeVec{"Mxfp4Plane128MoeVec",39,4,0,false,false};
template<QuantType T,int Tokens,bool Single=false,bool Ordered=false>
inline constexpr Tag mul_mat_vec_moe_grouped{"mul_mat_vec_moe_grouped",uint32_t(T),2,Tokens,true,Single};
template<int Tokens>inline constexpr Tag mul_mat_vec_iq2_fragment_grouped{"mul_mat_vec_iq2_fragment_grouped",16,2,Tokens,true,false};
template<QuantType T,int Rows,bool Gated=false>inline constexpr Tag Q2DownRowsKernel{"Q2DownRowsKernel",uint32_t(T),Rows,0,Gated,false};
template<bool Single, bool All=false>inline constexpr Tag mul_mat_vec_moe_batch{
    All ? "mul_mat_vec_moe_batch_all" : "mul_mat_vec_moe_batch",12,2,8,true,Single};
inline constexpr Tag group_moe_slots{"group_moe_slots",0,0,0,false,false},group_moe_batch{"group_moe_batch",0,0,0,false,false};
struct Launch{Tag tag;dim3 grid,block;std::vector<uintptr_t> args;};
inline std::vector<Launch> launches;
template<class T>uintptr_t arg(T v){if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(v);else if constexpr(std::is_null_pointer_v<T>)return 0;else return static_cast<uintptr_t>(v);}
template<class... Args>void record(Tag tag,dim3 grid,dim3 block,Args... args){
    std::vector<uintptr_t> values{arg(args)...};
    if((std::string(tag.name)=="mul_mat_vec_q_moe"||std::string(tag.name)=="Q2DownRowsKernel")&&values.size()==13)values.push_back(0);
    launches.push_back({tag,grid,block,values});
}
}
#endif
