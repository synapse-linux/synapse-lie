// SPDX-License-Identifier: MIT
#ifndef LIE_QWEN_TOKEN_OPS_RECORDER_HPP
#define LIE_QWEN_TOKEN_OPS_RECORDER_HPP
#include "lie/gpu_selection.h"
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <type_traits>
#include <bit>
#include <stdexcept>
namespace lie::token_ops_reference {
using hipStream_t=void*;
struct __half {uint16_t bits;};
struct float4 {float x,y,z,w;};
using GreedyPenaltyRows = lie_gpu_greedy_penalty_rows;
using PenaltyArgmaxCandidate = lie_gpu_penalty_argmax_candidate;
enum class WeightType:uint32_t {kF32=0,kF16=1,kQ8_0=8,kBF16=30};
struct ArgmaxCandidate {float value;int32_t index;};
struct dim3 {uint32_t x,y,z;dim3(uint32_t a=1,uint32_t b=1,uint32_t c=1):x(a),y(b),z(c){}};
struct Tag {const char* name;uint32_t variant;};
inline constexpr Tag EmbedKernel{"EmbedKernel",0},RmsNormKernel{"RmsNormKernel",0},MoeEpilogueKernel{"MoeEpilogueKernel",0},ExpertCountsKernel{"ExpertCountsKernel",0},MtpHiddenKernel{"MtpHiddenKernel",0},MtpAddEmbeddingKernel{"MtpAddEmbeddingKernel",0},ArgmaxPartialKernel{"ArgmaxPartialKernel",0},ArgmaxFinishKernel{"ArgmaxFinishKernel",0},GatherArgmaxCandidatesKernel{"GatherArgmaxCandidatesKernel",0};
inline constexpr Tag MtpHiddenVec4Kernel{"MtpHiddenVec4Kernel",0}, MtpAddEmbeddingVec4Kernel{"MtpAddEmbeddingVec4Kernel",0}, PenaltyArgmaxPartialKernel{"PenaltyArgmaxPartialKernel",0}, PenaltyArgmaxFinishKernel{"PenaltyArgmaxFinishKernel",0};
template<unsigned Max>inline constexpr Tag RouterTopKKernel{"RouterTopKKernel",Max};
template<class T>inline constexpr Tag MoeEpilogueVec4Kernel{"MoeEpilogueVec4Kernel",std::is_same_v<T,__half>?1u:0u};
template<unsigned Keep>inline constexpr Tag MtpCandidateTileKernel{"MtpCandidateTileKernel",Keep};
constexpr unsigned kThreads=256,kArgmaxParts=64,kMtpCandidateTile=1024,kMtpCandidates=64;
inline unsigned Blocks(std::size_t count){return static_cast<unsigned>((count+255)/256);}
struct Launch{Tag tag;dim3 grid,block;std::vector<uintptr_t> args;};
struct Memset{uintptr_t pointer;int value;size_t bytes;};
inline std::vector<Launch> launches;
inline std::vector<Memset> memsets;
inline unsigned queries=0;
inline int hipGetLastError(){++queries;return 0;}
inline int hipMemsetAsync(void* p,int v,size_t n,void*){memsets.push_back({reinterpret_cast<uintptr_t>(p),v,n});return 0;}
template<class T>uintptr_t arg(T v){if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(v);else if constexpr(std::is_null_pointer_v<T>)return 0;else if constexpr(std::is_same_v<T,float>)return std::bit_cast<uint32_t>(v);else return static_cast<uintptr_t>(v);}
template<class T>void append(std::vector<uintptr_t>& out,T value){out.push_back(arg(value));}
inline void append(std::vector<uintptr_t>& out,GreedyPenaltyRows value){
 out.push_back(reinterpret_cast<uintptr_t>(value.penalties));
 for(auto offset:value.offsets)out.push_back(offset);
}
template<class... Args>void record(Tag tag,dim3 grid,dim3 block,Args... args){
 Launch launch{tag,grid,block,{}};(append(launch.args,args),...);launches.push_back(launch);
}
inline void reset(){launches.clear();memsets.clear();queries=0;}
}
#endif
