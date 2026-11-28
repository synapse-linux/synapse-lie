// SPDX-License-Identifier: MIT
#ifndef LIE_QWEN_ROUTED_RECORDER_HPP
#define LIE_QWEN_ROUTED_RECORDER_HPP
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <type_traits>
namespace lie::routed_reference {
using hipStream_t=void*;
struct __half {std::uint16_t value;};
enum class WeightType:std::uint32_t {kQ5_1=7,kQ8_0=8,kQ2_K=10,kQ4_K=12,kQ5_K=13,kIQ2_XXS=16,kMXFP4=39};
struct dim3 {uint32_t x,y,z;dim3(uint32_t a=1,uint32_t b=1,uint32_t c=1):x(a),y(b),z(c){}};
struct KernelTag {const char* kernel;uint32_t type,bm,bn,bk;bool pair,packed,scaled;bool row_scale=false; uint32_t output_stripe=0;};
inline constexpr KernelTag RoutedQ2WaveStageKernel{"RoutedQ2WaveStageKernel",10,128,48,2,false,false,true};
template<int BN>
inline constexpr KernelTag RoutedPairF16Kernel{"RoutedPairF16Kernel",12,64,BN,2,true,false,false};
inline constexpr KernelTag RoutedPairMixedWidthKernel{
    "RoutedPairMixedWidthKernel",12,64,128,2,true,false,false};
inline constexpr KernelTag RoutedPairDsHalfWaveKernel{
    "RoutedPairDsHalfWaveKernel",12,64,128,2,true,false,false};
inline constexpr KernelTag RoutedPairSmallTailMixedWidthKernel{
    "RoutedPairSmallTailMixedWidthKernel",12,64,128,2,true,false,false};
template<WeightType T,int BN=128,bool RowScale=false>
inline constexpr KernelTag RoutedDownF16Kernel{
    "RoutedDownF16Kernel",uint32_t(T),128,BN,2,false,false,false,RowScale};
template<WeightType T, int BN, bool RowScale, uint32_t OutputStripe=32>
inline constexpr KernelTag RoutedDownWmmaZeroKernel{
    "RoutedDownWmmaZeroKernel",uint32_t(T),128,BN,2,false,false,false,RowScale,OutputStripe};
template<WeightType T, int BN, bool RowScale, uint32_t OutputStripe=32>
inline constexpr KernelTag RoutedDownPadAliasKernel{
    "RoutedDownPadAliasKernel",uint32_t(T),128,BN,2,false,false,false,RowScale,OutputStripe};
template<WeightType T,int BN,bool RowScale>
inline constexpr KernelTag RoutedDownLdsOnlyKernel{
    "RoutedDownLdsOnlyKernel",uint32_t(T),128,BN,2,false,false,false,RowScale};
template<int BN, bool Alias, bool Typed = false>
inline constexpr KernelTag RoutedDownPlane128Kernel{
    "RoutedDownPlane128Kernel",uint32_t(WeightType::kMXFP4),128,BN,2,Alias,false,Typed,true};
inline constexpr KernelTag Mxfp4Plane128Pack{
    "Mxfp4Plane128Pack",uint32_t(WeightType::kMXFP4),0,0,0,false,false,false};
inline constexpr KernelTag RoutedDownMxfp4Bn64Bm256{
    "RoutedDownMxfp4Bn64Bm256",uint32_t(WeightType::kMXFP4),256,64,2,false,false,false,true};
inline constexpr KernelTag BuildLastQ4Route{"BuildLastQ4Route",0,0,0,0,false,false,false};
inline constexpr KernelTag SelectLastQ4RouteTiles{"SelectLastQ4RouteTiles",0,0,0,0,false,false,false};
template<WeightType T,int BM,int BN,int BK,bool Pair=false,bool Packed=false,bool Scaled=false>
inline constexpr KernelTag RoutedF16GEMMKernel{"RoutedF16GEMMKernel",uint32_t(T),BM,BN,BK,Pair,Packed,Scaled};
template<WeightType T,int BM,int BN,int BK,bool Pair=false,bool Packed=false,bool Scaled=false>
inline constexpr KernelTag RoutedIq2FixedBoundsKernel{"RoutedIq2FixedBoundsKernel",uint32_t(T),BM,BN,BK,Pair,Packed,Scaled};
template<WeightType T,int BM,int BN,int BK,bool Pair=false,bool Packed=false,bool Scaled=false,bool Banks=false>
inline constexpr KernelTag RoutedQ2HalfStorageKernel{Banks ? "RoutedQ2BankedStorageKernel" : "RoutedQ2HalfStorageKernel",uint32_t(T),BM,BN,BK,Pair,Packed,Scaled};
inline constexpr KernelTag RoutedPadBoundsKernel{"RoutedPadBoundsKernel",0,0,0,0,false,false,false};
inline constexpr KernelTag RoutedScatterKernel{"RoutedScatterKernel",0,0,0,0,false,false,false};
inline constexpr KernelTag PackQ2ScaledWaveRowsKernel{"PackQ2ScaledWaveRowsKernel",0,0,0,0,false,false,false};
struct Launch {std::string kernel;KernelTag tag;dim3 grid,block;std::vector<std::uintptr_t> args;};
inline std::vector<Launch> launches;
inline unsigned last_error_queries=0;
inline std::vector<std::size_t> memset_bytes;
inline int hipGetLastError(){++last_error_queries;return 0;}
constexpr int hipSuccess=0;
inline int hipMemsetAsync(void*,int,std::size_t bytes,void*){memset_bytes.push_back(bytes);return 0;}
constexpr unsigned kThreads=256,kRoutedTileTokens=16;
inline unsigned Blocks(std::size_t n){return static_cast<unsigned>((n+255)/256);}
template<class T>std::uintptr_t arg(T v){if constexpr(std::is_pointer_v<T>)return reinterpret_cast<std::uintptr_t>(v);else if constexpr(std::is_null_pointer_v<T>)return 0;else return static_cast<std::uintptr_t>(v);}
template<class... Args>void record(KernelTag tag,dim3 grid,dim3 block,Args... args){launches.push_back({tag.kernel,tag,grid,block,{arg(args)...}});}
}
#endif
