// SPDX-License-Identifier: MIT
// Actual shared normal/private enqueue; CPU recorder, no model/GPU execution.
#include "lie/qwen_indexer_reuse.h"
#include "lie/kernel_plan.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
struct __half{};
using hipStream_t=void*;
struct dim3{unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
enum {IndexerQueryFloatCarry4Score=4,IndexerQueryFloatCarry8Score=8};
namespace lie::qwen_hip::attention {enum{SelectMarkKernel=17};}
struct Launch{int symbol;dim3 grid,block;void*stream;std::vector<uintptr_t>args;};
static std::vector<Launch> launches;
template<class T>static uintptr_t argument(T v){
    if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(v);
    else return static_cast<uintptr_t>(v);
}
template<class...T>static void record(int symbol,dim3 grid,dim3 block,
    unsigned lds,void*stream,T...args){
    assert(lds==0);launches.push_back({symbol,grid,block,stream,{argument(args)...}});
}
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/indexer_reuse_model_entry.inc"
#undef hipLaunchKernelGGL

int main(){
#if defined(LIE_QWEN_INDEXER_REUSE8_NORMAL) && LIE_QWEN_INDEXER_REUSE8_NORMAL
    const bool eight=true;
#else
    const char*setting=std::getenv("LIE_DIAG_INDEXER_QUERY_REUSE8");
    const bool eight=!setting||std::strcmp(setting,"1")==0;
#endif
    lie_qwen_indexer_pair_binding b{
        reinterpret_cast<const float*>(0x100000000ULL),
        reinterpret_cast<const void*>(0x200000000ULL),
        reinterpret_cast<uint32_t*>(0x300000000ULL),
        reinterpret_cast<float*>(0x400000000ULL),
        reinterpret_cast<const uint32_t*>(0x500000000ULL),
        size_t(512)*512*4,65600u*128u*2u,size_t(512)*2050*4,size_t(512)*65600*4,
        512,0,4,512,2050,65600};
    void*stream=reinterpret_cast<void*>(0x60000000ULL);
    auto test=[&](unsigned width){
        launches.clear();assert(lie_hip_qwen_indexer_float_carry(&b,stream));
        assert(launches.size()==2);
        const auto&score=launches[0];const auto&mark=launches[1];
        assert(score.symbol==int(width)&&mark.symbol==17);
        assert(score.grid.x==(b.rows+width-1)/width&&score.grid.y==257&&score.grid.z==1);
        assert(mark.grid.x==b.rows&&mark.grid.y==1&&mark.grid.z==1);
        for(const auto&l:launches)assert(l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==stream);
        assert((score.args==std::vector<uintptr_t>{uintptr_t(b.query),uintptr_t(b.keys),uintptr_t(b.scores),b.rows,uintptr_t(b.position),b.first_token,b.ratio,b.budget,b.max_blocks}));
        assert((mark.args==std::vector<uintptr_t>{uintptr_t(b.mask),uintptr_t(b.scores),uintptr_t(b.position),b.first_token,b.ratio,b.budget,b.mask_words,b.max_blocks}));
    };
    for(unsigned first:{0u,512u,1024u,1536u}){b.first_token=first;test(eight?8:4);}
    // Policy is process-static; changes after initial enqueue cannot alter it.
    assert(setenv("LIE_DIAG_INDEXER_QUERY_REUSE8",eight?"0":"1",1)==0);test(eight?8:4);
    b.first_token=1;test(4);b.first_token=0;
    b.rows=511;test(4);b.rows=512;
    const auto reject=[&](const lie_qwen_indexer_pair_binding*bad){
        const auto count=launches.size();assert(!lie_hip_qwen_indexer_float_carry(bad,stream));
        assert(launches.size()==count);
    };
    reject(nullptr);
    auto bad=b;bad.query=nullptr;reject(&bad);
    bad=b;bad.scores=reinterpret_cast<float*>(bad.mask);reject(&bad);
    bad=b;bad.query_bytes--;reject(&bad);
    bad=b;bad.first_token=UINT32_MAX;reject(&bad);
    std::printf("{\"passed\":true,\"GPU_used\":false,\"actual_score_arguments\":9,\"actual_mark_arguments\":8,\"requested_eight\":%s,\"policy_static\":true}\n",eight?"true":"false");
}
