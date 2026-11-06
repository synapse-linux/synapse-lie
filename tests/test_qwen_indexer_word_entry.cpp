// SPDX-License-Identifier: MIT
// Source-bound host enqueue probe; records calls, never executes a GPU kernel.
#include "lie/qwen_indexer_pair.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <limits>

struct dim3 {
    std::uint32_t x, y, z;
    constexpr dim3(std::uint32_t a, std::uint32_t b=1, std::uint32_t c=1):x(a),y(b),z(c){}
};
using hipStream_t = void*;
struct call_record {
    unsigned calls{};
    const char* kernel{};
    dim3 grid{0}, block{0};
    unsigned shared{};
    void* stream{};
    std::uint32_t* mask{};
    const float* scores{};
    const std::uint32_t* position{};
    std::uint32_t first{}, ratio{}, budget{}, words{}, blocks{};
};
static call_record observed;
static void record_call(const char* kernel, dim3 grid, dim3 block, unsigned shared,
    void* stream,std::uint32_t* mask,const float* scores,const std::uint32_t* position,
    std::uint32_t first,std::uint32_t ratio,std::uint32_t budget,
    std::uint32_t words,std::uint32_t blocks) {
    ++observed.calls;
    observed.kernel=kernel; observed.grid=grid; observed.block=block;
    observed.shared=shared; observed.stream=stream; observed.mask=mask;
    observed.scores=scores; observed.position=position; observed.first=first;
    observed.ratio=ratio; observed.budget=budget; observed.words=words;
    observed.blocks=blocks;
}
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) \
    record_call(#kernel,grid,block,shared,stream,__VA_ARGS__)
#include LIE_INDEXER_WORD_ENTRY
#undef hipLaunchKernelGGL

#define REQUIRE(expr) do { if(!(expr)){std::fprintf(stderr,"Host enqueue check failed at line %d\n",__LINE__);return false;} }while(0)
static unsigned accepted, refused;
static lie_qwen_indexer_pair_binding binding(std::uint32_t rows=512) {
    lie_qwen_indexer_pair_binding b{};
    b.query=reinterpret_cast<const float*>(UINT64_C(0x100000000));
    b.keys=reinterpret_cast<const void*>(UINT64_C(0x200000000));
    b.mask=reinterpret_cast<std::uint32_t*>(UINT64_C(0x300000000));
    b.scores=reinterpret_cast<float*>(UINT64_C(0x400000000));
    b.position=reinterpret_cast<const std::uint32_t*>(UINT64_C(0x500000000));
    b.rows=rows;b.ratio=4;b.budget=512;b.mask_words=2050;b.max_blocks=65600;
    b.query_bytes=static_cast<std::size_t>(rows)*4*128*4;
    b.key_bytes=static_cast<std::size_t>(b.max_blocks)*128*2;
    b.mask_bytes=static_cast<std::size_t>(rows)*b.mask_words*4;
    b.score_bytes=static_cast<std::size_t>(rows)*b.max_blocks*4;
    return b;
}
static bool probe(const lie_qwen_indexer_pair_binding* b,bool want) {
    lie_qwen_indexer_plan plan{};
    REQUIRE(lie_qwen_indexer_float_carry_plan_make(b,&plan)==want);
    observed={};
    auto* stream=reinterpret_cast<void*>(UINT64_C(0x600000000));
    REQUIRE(lie_hip_qwen_indexer_word_mark(b,stream)==want);
    REQUIRE(observed.calls==(want?1u:0u));
    if(!want){++refused;return true;}
    REQUIRE(std::strcmp(observed.kernel,"lie::qwen_hip::indexer_word::IndexerWordMarkKernel")==0);
    REQUIRE(observed.grid.x==plan.mark.x&&observed.grid.y==1&&observed.grid.z==1);
    REQUIRE(observed.block.x==256&&observed.block.y==1&&observed.block.z==1);
    REQUIRE(observed.shared==0&&observed.stream==stream);
    REQUIRE(observed.mask==b->mask&&observed.scores==b->scores&&observed.position==b->position);
    REQUIRE(observed.first==b->first_token&&observed.ratio==b->ratio&&observed.budget==b->budget);
    REQUIRE(observed.words==b->mask_words&&observed.blocks==b->max_blocks);
    ++accepted;return true;
}
static bool run() {
    for(std::uint32_t rows:{0u,1u,2u,3u,31u,32u,33u,511u,512u,513u,1024u,1025u}) {
        auto b=binding(rows);
        REQUIRE(probe(&b,rows>=2&&rows<=1024));
    }
    REQUIRE(probe(nullptr,false));
    const auto base=binding();
    auto b=base;
#define BAD(field,value) do{b=base;b.field=(value);REQUIRE(probe(&b,false));REQUIRE(probe(&base,true));}while(0)
    BAD(query,nullptr);BAD(keys,nullptr);BAD(mask,nullptr);BAD(scores,nullptr);BAD(position,nullptr);
    BAD(query,reinterpret_cast<const float*>(UINT64_C(0x100000001)));
    BAD(keys,reinterpret_cast<const void*>(UINT64_C(0x200000001)));
    BAD(mask,reinterpret_cast<std::uint32_t*>(UINT64_C(0x300000001)));
    BAD(scores,reinterpret_cast<float*>(UINT64_C(0x400000001)));
    BAD(position,reinterpret_cast<const std::uint32_t*>(UINT64_C(0x500000001)));
    BAD(query_bytes,base.query_bytes-1);BAD(key_bytes,base.key_bytes-1);
    BAD(mask_bytes,base.mask_bytes-1);BAD(score_bytes,base.score_bytes-1);
    BAD(keys,base.query);BAD(mask,reinterpret_cast<std::uint32_t*>(UINT64_C(0x100000000)));
    BAD(scores,reinterpret_cast<float*>(UINT64_C(0x100000000)));
    BAD(position,reinterpret_cast<const std::uint32_t*>(UINT64_C(0x100000000)));
    BAD(query,reinterpret_cast<const float*>(std::numeric_limits<std::uintptr_t>::max()-3));
    BAD(position,reinterpret_cast<const std::uint32_t*>(std::numeric_limits<std::uintptr_t>::max()-3));
    BAD(max_blocks,0);BAD(max_blocks,65601);BAD(budget,0);BAD(budget,65601);
    BAD(ratio,0);BAD(ratio,17);BAD(mask_words,2049);BAD(first_token,UINT32_MAX);
#undef BAD
    for(std::uint32_t first:{0u,3u,511u,1536u}) {
        b=base;b.first_token=first;REQUIRE(probe(&b,true));
    }
    // Structural binder coverage, not phase/model admission. No device state
    // contents are dereferenced and no observed kernel tag is executed.
    std::printf("{\"passed\":true,\"accepted_bindings\":%u,\"refused_bindings\":%u,"
                "\"actual_C17_validation\":true,\"enqueue_forwarding_only\":true,"
                "\"GPU_used\":false,\"model_selection_qualified\":false}\n",accepted,refused);
    return true;
}
int main(){return run()?0:7;}
