// SPDX-License-Identifier: MIT
// Actual production enqueue body, CPU recorder only. No HIP/numerical execution.
#include "lie/qwen_indexer_mark.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

struct dim3 {
    unsigned x,y,z;
    constexpr dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}
};
using hipStream_t=void*;
using __half=std::uint16_t;
static int IndexerQueryFloatCarry4Score;
namespace lie::qwen_hip::attention { static int SelectMarkKernel; }
namespace lie::qwen_hip::indexer_word { static int IndexerWordMarkKernel; }
struct Record {
    const void* function;
    dim3 grid,block;
    std::size_t shared;
    void* stream;
    std::vector<std::uint64_t> args;
};
static std::vector<Record> records;
template<class T>static std::uint64_t bits(T value) {
    if constexpr(std::is_pointer_v<T>) return reinterpret_cast<std::uintptr_t>(value);
    else return static_cast<std::uint64_t>(value);
}
template<class... A>static void record(const void* function,dim3 grid,dim3 block,
    std::size_t shared,hipStream_t stream,A... args) {
    records.push_back({function,grid,block,shared,stream,{bits(args)...}});
}
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) \
    record(&kernel,grid,block,shared,stream,__VA_ARGS__)
#include "indexer_word_model_entry.inc"
#undef hipLaunchKernelGGL

static lie_qwen_indexer_pair_binding binding(unsigned rows=512) {
    return {reinterpret_cast<const float*>(0x100000000ULL),
        reinterpret_cast<const void*>(0x200000000ULL),
        reinterpret_cast<std::uint32_t*>(0x300000000ULL),
        reinterpret_cast<float*>(0x400000000ULL),
        reinterpret_cast<const std::uint32_t*>(0x500000000ULL),
        std::size_t(rows)*512*4,65600*128*2,std::size_t(rows)*2050*4,
        std::size_t(rows)*65600*4,rows,1536,4,512,2050,65600};
}
int main() {
    void* stream=reinterpret_cast<void*>(0x600000000ULL);
    unsigned accepted=0,refused=0;
    auto check=[&](const lie_qwen_indexer_pair_binding* b,bool good) {
        for(bool word:{false,true}) {
            records.clear();
            const bool result=word ? lie_hip_qwen_indexer_float_carry_word(b,stream) :
                                    lie_hip_qwen_indexer_float_carry(b,stream);
            assert(result==good);
            assert(records.size()==(good?2u:0u));
            if(!good) { ++refused;continue; }
            lie_qwen_indexer_plan p{};
            assert(lie_qwen_indexer_float_carry_plan_make(b,&p));
            const auto& score=records[0];const auto& mark=records[1];
            assert(score.function==&IndexerQueryFloatCarry4Score);
            assert(score.grid.x==p.score.x && score.grid.y==p.score.y);
            assert(mark.function==(word ? &lie::qwen_hip::indexer_word::IndexerWordMarkKernel :
                                          &lie::qwen_hip::attention::SelectMarkKernel));
            assert(mark.grid.x==p.mark.x && mark.grid.y==1);
            for(const auto& call:records) {
                assert(call.grid.z==1 && call.block.x==256 && call.block.y==1 && call.block.z==1);
                assert(call.shared==0 && call.stream==stream);
            }
            const std::vector<std::uint64_t> expected_score={bits(b->query),bits(b->keys),
                bits(b->scores),b->rows,bits(b->position),b->first_token,b->ratio,b->budget,b->max_blocks};
            const std::vector<std::uint64_t> expected_mark={bits(b->mask),bits(b->scores),
                bits(b->position),b->first_token,b->ratio,b->budget,b->mask_words,b->max_blocks};
            assert(score.args==expected_score && mark.args==expected_mark);
            ++accepted;
        }
    };
    for(unsigned rows:{2u,3u,17u,31u,32u,33u,127u,511u,512u,513u,1024u}) {
        auto b=binding(rows);
        for(unsigned first:{0u,3u,1536u,UINT32_MAX-rows}) {
            b.first_token=first;check(&b,true);
        }
    }
    const auto original=binding();auto b=original;
#define BAD(field,value) do {b=original;b.field=(value);check(&b,false);} while(0)
    BAD(query,nullptr);BAD(keys,nullptr);BAD(mask,nullptr);BAD(scores,nullptr);BAD(position,nullptr);
    BAD(query,reinterpret_cast<const float*>(bits(b.query)+1));
    BAD(keys,reinterpret_cast<const void*>(bits(b.keys)+1));
    BAD(scores,reinterpret_cast<float*>(bits(b.query)));
    BAD(query_bytes,b.query_bytes-1);BAD(key_bytes,b.key_bytes-1);
    BAD(mask_bytes,b.mask_bytes-1);BAD(score_bytes,b.score_bytes-1);
    BAD(rows,1);BAD(rows,1025);BAD(first_token,UINT32_MAX);BAD(ratio,0);
    BAD(ratio,17);BAD(budget,0);BAD(budget,65601);BAD(max_blocks,65601);
    BAD(mask_words,2049);
#undef BAD
    check(nullptr,false);
    b=original;check(&b,true);
    std::printf("Indexer model entries: %u accepted, %u refused; CPU-only recorder\n",accepted,refused);
}
