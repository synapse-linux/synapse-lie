// SPDX-License-Identifier: MIT
// Actual composed model expressions, CPU only; HIP producers are test doubles.
#include "lie/qwen_indexer_mark.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

static unsigned native_calls,carry_calls,word_calls;
static bool producer_ok=true;
[[maybe_unused]] static void AssignError(std::string* out,const char* text) {*out=text;}
static void SelectBlocks(const float*,const void*,std::uint32_t*,float*,
    std::uint32_t,const std::uint32_t*,std::uint32_t,std::uint32_t,
    std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,void*) {
    ++native_calls;
}
#ifdef TEST_CARRY_ENTRY
extern "C" bool lie_hip_qwen_indexer_float_carry(
    const lie_qwen_indexer_pair_binding* b,void* stream) {
    lie_qwen_indexer_plan plan{};assert(!stream);
    assert(lie_qwen_indexer_float_carry_plan_make(b,&plan));
    ++carry_calls;return producer_ok;
}
#endif
#ifdef TEST_WORD_ENTRY
extern "C" bool lie_hip_qwen_indexer_float_carry_word(
    const lie_qwen_indexer_pair_binding* b,void* stream) {
    lie_qwen_indexer_plan plan{};assert(!stream);
    assert(lie_qwen_indexer_float_carry_plan_make(b,&plan));
    ++word_calls;return producer_ok;
}
#endif
struct Probe {
    struct Config {std::uint32_t indexer_heads=4,indexer_head_dim=128;
        std::uint32_t compress_ratio=4,indexer_top_k=2048;} c;
    struct State {const void* block_k;} s;
    struct Scratch {float* iq;std::uint32_t* mask;float* scores;} s_;
    struct Route {std::uint32_t max_blocks=65600;} attention_route;
    std::uint32_t mask_words_=2050;
    void* stream_=nullptr;
    bool run(std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,
             const std::uint32_t*,bool,bool,std::string*);
};
#include LIE_INDEXER_WORD_MODEL_CALLER

using Allocation=std::unique_ptr<void,decltype(&std::free)>;
static Allocation allocate(std::size_t bytes) {
    Allocation result(std::malloc(bytes),&std::free);assert(result);return result;
}
int main(int argc,char** argv) {
    assert(argc==2);
    assert((std::strcmp(argv[1],"unset")==0 ? unsetenv("LIE_DIAG_INDEXER_WORD_MARK") :
        setenv("LIE_DIAG_INDEXER_WORD_MARK",argv[1],1))==0);
#if defined(TEST_WORD_ENTRY)
    const bool requested=std::strcmp(argv[1],"1")==0;
#else
    const bool requested=false;
#endif
#if defined(TEST_CARRY_ENTRY)
    constexpr bool qualified=true;
#else
    constexpr bool qualified=false;
#endif
    auto query=allocate(std::size_t{2048}*4*128*4);
    auto keys=allocate(std::size_t{65600}*128*2);
    auto mask=allocate(std::size_t{2048}*2050*4);
    auto scores=allocate(std::size_t{512}*65600*4);
    Probe probe;
    probe.s.block_k=keys.get();
    probe.s_={static_cast<float*>(query.get()),static_cast<std::uint32_t*>(mask.get()),
              static_cast<float*>(scores.get())};
    std::uint32_t position=0;unsigned checked=0;
    auto check=[&](unsigned end,unsigned first,unsigned rows=512,unsigned batch=2048,
                  bool ordinary=true,bool prefill=true) {
        native_calls=carry_calls=word_calls=0;
        const bool carry=qualified && ordinary && prefill && rows==512 && batch==2048 &&
            end>=8192 && end<=262144 && probe.c.indexer_head_dim==128 &&
            probe.c.indexer_heads==4 && probe.mask_words_==2050 &&
            probe.attention_route.max_blocks==65600;
        const bool word=carry && requested && end==262144 && first==1536;
        std::string error;
        const bool result=probe.run(batch,end-batch,rows,first,&position,ordinary,prefill,&error);
        assert(result==(!carry||producer_ok));
        assert(native_calls==(carry?0u:1u));
        assert(carry_calls==(carry&&!word?1u:0u));
        assert(word_calls==(word?1u:0u));
        assert(error.empty()==result);++checked;
    };
    for(unsigned end=2048;end<=264192;end+=2048)
        for(unsigned first:{0u,512u,1024u,1536u})check(end,first);
    check(262144,1536,511);check(262144,0,512,1);
    check(262144,1536,512,2048,false);check(262144,1536,512,2048,true,false);
    probe.c.indexer_head_dim=64;check(262144,1536);probe.c.indexer_head_dim=128;
    probe.c.indexer_heads=8;check(262144,1536);probe.c.indexer_heads=4;
    probe.mask_words_=2049;check(262144,1536);probe.mask_words_=2050;
    probe.attention_route.max_blocks=65536;check(262144,1536);
    probe.attention_route.max_blocks=65600;
    producer_ok=false;check(262144,1536);check(8192,0);
    producer_ok=true;check(262144,1536);check(8192,0);
    // The private request flag is immutable for the process, including after
    // a different context and an accepted producer failure.
    assert(setenv("LIE_DIAG_INDEXER_WORD_MARK",requested?"0":"1",1)==0);
    check(262144,1536);
    std::printf("Indexer shared model caller: %u cases, word=%u; CPU-only\n",checked,unsigned(requested));
}
