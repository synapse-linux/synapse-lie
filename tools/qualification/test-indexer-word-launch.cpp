// SPDX-License-Identifier: MIT
// Recorder-only source-bound HIP ABI fixture. No device or numerical execution.
#include "indexer-word-launch.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
struct dim3 {
    std::uint32_t x,y,z;
    constexpr dim3(std::uint32_t a=1,std::uint32_t b=1,std::uint32_t c=1):x(a),y(b),z(c){}
};
using hipStream_t=void*;
enum hipError_t { hipSuccess=0,hipErrorInvalidValue=1,hipInjectedFailure=79 };
using __half=std::uint16_t;
static int IndexerQueryFloatCarry4Score;
namespace lie::qwen_hip::attention { static int SelectMarkKernel; }
namespace lie::qwen_hip::indexer_word { static int IndexerWordMarkKernel; }
struct fault { unsigned role{},kind{},arg{},byte{}; };
static thread_local fault injected;
static thread_local unsigned name_calls,accepted,refused;
static thread_local std::vector<unsigned> forwarded;
static thread_local std::vector<int> statuses;
static unsigned tag(const void* p){
    if(p==&IndexerQueryFloatCarry4Score)return 1;
    if(p==&lie::qwen_hip::attention::SelectMarkKernel)return 2;
    if(p==&lie::qwen_hip::indexer_word::IndexerWordMarkKernel)return 3;
    return 0;
}
static const char*hipKernelNameRefByPtr(const void* p,hipStream_t){
    ++name_calls;
    switch(tag(p)){
    case 1:return "_ZN12_GLOBAL__N_128IndexerQueryFloatCarry4ScoreEPKfPK6__halfPfjPKjjjjj";
    case 2:return "_ZN3lie8qwen_hip9attention16SelectMarkKernelEPjPKfPKjjjjjj";
    case 3:return "_ZN3lie8qwen_hip12indexer_word21IndexerWordMarkKernelEPjPKfPKjjjjjj";
    default:return nullptr;
    }
}
extern "C" hipError_t __real_hipLaunchKernel(const void* p,dim3,dim3,void**,std::size_t,hipStream_t){
    const unsigned role=tag(p);forwarded.push_back(role);
    return injected.kind==6&&injected.role==role?hipInjectedFailure:hipSuccess;
}
#include "indexer-word-launch-adapter.inc"

template<class... A>static void enqueue(const void*function,dim3 grid,dim3 block,
        std::size_t shared,hipStream_t stream,A... values){
    static_assert(sizeof...(A)==8||sizeof...(A)==9);
    // The recorder exposes the largest ABI capacity with a null sentinel.
    // This keeps the deliberate wrong-role branch bounded even after GCC O3
    // cross-inlines both ABI decoders;the actual arity still comes from role.
    std::array<void*,9> args={static_cast<void*>(&values)...};
    std::array<std::size_t,sizeof...(A)> sizes={sizeof(A)...};
    const unsigned role=tag(function);
    if(injected.role==role)switch(injected.kind){
        case 1:assert(injected.arg<sizes.size()&&injected.byte<sizes[injected.arg]);
            static_cast<unsigned char*>(args[injected.arg])[injected.byte]^=1;break;
        case 2:args[injected.arg]=nullptr;break;
        case 3:++grid.x;break;
        case 4:++block.y;break;
        case 5:shared=4;break;
        case 7:stream=reinterpret_cast<void*>(0x700000000ULL);break;
        default:break;
    }
    statuses.push_back(__wrap_hipLaunchKernel(function,grid,block,args.data(),shared,stream));
}
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) \
    enqueue(&kernel,grid,block,shared,stream,__VA_ARGS__)
#include LIE_INDEXER_WORD_HOSTS
#undef hipLaunchKernelGGL

static lie_qwen_indexer_pair_binding binding(std::uint32_t rows=512){
    return {reinterpret_cast<const float*>(0x100000000ULL),
        reinterpret_cast<const void*>(0x200000000ULL),
        reinterpret_cast<std::uint32_t*>(0x300000000ULL),
        reinterpret_cast<float*>(0x400000000ULL),
        reinterpret_cast<const std::uint32_t*>(0x500000000ULL),
        std::size_t(rows)*512*4,65600*128*2,std::size_t(rows)*2050*4,
        std::size_t(rows)*65600*4,rows,0,4,512,2050,65600};
}
static void*const Stream=reinterpret_cast<void*>(0x600000000ULL);
static void reset(){assert(lie_indexer_word_launch_reset());injected={};name_calls=0;forwarded.clear();statuses.clear();}
static void prime(){
    reset();auto b=binding();
    assert(lie_qualify_indexer_word_run(&b,Stream,false));
    assert((forwarded==std::vector<unsigned>{1,2}));
    assert(lie_qualify_indexer_word_run(&b,Stream,true));
    assert((forwarded==std::vector<unsigned>{1,2,1,3}));
    assert(name_calls==3&&lie_indexer_word_launch_seal());
    auto s=lie_indexer_word_launch_statistics();
    assert(s.sealed&&!s.active&&s.discoveries==3&&s.refusals==0);
    assert(s.control_chains==1&&s.candidate_chains==1&&s.forwarded_calls==4&&s.suppressed_native_calls==1);
    forwarded.clear();statuses.clear();
}
static void run(){
    prime();
    for(auto rows:{2u,3u,4u,17u,31u,32u,33u,127u,129u,511u,512u,513u,1024u}){
        auto b=binding(rows);
        for(auto first:{0u,3u,17u,UINT32_MAX-rows}){
            b.first_token=first;
            for(bool candidate:{false,true}){
                assert(lie_qualify_indexer_word_run(&b,Stream,candidate));
                assert(name_calls==3);++accepted;
            }
        }
    }
    uintptr_t keys[3]{};assert(lie_indexer_word_launch_keys(keys));
    assert(keys[0]==reinterpret_cast<uintptr_t>(&IndexerQueryFloatCarry4Score));
    assert(keys[1]==reinterpret_cast<uintptr_t>(&lie::qwen_hip::attention::SelectMarkKernel));
    assert(keys[2]==reinterpret_cast<uintptr_t>(&lie::qwen_hip::indexer_word::IndexerWordMarkKernel));
    // Every byte of all three actual argument ABIs must be discriminating.
    for(unsigned role=1;role<=3;++role){
        const unsigned count=role==1?9:8;
        for(unsigned arg=0;arg<count;++arg){
            const unsigned bytes=role==1?((arg<3||arg==4)?8:4):(arg<3?8:4);
            for(unsigned byte=0;byte<bytes;++byte){
                prime();injected={role,1,arg,byte};auto b=binding();
                assert(!lie_qualify_indexer_word_run(&b,Stream,role!=2));
                assert(forwarded.size()==(role==1?0u:1u));
                assert(!lie_indexer_word_launch_statistics().active&&name_calls==3);++refused;
            }
            prime();injected={role,2,arg,0};auto b=binding();
            assert(!lie_qualify_indexer_word_run(&b,Stream,role!=2));++refused;
        }
        for(unsigned kind:{3u,4u,5u,6u,7u}){
            prime();injected={role,kind,0,0};auto b=binding();
            assert(!lie_qualify_indexer_word_run(&b,Stream,role!=2));
            if(kind==6){
                assert(lie_indexer_word_launch_error()==hipInjectedFailure);
                if(role==3)assert(statuses.back()==hipInjectedFailure);
            }
            assert(!lie_indexer_word_launch_statistics().active);++refused;
        }
    }
    // Wrong bindings are rejected before discovering or dereferencing anything.
    reset();auto b=binding();auto bad=b;bad.score_bytes--;
    assert(!lie_qualify_indexer_word_run(&bad,Stream,true)&&forwarded.empty()&&name_calls==0);++refused;
    assert(!lie_qualify_indexer_word_run(nullptr,Stream,true)&&forwarded.empty());++refused;
    assert(!lie_qualify_indexer_word_run(&b,nullptr,true)&&forwarded.empty());++refused;
    // Unknown functions must be refused before reading an unknown argument ABI.
    for(bool sealed:{false,true}){
        if(sealed)prime();else reset();
        assert(lie_indexer_word_launch_begin(&b,reinterpret_cast<uintptr_t>(Stream),true));
        auto before=name_calls;
        assert(__wrap_hipLaunchKernel(reinterpret_cast<void*>(0x99),dim3(),dim3(),
            reinterpret_cast<void**>(0x1),0,Stream)==hipErrorInvalidValue);
        assert(name_calls==before+(sealed?0u:1u)&&forwarded.empty());
        assert(!lie_indexer_word_launch_end(true));++refused;
    }
    // Borrowed binding is not available outside the exact substitution phase.
    reset();lie_qwen_indexer_pair_binding out{};
    assert(!lie_indexer_word_launch_binding(&out));
    assert(lie_indexer_word_launch_begin(&b,reinterpret_cast<uintptr_t>(Stream),true));
    assert(!lie_indexer_word_launch_binding(&out));
    assert(!lie_indexer_word_launch_reset());
    assert(!lie_indexer_word_launch_begin(&b,reinterpret_cast<uintptr_t>(Stream),true));
    assert(!lie_indexer_word_launch_end(true));refused+=3;
    // Non-owned launches pass through unchanged and perform no discovery.
    reset();assert(__wrap_hipLaunchKernel(reinterpret_cast<void*>(0x99),dim3(),dim3(),
        reinterpret_cast<void**>(0x1),0,Stream)==hipSuccess);
    assert(name_calls==0&&(forwarded==std::vector<unsigned>{0}));
    std::printf("{\"passed\":true,\"accepted_chains\":%u,\"refused_chains\":%u,"
        "\"source_bound_host_entries\":2,\"shared_actual_C17_owner\":true,"
        "\"sealed_timing_name_queries\":0,\"HIP_compiled\":false,\"GPU_used\":false}\n",accepted,refused);
}
int main(){run();std::thread isolated([]{run();});isolated.join();return 0;}
