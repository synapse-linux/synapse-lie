// SPDX-License-Identifier: MIT
// Actual private entry compiled with launch tags; never GPU execution evidence.
#include "lie/qwen_routed.h"
#include "reference/qwen_routed_recorder.hpp"
#include <cassert>
#include <iostream>

namespace ref = lie::routed_reference;
namespace lie::qwen_hip::routed {
using namespace lie::routed_reference;
template<WeightType T,int BM,int BN,int BK,bool Pair,bool Packed,bool Scaled,
         bool Banks=false,bool Paired=false,bool Live=false,bool Temporal=false>
inline constexpr KernelTag RoutedQ2CodeGlobal32Kernel = [] {
    static_assert(T==WeightType::kQ2_K && BM==128 && BN==48 && BK==2);
    static_assert(!Pair && !Packed && Scaled && !Banks && !Paired && !Live && !Temporal);
    return KernelTag{"RoutedQ2CodeGlobal32Kernel",10,128,48,2,false,false,true};
}();
template<WeightType T,int BM,int BN,int BK,bool Pair,bool Packed,bool Scaled,
         bool Banks=false,bool Paired=false,bool Live=false,bool Temporal=false>
inline constexpr KernelTag RoutedQ2CodeBuffer128Kernel = [] {
    static_assert(T==WeightType::kQ2_K && BM==128 && BN==48 && BK==2);
    static_assert(!Pair && !Packed && Scaled && !Banks && !Paired && !Live && !Temporal);
    return KernelTag{"RoutedQ2CodeBuffer128Kernel",10,128,48,2,false,false,true};
}();
}
static unsigned queries;
static int last_error;
static void *seen_stream;
static int simulatedLastError() { ++queries; return last_error; }
#define LIE_QWEN_ROUTED_HPP
#define hipGetLastError simulatedLastError
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) \
    (seen_stream=(stream), ref::record(kernel,grid,block,__VA_ARGS__))
#include "../kernels/hip/qwen_flash/q2_code_address.hip"
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main() {
#if LIE_QWEN_Q2_CODE_ADDRESS_MODE == 1
    const auto entry = lie_hip_qwen_routed_q2_code_global32;
    const char *name = "RoutedQ2CodeGlobal32Kernel";
#else
    const auto entry = lie_hip_qwen_routed_q2_code_buffer128;
    const char *name = "RoutedQ2CodeBuffer128Kernel";
#endif
    auto pointer=[](uintptr_t n){return reinterpret_cast<void *>(n);};
    lie_qwen_routed_request r{LIE_QWEN_ROUTED_Q2_SCALED_HALF,10,48,513,2560,640,false};
    lie_qwen_routed_bindings b{pointer(0x1000),pointer(0x1100),pointer(0x2000),
        static_cast<float *>(pointer(0x2100)),static_cast<float *>(pointer(0x2200)),
        static_cast<int32_t *>(pointer(0x3000)),static_cast<int32_t *>(pointer(0x3100)),
        static_cast<int32_t *>(pointer(0x3200)),static_cast<int32_t *>(pointer(0x3300)),
        pointer(0x4000),pointer(0x4100)};
    auto *stream = pointer(0x5500);
    for (uint32_t tiles : {1u,2u,513u,65535u}) {
        r.tiles = tiles;
        for (uintptr_t alignment : {0u,4u,8u,12u}) {
            b.weights = pointer(0x1000 + alignment);
            const auto q = queries;
            assert(entry(&r,&b,stream) && queries==q+1 && seen_stream==stream);
            const auto &l = ref::launches.back();
            const std::vector<uintptr_t> expected{0x1000+alignment,0x2000,0x3000,0x3100,
                0x3300,0x3300,0,0x4100,0,2560,640,0x2100};
            assert(l.kernel==name && l.args==expected);
            assert(l.grid.x==20 && l.grid.y==tiles && l.grid.z==1);
            assert(l.block.x==256 && l.block.y==1 && l.block.z==1);
        }
    }
    b.weights = pointer(0x1000);
    unsigned refusals = 0;
    auto refuse=[&](const lie_qwen_routed_request *request,const lie_qwen_routed_bindings *binding){
        const auto n=ref::launches.size();const auto q=queries;
        assert(!entry(request,binding,stream));
        assert(ref::launches.size()==n && queries==q);
        ++refusals;
    };
    refuse(nullptr,&b); refuse(&r,nullptr);
    for (unsigned field=0;field<7;++field) {
        auto bad=r;
        switch(field) {
        case 0:bad.m--;break; case 1:bad.k=768;break; case 2:bad.tile_rows=16;break;
        case 3:bad.packed=true;break; case 4:bad.storage_type=8;break;
        case 5:bad.tiles=0;break; default:bad.operation=LIE_QWEN_ROUTED_Q2_SCALED;
        }
        refuse(&bad,&b);
    }
    for (unsigned field=0;field<8;++field) {
        auto bad=b;
        switch(field) {
        case 0:bad.weights=nullptr;break; case 1:bad.input=nullptr;break;
        case 2:bad.tiles=nullptr;break; case 3:bad.bounds=nullptr;break;
        case 4:bad.rows_in=nullptr;break; case 5:bad.rows_out=nullptr;break;
        case 6:bad.inverse=nullptr;break; default:bad.output_half=nullptr;
        }
        refuse(&r,&bad);
    }
    for(uintptr_t offset : {1u,2u,3u}) {
        auto bad=b;bad.weights=pointer(0x1000+offset);refuse(&r,&bad);
    }
    assert(refusals==20);
    last_error=1;
    const auto n=ref::launches.size();const auto q=queries;
    assert(!entry(&r,&b,stream) && ref::launches.size()==n+1 && queries==q+1);
    std::cout << "Actual private entry: 12 arguments, geometry/stream, 20 refusals, propagated error; CPU only\n";
}
