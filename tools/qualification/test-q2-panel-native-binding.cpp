// SPDX-License-Identifier: MIT
// Actual private entry and existing C17 planner, recording launches only.
#include "q2-panel-native-decode-probe.h"
#include "lie/gguf.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
struct dim3 {
    unsigned x,y,z;
    explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}
};
using hipStream_t=void*;
constexpr int hipSuccess=0;
namespace lie::qwen_hip::moe_vector {
enum class QuantType {Q2_K=10};
template<QuantType Type,int Rows,bool Gated=false>
inline constexpr unsigned Q2PanelNativeDownRowsKernel=[] {
    static_assert(Type==QuantType::Q2_K&&Rows==4&&!Gated);return 1u;
}();
template<QuantType Type,int Rows,bool Gated=false>
inline constexpr unsigned Q2PanelRowmajorDownRowsKernel=[] {
    static_assert(Type==QuantType::Q2_K&&Rows==4&&!Gated);return 0u;
}();
}
struct Launch {
    unsigned variant;dim3 grid,block;void* stream;std::vector<std::uintptr_t> args;
};
static std::vector<Launch> launches;
static unsigned queries;
static int simulated_error;
static int last_error() {++queries;return simulated_error;}
template<class T>static std::uintptr_t value(T v) {
    if constexpr(std::is_null_pointer_v<T>)return 0;
    else if constexpr(std::is_pointer_v<T>)return reinterpret_cast<std::uintptr_t>(v);
    else return static_cast<std::uintptr_t>(v);
}
template<class... Args>static void record(unsigned variant,dim3 grid,dim3 block,
        void* stream,Args... args) {launches.push_back({variant,grid,block,stream,{value(args)...}});}
#define hipGetLastError last_error
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) record(kernel,grid,block,stream,__VA_ARGS__)
#define LIE_Q2_ENTRY lie_qualify_q2_panel_native_decode
#define Q2DownRowsKernel Q2PanelNativeDownRowsKernel
#include "actual-q2-panel-native-entry.inc"
#define LIE_Q2_ENTRY lie_qualify_q2_panel_rowmajor_decode
#define Q2DownRowsKernel Q2PanelRowmajorDownRowsKernel
#include "actual-q2-panel-native-entry.inc"
#undef hipGetLastError
#undef hipLaunchKernelGGL
int main() {
    const auto pointer=[](std::uintptr_t n){return reinterpret_cast<void*>(n);};
    lie_qwen_moe_vector_shape shape{10,768,2560,10,1,32,false,true};
    const void* weights=pointer(0x40000000),*input=pointer(0x2000);
    auto* ids=static_cast<const int32_t*>(pointer(0x3000));
    auto* out=static_cast<float*>(pointer(0x4000));
    void* stream=pointer(0x9000);
    unsigned refusals=0;
    for(auto entry:{lie_qualify_q2_panel_native_decode,lie_qualify_q2_panel_rowmajor_decode}) {
        for(std::uintptr_t stream_bits:{0u,0x9000u,0xa000u}) {
            stream=pointer(stream_bits);
            assert(entry(&shape,weights,330301440,input,ids,out,stream));
            const auto& call=launches.back();
            assert(call.grid.x==640&&call.grid.y==1&&call.grid.z==2);
            assert(call.block.x==32&&call.block.y==8&&call.block.z==1&&call.stream==stream);
            assert(call.args==std::vector<std::uintptr_t>({0x40000000,0x2000,0x3000,0x4000,
                768,2560,3,32,2560,7680,2560,10,1,0}));
        }
        auto refuse=[&](const lie_qwen_moe_vector_shape* s,const void* w,std::size_t bytes,
                const void* x,const int32_t* i,float* y) {
            const auto n=launches.size();const auto q=queries;
            assert(!entry(s,w,bytes,x,i,y,stream));
            assert(launches.size()==n&&queries==q);++refusals;
        };
        refuse(nullptr,weights,330301440,input,ids,out);
        for(unsigned field=0;field<12;++field) {
            auto s=shape;
            switch(field) {
            case 0:s.storage_type=8;break;case 1:s.k=640;break;case 2:s.m=2561;break;
            case 3:s.tokens=9;break;case 4:s.tokens=11;break;case 5:s.used=2;break;
            case 6:s.gated=true;break;case 7:s.fixed_q2_down=false;break;
            case 8:s.input_stride=23;break;case 9:s.input_stride=UINT32_MAX;break;
            case 10:s.input_stride=24;break;default:s.input_stride=48;
            }
            refuse(&s,weights,330301440,input,ids,out);
        }
        refuse(&shape,nullptr,330301440,input,ids,out);
        refuse(&shape,pointer(0x40000001),330301440,input,ids,out);
        refuse(&shape,pointer(UINTPTR_MAX-3),330301440,input,ids,out);
        refuse(&shape,weights,330301439,input,ids,out);
        refuse(&shape,weights,330301444,input,ids,out);
        refuse(&shape,weights,330301440,nullptr,ids,out);
        refuse(&shape,weights,330301440,pointer(0x2001),ids,out);
        refuse(&shape,weights,330301440,input,nullptr,out);
        refuse(&shape,weights,330301440,input,static_cast<const int32_t*>(pointer(0x3001)),out);
        refuse(&shape,weights,330301440,input,ids,nullptr);
        refuse(&shape,weights,330301440,input,ids,static_cast<float*>(pointer(0x4001)));
        simulated_error=1;const auto before=launches.size();const auto q=queries;
        assert(!entry(&shape,weights,330301440,input,ids,out,stream));
        assert(launches.size()==before+1&&queries==q+1);simulated_error=0;
    }
    assert(launches.size()==8&&queries==8);
    assert(launches[0].variant==1&&launches[4].variant==0);
    std::printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"actual_entry_launches\":8,"
        "\"exact_kernel_arguments\":14,\"refusals\":%u,\"both_launch_errors_preserved\":true,"
        "\"actual_C17_planner_used\":true}\n",refusals);
}
