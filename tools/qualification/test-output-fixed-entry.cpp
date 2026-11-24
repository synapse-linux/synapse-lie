// SPDX-License-Identifier: MIT
// Actual entry intercepted with synthetic addresses, no GPU arithmetic.
#include "output-fixed-probe.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <type_traits>
#include <vector>
struct __half {};
using hipStream_t=void*;
struct dim3 {unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace lie::qwen_hip::f16_projection {
template<int,int,int,int,int> inline constexpr int DenseF16GEMMKernel=10;
template<bool=false>inline constexpr int OutputFixedShapeKernel=20;
template<bool=false>inline constexpr int OutputFullTileKernel=30;
struct AttentionProjectionOutput {std::array<uint64_t,9> words;};
static_assert(sizeof(AttentionProjectionOutput)==72);
}
struct Launch {int symbol;dim3 grid,block;void*stream;std::vector<uintptr_t> args;};
static std::vector<Launch> launches;
static unsigned queries,frames;
static bool failed;
template<class T>static uintptr_t arg(T v) {
    if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(v);
    else if constexpr(std::is_integral_v<T>)return uintptr_t(v);
    else {for(auto x:v.words)assert(x==0);++frames;return 0;}
}
template<class...T>static void record(int symbol,dim3 grid,dim3 block,unsigned shared,void*stream,T...values) {
    assert(shared==0);launches.push_back({symbol,grid,block,stream,{arg(values)...}});
}
constexpr int hipSuccess=0;
static int error(){++queries;return failed?1:0;}
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "output-fixed-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError
int main() {
    unsigned accepted=0,refused=0,sticky=0;
    const auto ptr=[](uintptr_t n){return reinterpret_cast<void*>(n);};
    for(unsigned variant:{0u,1u,2u})for(unsigned phase=0;phase<16;phase+=2)
    for(void*stream:{static_cast<void*>(nullptr),ptr(0x70000000)}) {
        const auto call=[&](uintptr_t w,uintptr_t x,uintptr_t y,unsigned n,unsigned m,unsigned k,unsigned v){
            return lie_qualify_output_fixed(ptr(w),ptr(x),static_cast<float*>(ptr(y)),n,m,k,v,stream);
        };
        auto reject=[&](uintptr_t w,uintptr_t x,uintptr_t y,unsigned n,unsigned m,unsigned k,unsigned v){
            const auto q=queries;const auto count=launches.size();
            assert(!call(w,x,y,n,m,k,v)&&queries==q&&launches.size()==count);++refused;
        };
        const uintptr_t w=0x10000000+phase,x=0x20000000,y=0x30000000;
        launches.clear();queries=frames=0;failed=false;
        assert(call(w,x,y,2048,2560,6144,variant));++accepted;
        const auto l=launches.back();
        assert(queries==1&&launches.size()==1&&l.symbol==int(10+variant*10));
        assert(l.grid.x==16&&l.grid.y==10&&l.grid.z==1);
        assert(l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==stream);
        if(variant==0)assert((l.args==std::vector<uintptr_t>{w,x,y,2048,2560,6144,0,0,0,0,0,0})&&frames==1);
        else assert((l.args==std::vector<uintptr_t>{w,x,y})&&frames==0);
        for(unsigned n:{0u,1023u,8193u,UINT32_MAX})reject(w,x,y,n,2560,6144,variant);
        for(unsigned n:{1024u,1025u,1055u,2047u,2049u,8192u}) {
            if(variant)reject(w,x,y,n,2560,6144,variant);
            else {assert(call(w,x,y,n,2560,6144,variant));++accepted;}
        }
        for(unsigned m:{0u,2559u,2561u})reject(w,x,y,2048,m,6144,variant);
        for(unsigned k:{0u,6143u,6145u})reject(w,x,y,2048,2560,k,variant);
        for(unsigned v:{3u,4u,UINT32_MAX})reject(w,x,y,2048,2560,6144,v);
        for(unsigned slot=0;slot<3;++slot)for(uintptr_t bad:{uintptr_t(0),uintptr_t(1),UINTPTR_MAX&~uintptr_t(15)}) {
            auto a=std::array<uintptr_t,3>{w,x,y};a[slot]=bad;
            reject(a[0],a[1],a[2],2048,2560,6144,variant);
        }
        const auto count=launches.size();queries=0;failed=true;
        assert(!call(w,x,y,2048,2560,6144,variant));
        assert(launches.size()==count+1&&queries==1);++sticky;failed=false;
    }
    assert(accepted==144&&sticky==48&&refused>1000);
    std::printf("{\"GPU_used\":false,\"actual_native_and_compact_entries\":%u,\"pre_enqueue_refusals\":%u,\"sticky_no_retry_checks\":%u,\"borrowed_stream_preserved\":true}\n",accepted,refused,sticky);
}
