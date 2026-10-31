// SPDX-License-Identifier: MIT
// Actual entry, synthetic addresses and enqueue recorder; no numerical work.
#include "hc-down-packed-probe.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
struct __half {};
using hipStream_t = void *;
struct dim3 {
    unsigned x,y,z;
    explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}
};
namespace lie::qwen_hip::hc_down {
inline constexpr int HcDownFixedSurfaceKernel=17, HcDownPackedControlKernel=29, HcDownPackedWideKernel=43;
}
struct Launch {
    int symbol;
    dim3 grid,block;
    void *stream;
    std::array<const void *,4> args;
};
static std::vector<Launch> launches;
static unsigned queries;
static bool failed;
template<class A,class B,class C,class D>
static void record(int symbol,dim3 grid,dim3 block,unsigned lds,void *stream,A a,B b,C c,D d){
    assert(lds==0);
    launches.push_back({symbol,grid,block,stream,{a,b,c,d}});
}
static int error(){++queries;return failed?1:0;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "hc-down-packed-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError
int main(){
    unsigned accepted=0, refused=0;
    const auto ptr=[](uintptr_t n){return reinterpret_cast<void *>(n);};
    const lie_qwen_hc_down_chain_bindings b{
        ptr(0x100000000),ptr(0x200000000),static_cast<float *>(ptr(0x300000000)),ptr(0x400000000),
        320*10240*2,2048*10240*2,2048*320*4,2048*320*2,2048,320,10240,4};
    for(unsigned variant:{0u,1u,2u}){
        for(void *stream:{ptr(0x70000000),static_cast<void *>(nullptr)}){
            launches.clear();queries=0;failed=false;
            assert(lie_qualify_hc_down_packed(&b,variant,stream));
            assert(launches.size()==1&&queries==1);++accepted;
            const auto &l=launches.front();
            assert(l.symbol==(variant==0?17:variant==1?29:43)&&l.grid.x==5&&l.grid.y==(variant==2?32u:64u)&&l.grid.z==1);
            assert(l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==stream);
            assert((l.args==std::array<const void *,4>{b.weights,b.input,b.activated,b.half}));
            const auto reject=[&](const lie_qwen_hc_down_chain_bindings *bad,unsigned mode){
                const auto count=launches.size();const auto q=queries;
                assert(!lie_qualify_hc_down_packed(bad,mode,stream));
                assert(launches.size()==count&&queries==q);++refused;
            };
            reject(nullptr,variant);
            for(unsigned n:{0u,96u,2047u,2049u,8192u,UINT32_MAX}){auto bad=b;bad.rows=n;reject(&bad,variant);}
            for(unsigned n:{0u,319u,321u}){auto bad=b;bad.m=n;reject(&bad,variant);}
            for(unsigned n:{0u,10239u,10241u}){auto bad=b;bad.k=n;reject(&bad,variant);}
            for(unsigned n:{0u,3u,5u}){auto bad=b;bad.streams=n;reject(&bad,variant);}
            for(unsigned mode:{3u,4u,UINT32_MAX})reject(&b,mode);
            for(unsigned slot=0;slot<4;++slot){
                auto bad=b;
                if(slot==0)bad.weights=nullptr;
                if(slot==1)bad.input=nullptr;
                if(slot==2)bad.activated=nullptr;
                if(slot==3)bad.half=nullptr;
                reject(&bad,variant);bad=b;
                if(slot==0)--bad.weight_bytes;
                if(slot==1)--bad.input_bytes;
                if(slot==2)--bad.activated_bytes;
                if(slot==3)--bad.half_bytes;
                reject(&bad,variant);bad=b;
                if(slot==0)bad.weights=ptr(0x100000001);
                if(slot==1)bad.input=ptr(0x200000001);
                if(slot==2)bad.activated=static_cast<float *>(ptr(0x300000001));
                if(slot==3)bad.half=ptr(0x400000001);
                reject(&bad,variant);bad=b;
                if(slot==0)bad.weight_bytes=SIZE_MAX;
                if(slot==1)bad.input_bytes=SIZE_MAX;
                if(slot==2)bad.activated_bytes=SIZE_MAX;
                if(slot==3)bad.half_bytes=SIZE_MAX;
                reject(&bad,variant);
            }
            for(unsigned a=0;a<4;++a)for(unsigned c=a+1;c<4;++c){
                auto bad=b;
                const void *addresses[]={b.weights,b.input,b.activated,b.half};
                if(c==1)bad.input=addresses[a];
                if(c==2)bad.activated=static_cast<float *>(const_cast<void *>(addresses[a]));
                if(c==3)bad.half=const_cast<void *>(addresses[a]);
                reject(&bad,variant);
            }
            const auto count=launches.size();queries=0;failed=true;
            assert(!lie_qualify_hc_down_packed(&b,variant,stream));
            assert(queries==1&&launches.size()==count+1);failed=false;
        }
    }
    std::printf("{\"GPU_used\":false,\"actual_four_argument_entries\":%u,\"pre_enqueue_refusals\":%u,\"borrowed_default_and_private_streams\":true,\"launch_error_preserved_no_retry\":true}\n",accepted,refused);
}
