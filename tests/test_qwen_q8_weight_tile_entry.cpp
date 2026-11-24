// SPDX-License-Identifier: MIT
// Real C17 policy and exact HIP-entry source; CPU recorder only.
#include "lie/qwen_q8_weight_tile.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
namespace lie::qwen_hip::vector {
struct block_q8_0 {};struct block_q8_1 {};
constexpr int PackQ8WeightTileKernel=801,mul_mat_vec_q8_k_weight_tile=802;
}
using hipStream_t=void*;
struct dim3 {unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
static unsigned launches,queries,expected_m;
static int next_error;
static void *expected_stream;
static std::array<std::uintptr_t,3> seen;
static void record(int kernel,dim3 grid,dim3 block,unsigned lds,void *stream,
    const lie::qwen_hip::vector::block_q8_0 *source,unsigned char *mirror,unsigned blocks) {
    assert(kernel==801 && grid.x==(expected_m*80+255)/256 && grid.y==1 && grid.z==1);
    assert(block.x==256 && block.y==1 && block.z==1 && !lds && stream==expected_stream);
    assert(blocks==expected_m*80);++launches;
    seen={reinterpret_cast<std::uintptr_t>(source),reinterpret_cast<std::uintptr_t>(mirror),blocks};
}
static void record(int kernel,dim3 grid,dim3 block,unsigned lds,void *stream,
    const unsigned char *mirror,const lie::qwen_hip::vector::block_q8_1 *input,float *output) {
    assert(kernel==802 && grid.x==expected_m && grid.y==1 && grid.z==1);
    assert(block.x==64 && block.y==1 && block.z==1 && !lds && stream==expected_stream);
    ++launches;seen={reinterpret_cast<std::uintptr_t>(mirror),reinterpret_cast<std::uintptr_t>(input),reinterpret_cast<std::uintptr_t>(output)};
}
static int error(){++queries;return next_error;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) record(kernel,grid,block,shared,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/q8_weight_tile_entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError
int main() {
    auto ptr=[](std::uintptr_t x){return reinterpret_cast<void*>(x);};
    unsigned refusals=0;
    for(unsigned m:{16384u,13312u}) {
        expected_m=m;expected_stream=ptr(0x90000000);next_error=0;
        lie_qwen_q8_weight_tile_plan p{};
        assert(lie_qwen_q8_weight_tile_plan_make(std::size_t(m)*80,SIZE_MAX,&p));
        lie_qwen_dense_request r{LIE_GGUF_Q8_0,2560,m,1,false,0};
        lie_qwen_q8_weight_tile_pack_binding pack{ptr(0x10000002),ptr(0x30000000),p.source_bytes,p.mirror_bytes};
        lie_qwen_q8_weight_tile_binding b{ptr(0x30000000),ptr(0x50000004),static_cast<float*>(ptr(0x70000004)),p.mirror_bytes,2880,m*4u};
        auto refuse=[&](const lie_qwen_q8_weight_tile_binding *v,const lie_qwen_dense_request *req,
                       bool ordinary,const lie_qwen_q8_weight_tile_plan *plan) {
            lie_qwen_vector_plan before;std::memset(&before,0x6b,sizeof before);auto after=before;
            const auto count=launches,q=queries;
            assert(!lie_qwen_q8_weight_tile_bind(v,req,ordinary,plan,&after));
            assert(std::memcmp(&before,&after,sizeof before)==0);
            assert(lie_hip_qwen_q8_weight_tile(v,req,ordinary,plan,expected_stream)==-1);
            assert(count==launches && q==queries);++refusals;
        };
        refuse(nullptr,&r,true,&p);refuse(&b,nullptr,true,&p);refuse(&b,&r,false,&p);refuse(&b,&r,true,nullptr);
        for(unsigned k:{0u,640u,2528u,2592u,UINT32_MAX}){auto wrong=r;wrong.k=k;refuse(&b,&wrong,true,&p);}
        for(unsigned n:{0u,2u,8u,32u,2048u,UINT32_MAX}){auto wrong=r;wrong.rows=n;refuse(&b,&wrong,true,&p);}
        for(unsigned n:{0u,248320u,16383u,13313u,UINT32_MAX}){auto wrong=r;wrong.m=n;refuse(&b,&wrong,true,&p);}
        {auto wrong=r;wrong.prefill=true;refuse(&b,&wrong,true,&p);}
        {auto wrong=r;wrong.storage_type=LIE_GGUF_F16;refuse(&b,&wrong,true,&p);}
        {auto wrong=p;--wrong.source_bytes;refuse(&b,&r,true,&wrong);}
        for(unsigned i=0;i<15;++i) {
            auto wrong=b;
            switch(i){case 0:wrong.mirror=nullptr;break;case 1:wrong.input=nullptr;break;case 2:wrong.output=nullptr;break;
              case 3:--wrong.mirror_bytes;break;case 4:--wrong.input_bytes;break;case 5:--wrong.output_bytes;break;
              case 6:wrong.mirror=ptr(0x30000008);break;case 7:wrong.input=ptr(0x50000002);break;
              case 8:wrong.output=static_cast<float*>(ptr(0x70000002));break;case 9:wrong.input=wrong.mirror;break;
              case 10:wrong.output=static_cast<float*>(const_cast<void*>(wrong.mirror));break;
              case 11:wrong.output=static_cast<float*>(const_cast<void*>(wrong.input));break;
              case 12:wrong.mirror_bytes=SIZE_MAX;break;case 13:wrong.input_bytes=SIZE_MAX;break;default:wrong.output_bytes=SIZE_MAX;break;}
            refuse(&wrong,&r,true,&p);
        }
        for(unsigned i=0;i<9;++i) {
            auto wrong=pack;
            switch(i){case 0:wrong.source=nullptr;break;case 1:wrong.mirror=nullptr;break;case 2:--wrong.source_bytes;break;
              case 3:--wrong.mirror_bytes;break;case 4:wrong.source=ptr(0x10000001);break;
              case 5:wrong.mirror=ptr(0x30000008);break;case 6:wrong.mirror=const_cast<void*>(wrong.source);break;
              case 7:wrong.source_bytes=SIZE_MAX;break;default:wrong.mirror_bytes=SIZE_MAX;break;}
            const auto count=launches,q=queries;
            assert(lie_hip_qwen_q8_weight_tile_pack(&wrong,&p,expected_stream)==-1);
            assert(launches==count && queries==q);++refusals;
        }
        assert(lie_hip_qwen_q8_weight_tile_pack(nullptr,&p,expected_stream)==-1);
        assert(lie_hip_qwen_q8_weight_tile_pack(&pack,nullptr,expected_stream)==-1);
        refusals+=2;
        assert(lie_hip_qwen_q8_weight_tile_pack(&pack,&p,expected_stream)==0);
        assert(seen[0]==0x10000002 && seen[1]==0x30000000 && seen[2]==m*80);
        assert(lie_hip_qwen_q8_weight_tile(&b,&r,true,&p,expected_stream)==0);
        const std::array<std::uintptr_t,3> expected{0x30000000,0x50000004,0x70000004};assert(seen==expected);
        next_error=1;
        assert(lie_hip_qwen_q8_weight_tile_pack(&pack,&p,expected_stream)==-3);
        assert(lie_hip_qwen_q8_weight_tile(&b,&r,true,&p,expected_stream)==-3);
    }
    assert(launches==8 && queries==8);
    std::printf("{\"GPU_used\":false,\"shapes\":2,\"pre_enqueue_refusals\":%u,\"actual_entry_launches\":%u,\"ordinary_non_MTP_gate\":true,\"errors_preserved\":true}\n",refusals,launches);
}
