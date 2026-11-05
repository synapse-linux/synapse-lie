// SPDX-License-Identifier: MIT
// CPU recording of the real specialized and retained fallback entries.
// Derived from test-attention-qk-entry.cpp; no GPU/model execution.
#include "attention-chunk2048.h"
#include "attention-qk-tagged.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
using __half=std::uint16_t;
using hipStream_t=void*;
struct dim3 {unsigned x,y,z;dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace lie::qwen_hip::attention {
constexpr unsigned kWmmaKeys=16;
template<unsigned Q,unsigned K,bool Pack,bool Late>
void WmmaQkTaggedAttentionKernel(const float*,const float*,const __half*,
    const __half*,const unsigned*,unsigned,float*,unsigned,unsigned,unsigned) {}
template<unsigned Q,unsigned K,bool Pack,bool Late>
void WmmaTaggedChunk2048Kernel(const float*,const float*,const __half*,
    const __half*,const unsigned*,unsigned,float*,unsigned,unsigned,unsigned) {}
}
using Kernel=void(*)(const float*,const float*,const __half*,const __half*,const unsigned*,unsigned,float*,unsigned,unsigned,unsigned);
static unsigned launches,queries,specialized,fallback;static int next_error;
static lie_diag_attention_query_group_view expected;
static void *stream;
static void record(Kernel kernel,dim3 grid,dim3 block,unsigned lds,void *ordered,
    const float*q,const float*g,const __half*k,const __half*v,const unsigned*mask,
    unsigned pitch,float*out,unsigned start,unsigned rows,unsigned first) {
    using namespace lie::qwen_hip::attention;
    lie_diag_attention_query_group_plan p{};
    assert(lie_diag_attention_query_group_plan_make(&expected,4,&p));
    const bool fixed=expected.rows==2048&&!expected.last_only;
    const Kernel want=fixed?(p.native.late_v?WmmaTaggedChunk2048Kernel<4,16,true,true>:
        WmmaTaggedChunk2048Kernel<4,16,true,false>):
        (p.native.late_v?WmmaQkTaggedAttentionKernel<4,16,true,true>:
        WmmaQkTaggedAttentionKernel<4,16,true,false>);
    if(fixed)++specialized;else ++fallback;
    assert(kernel==want && grid.x==p.native.launch.x && grid.y==2 && grid.z==1);
    assert(block.x==256 && block.y==1 && block.z==1 && lds==0 && ordered==stream);
    assert(q==expected.q && g==expected.gate && k==expected.k && v==expected.v &&
        mask==expected.mask && pitch==expected.mask_words && out==expected.out &&
        start==expected.start_pos && rows==expected.rows && first==p.native.first_query_group);
    ++launches;
}
static int error(){++queries;return next_error;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) record(kernel,grid,block,shared,stream,__VA_ARGS__)
#define lie_diag_attention_qk_prune_submit lie_diag_attention_qk_tagged_submit
#define WmmaQkPrunedAttentionKernel WmmaQkTaggedAttentionKernel
#include "attention-qk-prune-entry.inc"
#undef WmmaQkPrunedAttentionKernel
#undef lie_diag_attention_qk_prune_submit
#include "attention-chunk2048-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError
static lie_diag_attention_query_group_view view(unsigned rows,unsigned start,bool last) {
    const auto ptr=[](std::uintptr_t v){return reinterpret_cast<void*>(v);};
    lie_diag_attention_query_group_view v{};
    v.q=static_cast<float*>(ptr(0x1000000000));v.gate=static_cast<float*>(ptr(0x2000000000));
    v.k=ptr(0x3000000000);v.v=ptr(0x4000000000);v.mask=static_cast<unsigned*>(ptr(0x5000000000));
    v.out=static_cast<float*>(ptr(0x6000000000));
    v.q_bytes=v.gate_bytes=v.out_bytes=std::size_t(rows)*24*256*4;
    v.k_bytes=v.v_bytes=std::size_t(start+rows)*2*256*2;
    v.mask_bytes=std::size_t(rows)*2050*4;v.rows=rows;v.start_pos=start;
    v.mask_words=2050;v.last_only=last;return v;
}
int main() {
    unsigned refused=0;
    stream=reinterpret_cast<void*>(0x7000000000);
    for(unsigned rows:{1u,3u,7u,17u,2048u})for(unsigned start:{0u,6144u,65535u,65536u,129024u,260096u})for(bool last:{false,true}) {
        expected=view(rows,start,last);next_error=0;
        assert(lie_diag_attention_chunk2048_submit(&expected,stream)==0);
        next_error=1;assert(lie_diag_attention_chunk2048_submit(&expected,stream)==-3);
    }
    expected=view(7,8192,false);
    auto refuse=[&](const lie_diag_attention_query_group_view*v){
        const auto before=launches,q=queries;
        assert(lie_diag_attention_chunk2048_submit(v,stream)==-1);
        assert(launches==before && queries==q);++refused;
    };
    refuse(nullptr);
    for(unsigned i=0;i<26;++i) {
        auto bad=expected;
        switch(i) {
          case 0:bad.rows=0;break;case 1:bad.rows=2049;break;
          case 2:bad.start_pos=UINT32_MAX;break;case 3:bad.mask_words=1;break;
          case 4:bad.mask_words=2051;break;case 5:bad.q=nullptr;break;
          case 6:bad.k=nullptr;break;case 7:bad.v=nullptr;break;
          case 8:bad.mask=nullptr;break;case 9:bad.out=nullptr;break;
          case 10:--bad.q_bytes;break;case 11:--bad.k_bytes;break;
          case 12:--bad.v_bytes;break;case 13:--bad.mask_bytes;break;
          case 14:--bad.out_bytes;break;case 15:--bad.gate_bytes;break;
          case 16:bad.out=const_cast<float*>(bad.q);break;
          case 17:bad.out=const_cast<float*>(bad.gate);break;
          case 18:bad.out=static_cast<float*>(const_cast<void*>(bad.k));break;
          case 19:bad.out=static_cast<float*>(const_cast<void*>(bad.v));break;
          case 20:bad.out=reinterpret_cast<float*>(const_cast<unsigned*>(bad.mask));break;
          case 21:bad.q_bytes=SIZE_MAX;break;case 22:bad.out_bytes=SIZE_MAX;break;
          case 23:bad.mask=reinterpret_cast<const unsigned*>(UINTPTR_MAX-3);break;
          case 24:bad.q=reinterpret_cast<const float*>(reinterpret_cast<std::uintptr_t>(bad.q)+4);break;
          default:bad.k=reinterpret_cast<const void*>(reinterpret_cast<std::uintptr_t>(bad.k)+2);break;
        }
        refuse(&bad);
    }
    assert(launches==120 && queries==120 && refused==27);
    assert(specialized==12 && fallback==108);
    auto alias=view(2048,6144,false);
    assert(lie_diag_attention_chunk2048_plan_make(&alias,nullptr)==-1);
    std::printf("{\"GPU_used\":false,\"actual_entry_launches\":%u,\"pre_enqueue_refusals\":%u,\"early_late_and_partial_last_rows\":true,\"specialized_launches\":12,\"unchanged_fallback_launches\":108,\"enqueue_error_preserved\":true}\n",launches,refused);
}
