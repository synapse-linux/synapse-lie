// SPDX-License-Identifier: MIT
// Execute the actual private enqueue code with a CPU-only launch recorder.
#if defined(LIE_TEST_SSM_Q8_TOKEN_BUFFER)
#include "ssm-q8-token-buffer-probe.h"
#else
#include "ssm-input-buffer-probe.h"
#endif
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

struct __half {};
using hipStream_t=void *;
struct dim3 { unsigned x,y,z; explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
namespace lie::qwen_hip::f16_projection {
template<int Mode> inline constexpr int DenseF16SsmQ8AddressKernel=11+Mode;
template<int Unused=0> inline constexpr int DenseF16SsmInputBufferKernel=14;
template<int Unused=0> inline constexpr int DenseF16SsmQ8TokenBufferKernel=14;
inline constexpr int SsmConvBoundaryKernel=19;
struct AttentionProjectionOutput { std::array<uint64_t,9> words; };
static_assert(sizeof(AttentionProjectionOutput)==72);
}
struct Launch { int kernel;dim3 grid,block;void *stream;std::vector<uintptr_t> args; };
static std::vector<Launch> launches;
static unsigned queries,failed_query,attention_frames;
template<class T> static uintptr_t argument(T value) {
  if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(value);
  else if constexpr(std::is_integral_v<T>)return static_cast<uintptr_t>(value);
  else {
    static_assert(std::is_same_v<T,lie::qwen_hip::f16_projection::AttentionProjectionOutput>);
    for(auto word:value.words)assert(word==0);
    ++attention_frames;return 0;
  }
}
template<class... T> static void record(int kernel,dim3 grid,dim3 block,unsigned lds,void *stream,T... args) {
  assert(lds==0);launches.push_back({kernel,grid,block,stream,{argument(args)...}});
}
constexpr int hipSuccess=0;
static int error() { return ++queries==failed_query?1:0; }
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#if defined(LIE_TEST_SSM_Q8_TOKEN_BUFFER)
#include "ssm-q8-token-buffer-entry.inc"
#else
#include "ssm-input-buffer-entry.inc"
#endif
#undef hipGetLastError
#undef hipLaunchKernelGGL

int main() {
  const auto ptr=[](uintptr_t v){return reinterpret_cast<void *>(v);};
  const std::array<uintptr_t,6> base{0x100000000ULL,0x200000000ULL,0x300000000ULL,0x400000000ULL,0x500000000ULL,0x600000000ULL};
#if defined(LIE_TEST_SSM_Q8_TOKEN_BUFFER)
  const auto entries=std::array{lie_qualify_ssm_q8_token_buffer_parent,lie_qualify_ssm_q8_token_buffer_candidate};
#else
  const auto entries=std::array{lie_qualify_ssm_input_buffer_parent,lie_qualify_ssm_input_buffer_candidate};
#endif
  void *stream=ptr(0x70000000);
  unsigned valid=0,refusals=0,sticky=0;
  for(unsigned mode=0;mode<2;++mode)
    for(unsigned phase=0;phase<16;phase+=2)
      for(uint32_t n:{1024u,1025u,1055u,1056u,2047u,2048u,2049u,8192u}) {
        auto raw=base;raw[0]+=phase;
        auto call=[&](const auto &p,uint32_t rows,uint32_t m,uint32_t k,uint32_t nc,uint32_t taps){
          return entries[mode](ptr(p[0]),ptr(p[1]),static_cast<const float *>(ptr(p[2])),
            static_cast<const float *>(ptr(p[3])),static_cast<float *>(ptr(p[4])),
            static_cast<float *>(ptr(p[5])),rows,m,k,nc,taps,stream);
        };
        launches.clear();queries=failed_query=attention_frames=0;
        assert(call(raw,n,16384,2560,10240,4));
        assert(queries==2 && launches.size()==2 && attention_frames==1);
        const auto &a=launches[0];const auto &b=launches[1];
        unsigned tile=128,threads=256;
#if defined(LIE_TEST_SSM_Q8_TOKEN_BUFFER)
        if(mode){tile=256;threads=512;}
#endif
        assert(a.kernel==(mode?14:13) && a.grid.x==(n+tile-1)/tile && a.grid.y==64 && a.grid.z==1);
        assert(a.block.x==threads && a.block.y==1 && a.block.z==1 && a.stream==stream);
        assert((a.args==std::vector<uintptr_t>{raw[0],raw[1],raw[4],n,16384,2560,0,0,0,raw[2],raw[5],0}));
        assert(b.kernel==19 && b.grid.x==40 && b.grid.y==(n+31)/32 && b.grid.z==3);
        assert(b.block.x==256 && b.block.y==1 && b.block.z==1 && b.stream==stream);
        assert((b.args==std::vector<uintptr_t>{raw[4],raw[2],raw[3],raw[5],n,10240,16384}));++valid;
        auto refuse=[&](const auto &p,uint32_t rows,uint32_t m,uint32_t k,uint32_t nc,uint32_t taps){
          const auto size=launches.size();const auto q=queries;
          assert(!call(p,rows,m,k,nc,taps) && launches.size()==size && queries==q);++refusals;
        };
        for(unsigned i=0;i<6;++i) {
          auto bad=raw;bad[i]=0;refuse(bad,n,16384,2560,10240,4);
          bad=raw;++bad[i];refuse(bad,n,16384,2560,10240,4);
        }
        // Immutable coefficients cannot overlap a write target; both arms
        // enforce the same stronger borrowed-span contract before enqueue.
        for (unsigned dst=0;dst<6;++dst)for(unsigned src=0;src<6;++src)if(dst!=src) {
          auto alias=raw;alias[dst]=raw[src]&~uintptr_t(15);
          refuse(alias,n,16384,2560,10240,4);
        }
        auto bad=raw;bad[0]=UINTPTR_MAX-1;refuse(bad,n,16384,2560,10240,4);
        refuse(raw,0,16384,2560,10240,4);refuse(raw,1023,16384,2560,10240,4);
        refuse(raw,8193,16384,2560,10240,4);refuse(raw,n,13312,2560,10240,4);
        refuse(raw,n,16384,2048,10240,4);refuse(raw,n,16384,2560,10239,4);
        refuse(raw,n,16384,2560,10240,3);
        for(unsigned failure:{1u,2u}) {
          launches.clear();queries=0;failed_query=failure;
          assert(!call(raw,n,16384,2560,10240,4) && launches.size()==failure && queries==failure);++sticky;
        }
      }
  std::printf("{\"GPU_used\":false,\"matched_entries\":2,\"valid_shape_alignment_arms\":%u,\"pre_enqueue_refusals\":%u,\"sticky_failure_checks\":%u,\"explicit_kernel_arguments\":12,\"kernarg_bytes\":160}\n",valid,refusals,sticky);
}
