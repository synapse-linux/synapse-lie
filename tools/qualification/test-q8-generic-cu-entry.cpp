// SPDX-License-Identifier: MIT
// Execute the actual probe enqueue against a recorder, with real C17 planners.
// This does not execute the kernel or validate unavailable device span lengths.
#include "q8-generic-cu-probe.h"
#include "lie/qwen_q8_planar.h"
#include <array>
#include <cassert>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <vector>
struct block_q8_1 {};
using hipStream_t = void *;
struct dim3 {
  unsigned x, y, z;
  explicit dim3(unsigned a=1, unsigned b=1, unsigned c=1):x(a),y(b),z(c){}
};
namespace lie::qwen_hip::vector {
template<int, bool, int, bool, bool, bool, int, bool>
inline constexpr unsigned mul_mat_vec_q8_generic_cu = 53;
}
struct Launch {
  unsigned symbol;
  dim3 grid, block;
  void *stream;
  std::array<const void *, 4> pointers;
  std::array<unsigned, 4> integers;
};
static std::vector<Launch> launches;
static unsigned queries;
static bool failed;
static void record(unsigned symbol, dim3 grid, dim3 block, unsigned lds,
    void *stream, const void *w, const void *g, const void *x, float *y,
    unsigned k, unsigned m, unsigned stride, unsigned tokens) {
  assert(lds == 0);
  launches.push_back({symbol,grid,block,stream,{w,g,x,y},{k,m,stride,tokens}});
}
static int error() { ++queries; return failed ? 1 : 0; }
constexpr int hipSuccess = 0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "q8-generic-cu-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError
int main() {
  const auto ptr=[](uintptr_t n){return reinterpret_cast<void *>(n);};
  const auto *weights=ptr(0x100000000), *input=ptr(0x200000000);
  auto *output=static_cast<float *>(ptr(0x300000000));
  unsigned accepted=0, refused=0;
  // Six reached generic shapes plus three numerical corners; not benchmark data.
  const std::array<std::array<unsigned,2>,9> shapes{{
    {2560,6144},{2560,640},{2560,2560},{10240,2560},{512,2560},{128,2560},
    {13,96},{1,32},{17,544}}};
  for (const auto &shape:shapes) for (void *stream:{ptr(0x70000000),static_cast<void *>(nullptr)}) {
    lie_qwen_dense_request r{LIE_GGUF_Q8_0,shape[1],shape[0],1,false,0};
    launches.clear();queries=0;failed=false;
    assert(lie_qualify_q8_generic_cu(weights,input,output,&r,true,stream)==0);
    assert(launches.size()==1 && queries==1);++accepted;
    const auto &l=launches.front();
    assert(l.symbol==53 && l.grid.x==r.m && l.grid.y==1 && l.grid.z==1);
    assert(l.block.x==32 && l.block.y==1 && l.block.z==1 && l.stream==stream);
    assert((l.pointers==std::array<const void *,4>{weights,nullptr,input,output}));
    assert((l.integers==std::array<unsigned,4>{r.k,r.m,((r.k+511)/512)*16,1}));
    const auto reject=[&](const lie_qwen_dense_request *bad,bool ordinary,
                          const void *w,const void *x,float *y) {
      const auto count=launches.size(), q=static_cast<size_t>(queries);
      assert(lie_qualify_q8_generic_cu(w,x,y,bad,ordinary,stream)==-1);
      assert(launches.size()==count && queries==q);++refused;
    };
    reject(nullptr,true,weights,input,output);
    reject(&r,false,weights,input,output);
    reject(&r,true,nullptr,input,output);
    reject(&r,true,weights,nullptr,output);
    reject(&r,true,weights,input,nullptr);
    auto bad=r;bad.prefill=true;reject(&bad,true,weights,input,output);
    for (unsigned n:{0u,2u,8u,32u,UINT_MAX}) {
      bad=r;bad.rows=n;reject(&bad,true,weights,input,output);
    }
    for (unsigned type:{0u,1u,2u,10u,12u,16u,UINT_MAX}) {
      bad=r;bad.storage_type=type;reject(&bad,true,weights,input,output);
    }
    for (unsigned k:{0u,1u,31u,33u,UINT_MAX,static_cast<unsigned>(INT_MAX)+1u}) {
      bad=r;bad.k=k;reject(&bad,true,weights,input,output);
    }
    for (unsigned m:{0u,UINT_MAX,static_cast<unsigned>(INT_MAX)+1u}) {
      bad=r;bad.m=m;reject(&bad,true,weights,input,output);
    }
    bad=r;bad.m=INT_MAX;bad.k=64;reject(&bad,true,weights,input,output);
    for (const auto &excluded:std::array<std::array<unsigned,2>,5>{{
        {16384,2560},{13312,2560},{248320,2560},{320,10240},{4,10240}}}) {
      bad=r;bad.m=excluded[0];bad.k=excluded[1];
      reject(&bad,true,weights,input,output);
    }
    queries=0;failed=true;
    assert(lie_qualify_q8_generic_cu(weights,input,output,&r,true,stream)==-3);
    assert(queries==1 && launches.size()==2);failed=false;
  }
  std::printf("{\"passed\":true,\"GPU_used\":false,\"actual_eight_argument_entries\":%u,"
      "\"pre_enqueue_refusals\":%u,\"real_C17_planners\":true,"
      "\"borrowed_streams\":true,\"launch_error_preserved_no_retry\":true}\n",accepted,refused);
}
