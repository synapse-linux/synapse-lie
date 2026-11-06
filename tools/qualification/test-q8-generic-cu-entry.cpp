// SPDX-License-Identifier: MIT
// Execute the actual probe enqueue against a recorder, with real C17 planners.
// This does not execute the kernel or validate unavailable device span lengths.
#include "q8-generic-cu-probe.h"
#include "q8-generic-cu-graph.h"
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
  unsigned accepted=0, refused=0, graph_accepted=0, graph_refused=0;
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
    lie_q8_generic_cu_binding binding{weights,input,output,
      static_cast<size_t>(r.m)*(r.k/32)*34,
      static_cast<size_t>(l.integers[2])*36,static_cast<size_t>(r.m)*4};
    auto pointers=l.pointers;
    auto integers=l.integers;
    void *arguments[]={&pointers[0],&pointers[1],&pointers[2],&pointers[3],
      &integers[0],&integers[1],&integers[2],&integers[3]};
    const uint32_t grid[]={l.grid.x,l.grid.y,l.grid.z};
    const uint32_t block[]={l.block.x,l.block.y,l.block.z};
    const auto graph=[&](const lie_q8_generic_cu_binding *io,
        void *const *args,size_t count,const uint32_t *g,const uint32_t *b,
        size_t lds,bool ordinary=true,unsigned arm=1) {
      return lie_q8_generic_cu_graph_node(io,&r,ordinary,arm,args,count,g,b,lds);
    };
    assert(graph(&binding,arguments,8,grid,block,0));++graph_accepted;
    assert(graph(&binding,arguments,8,grid,block,0,true,0));++graph_accepted;
    const auto graph_reject=[&](bool result) {assert(!result);++graph_refused;};
    graph_reject(graph(nullptr,arguments,8,grid,block,0));
    graph_reject(graph(&binding,nullptr,8,grid,block,0));
    graph_reject(graph(&binding,arguments,7,grid,block,0));
    graph_reject(graph(&binding,arguments,9,grid,block,0));
    graph_reject(graph(&binding,arguments,8,nullptr,block,0));
    graph_reject(graph(&binding,arguments,8,grid,nullptr,0));
    graph_reject(graph(&binding,arguments,8,grid,block,1));
    graph_reject(graph(&binding,arguments,8,grid,block,0,false));
    graph_reject(graph(&binding,arguments,8,grid,block,0,true,2));
    for(size_t i=0;i<8;++i) {
      void *saved=arguments[i];arguments[i]=nullptr;
      graph_reject(graph(&binding,arguments,8,grid,block,0));arguments[i]=saved;
      if(i<4) {
        const void *saved_pointer=pointers[i];pointers[i]=ptr(0x500000000);
        graph_reject(graph(&binding,arguments,8,grid,block,0));pointers[i]=saved_pointer;
      } else {
        integers[i-4]^=1u;graph_reject(graph(&binding,arguments,8,grid,block,0));integers[i-4]^=1u;
      }
    }
    for(size_t i=0;i<3;++i) {
      auto changed=binding;
      if(i==0)--changed.weight_bytes;
      else if(i==1)--changed.input_bytes;
      else --changed.output_bytes;
      graph_reject(graph(&changed,arguments,8,grid,block,0));
    }
    for(const auto &changed:std::array<lie_q8_generic_cu_binding,4>{{
      {input,input,output,binding.weight_bytes,binding.input_bytes,binding.output_bytes},
      {weights,input,static_cast<float *>(const_cast<void *>(weights)),binding.weight_bytes,binding.input_bytes,binding.output_bytes},
      {ptr(UINTPTR_MAX-1),input,output,binding.weight_bytes,binding.input_bytes,binding.output_bytes},
      {ptr(0x100000001),input,output,binding.weight_bytes,binding.input_bytes,binding.output_bytes}}})
      graph_reject(graph(&changed,arguments,8,grid,block,0));
    for(size_t i=0;i<3;++i) {
      uint32_t bad_grid[]={grid[0],grid[1],grid[2]};++bad_grid[i];
      uint32_t bad_block[]={block[0],block[1],block[2]};++bad_block[i];
      graph_reject(graph(&binding,arguments,8,bad_grid,block,0));
      graph_reject(graph(&binding,arguments,8,grid,bad_block,0));
    }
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
  std::printf("{\"passed\":true,\"GPU_used\":false,\"actual_recorded_graph_contracts\":%u,"
      "\"graph_or_span_refusals\":%u,\"eight_arguments_exact\":true}\n",graph_accepted,graph_refused);
}
