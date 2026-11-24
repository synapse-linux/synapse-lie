// SPDX-License-Identifier: MIT
#include "../tools/qualification/hc-moe-stage-probe.h"
#include <bit>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <stdexcept>
struct dim3{unsigned x,y,z;};
struct hipKernelNodeParams{
 void* func;dim3 gridDim,blockDim;unsigned sharedMemBytes;void** kernelParams;void** extra;
};
extern "C" const void* lie_qualify_hc_moe_stages_kernel(bool v){
 return reinterpret_cast<void*>(v?0x2000:0x1000);
}
static uint64_t* stage_pointer(){return reinterpret_cast<uint64_t*>(0x30000000);}
#include "../tools/qualification/hc-moe-stage-graph.inc"
int main(){
 unsigned accepted=0,refused=0;
 for(unsigned v=0;v<2;++v){
  lie_hmn_binding b{};b.rows=2048;b.hidden=2560;b.used=10;b.parts=3;b.gate_stride=513;
  for(unsigned i=0;i<LIE_HMN_BUFFERS;++i)b.buffer[i].data=reinterpret_cast<void*>(uintptr_t(0x100000)*(i+1));
  b.buffer[LIE_HMN_NEXT]=b.buffer[LIE_HMN_INJECT];
  uintptr_t a[]={uintptr_t(b.buffer[0].data),uintptr_t(b.buffer[1].data),uintptr_t(b.buffer[2].data),uintptr_t(b.buffer[3].data),uintptr_t(b.buffer[4].data),513,10,uintptr_t(b.buffer[5].data),3,uintptr_t(b.buffer[6].data),uintptr_t(b.buffer[7].data),2560,std::bit_cast<unsigned>(1e-6f),uintptr_t(b.buffer[8].data),uintptr_t(b.buffer[9].data),uintptr_t(b.buffer[10].data),uintptr_t(stage_pointer())};
  void* arg[17];for(unsigned i=0;i<17;++i)arg[i]=a+i;
  hipKernelNodeParams p{const_cast<void*>(lie_qualify_hc_moe_stages_kernel(v)),{2048,1,1},{256,1,1},0,arg,nullptr};
  validate_stage_graph(p,b,v);++accepted;
  auto reject=[&](auto run){try{run();}catch(const std::runtime_error&){++refused;return;}assert(false);};
  for(unsigned i=0;i<(v?17u:16u);++i){
   a[i]^=1;reject([&]{validate_stage_graph(p,b,v);});a[i]^=1;
   void* saved=arg[i];arg[i]=nullptr;reject([&]{validate_stage_graph(p,b,v);});arg[i]=saved;
  }
  for(unsigned i=0;i<6;++i){auto bad=p;
   unsigned* d[]={&bad.gridDim.x,&bad.gridDim.y,&bad.gridDim.z,&bad.blockDim.x,&bad.blockDim.y,&bad.blockDim.z};
   ++*d[i];reject([&]{validate_stage_graph(bad,b,v);});
  }
  auto bad=p;bad.sharedMemBytes=1;reject([&]{validate_stage_graph(bad,b,v);});
  bad=p;bad.extra=arg;reject([&]{validate_stage_graph(bad,b,v);});
  bad=p;bad.kernelParams=nullptr;reject([&]{validate_stage_graph(bad,b,v);});
  bad=p;bad.func=const_cast<void*>(lie_qualify_hc_moe_stages_kernel(!v));reject([&]{validate_stage_graph(bad,b,v);});
 }
 std::printf("{\"GPU_used\":false,\"accepted_actual_graph_bindings\":%u,\"graph_refusals\":%u}\n",accepted,refused);
}
