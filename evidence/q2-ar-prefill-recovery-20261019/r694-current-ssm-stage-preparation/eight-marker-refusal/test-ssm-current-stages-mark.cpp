// SPDX-License-Identifier: MIT
// CPU ownership test of the actual marker helper;not a GPU timer test.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>
struct Coordinate{size_t x=0,y=0;};
static Coordinate threadIdx,blockIdx,gridDim;
static uint64_t clock_tick=100;
static uint64_t wall_clock64(){return ++clock_tick;}
static void schedule(unsigned){}
#define __device__
#define __forceinline__ inline
#define __builtin_amdgcn_sched_barrier schedule
#include "ssm-current-issued-mark.hpp"
#undef __device__
#undef __forceinline__
#undef __builtin_amdgcn_sched_barrier
template<bool Explicit,bool RowOnly,unsigned Marks>
static uint64_t check(size_t tiles,size_t features){
 const size_t blocks=tiles*features,count=blocks*8*Marks;
 std::vector<uint64_t>words(count+32,UINT64_MAX);
 std::vector<unsigned char>seen(count,0);
 // Deliberately wrong built-in extent for ExplicitGrid:that path must use
 // the bounded value supplied by its private entry instead of hidden args.
 gridDim.x=Explicit?tiles+11:tiles;
 for(size_t y=0;y<features;++y)for(size_t x=0;x<tiles;++x)
 for(size_t tid=0;tid<256;++tid)for(unsigned mark=0;mark<Marks;++mark){
  blockIdx.x=RowOnly?y*tiles+x:x;blockIdx.y=RowOnly?99:y;threadIdx.x=tid;
  const size_t wave=(y*tiles+x)*8+tid/32,at=wave*Marks+mark;
  const auto before=words[16+at],tick=clock_tick;
  SsmCurrentIssuedStageMark<Marks,RowOnly,Explicit>(words.data()+16,mark,tiles);
  assert(clock_tick==tick+1);
  if(tid%32==0){assert(++seen[at]==1 && words[16+at]==tick+1);}
  else assert(words[16+at]==before);
 }
 for(auto n:seen)assert(n==1);
 for(size_t i=0;i<16;++i)assert(words[i]==UINT64_MAX && words[count+16+i]==UINT64_MAX);
 return count;
}
int main(){
 uint64_t coordinates=0;
 for(size_t tiles:{8u,9u,16u,17u}){
  coordinates+=check<false,false,3>(tiles,64);
  coordinates+=check<true,false,8>(tiles,64);
  coordinates+=check<false,true,3>(tiles,4);
 }
 std::printf("{\"GPU_used\":false,\"exact_owned_marker_coordinates\":%llu,\"legacy_grid_and_row_modes_preserved\":true,\"explicit_extent_overrides_wrong_builtin\":true,\"timer_calibrated\":false}\n",(unsigned long long)coordinates);
}
