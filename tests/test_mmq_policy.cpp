// SPDX-License-Identifier: MIT
#include "lie/quantized_matrix.h"
#include "reference/mmq_policy_original.hpp"
#include <iostream>
#include <cstring>
#include <array>
namespace ref=lie::mmq_reference;
static void require(bool ok,const char *s){if(!ok)throw std::runtime_error(s);}
template<ref::ggml_type type>
static void selection(size_t &cases){
 for(unsigned caps:{0u,1u,2u,3u,4u})for(uint32_t warp:{32u,64u})
  for(uint32_t y:{32u,64u,128u})for(uint32_t ncw:{1u,2u,4u})
   for(size_t memory:{size_t(16384),size_t(32768),size_t(65536)})
    for(uint32_t columns:{1u,7u,8u,9u,15u,16u,17u,63u,64u,65u,128u,1024u,2048u})
     for(int32_t requested:{0,8,16,24,32,48,64,80,128}){
      // The retained numerical family compiles Y64/NCW1. Other metadata
      // constants exercise the public planner separately below.
      if(y!=64 || ncw!=1)continue;
      lie_mmq_device d{warp,20,y,ncw,memory,bool(caps&1),bool(caps&2),bool(caps&4)};
      ref::infos.devices[0]={int(caps),20,int(warp),memory};
      ref::mmq_args args{};args.type_x=type;args.ncols_max=columns;args.mmq_x_request=requested;
      ref::ggml_backend_hip_context context;
      ref::selected=0;bool original=true;
      try{ref::mul_mat_q_case<type>(context,args,nullptr);}catch(const std::runtime_error&){original=false;}
      int selected=ref::selected;
      lie_mmq_tile_plan p{},saved=p;bool next=lie_mmq_tile_select(type,columns,requested,&d,&p);
      require(original==next,"width refusal changed");
      if(!next){require(std::memcmp(&saved,&p,sizeof(p))==0,"failed selection published");continue;}
      require(p.columns==uint32_t(selected) && p.rows==uint32_t(ref::get_mmq_y_host(caps)) &&
       p.waves==uint32_t(ref::mmq_get_nwarps_host(caps,warp)),"original width/waves differ");
      require(p.shared_bytes==ref::mmq_get_nbytes_shared<type>(p.columns,p.rows,caps,warp,p.waves),
       "selected LDS footprint changed");
      ref::selected=0;ref::actual_mul_mat_q_case<type>(context,args,nullptr);
      require(ref::selected==selected,"actual typed selector differs");
      ++cases;
     }
}
int main(){try{
 size_t shared_cases=0,select_cases=0,grid_cases=0;
 const std::array<uint32_t,21> types{2,3,6,7,8,10,11,12,13,14,16,17,18,19,20,21,22,23,39,40,41};
 for(uint32_t type:types)for(uint32_t x=8;x<=128;x+=8)for(uint32_t y:{32u,64u,128u})
  for(uint32_t warp:{32u,64u})for(uint32_t waves:{2u,4u,8u,16u,32u})for(bool matrix:{false,true}){
   size_t actual=0;require(lie_mmq_shared_bytes(type,x,y,warp,waves,matrix,&actual),"valid LDS refused");
   auto expected=ref::shared_original(static_cast<ref::ggml_type>(type),x,y,matrix?1:0,warp,waves);
   require(actual==expected,"encoded-format LDS bytes differ");++shared_cases;
  }
 selection<ref::GGML_TYPE_Q5_1>(select_cases);selection<ref::GGML_TYPE_Q8_0>(select_cases);
 selection<ref::GGML_TYPE_Q2_K>(select_cases);selection<ref::GGML_TYPE_Q4_K>(select_cases);
 selection<ref::GGML_TYPE_Q5_K>(select_cases);selection<ref::GGML_TYPE_IQ2_XXS>(select_cases);
 for(unsigned caps:{0u,1u,2u,4u})for(uint32_t warp:{32u,64u})
  for(uint32_t units:{1u,20u,40u})for(uint32_t rows:{1u,63u,64u,65u,128u,255u,640u,2560u})
   for(uint32_t columns:{1u,16u,64u,128u,2048u})for(uint32_t bound:{0u,1u,17u,4096u})
    for(uint32_t channels:{1u,2u,288u,512u})for(uint32_t channels_x:{1u,channels})
     for(uint32_t samples:{1u,2u})for(uint32_t samples_x:{1u,samples})for(bool stream:{false,true}){
     lie_mmq_device d{warp,units,64,1,65536,bool(caps&1),bool(caps&2),bool(caps&4)};
     lie_mmq_tile_plan t;require(lie_mmq_tile_select(8,columns,0,&d,&t),"grid seed tile refused");
     ref::infos.devices[0]={int(caps),int(units),int(warp),65536};
     ref::mmq_args a{};a.type_x=ref::GGML_TYPE_Q8_0;a.nrows_x=rows;a.ncols_max=columns;
     a.ncols_grid_max=bound;a.nchannels_x=channels_x;a.nchannels_y=channels;
     a.nsamples_x=samples_x;a.nsamples_y=samples;a.use_stream_k=stream;
     auto expected=ref::geometry_original(a,t.columns,80);
     lie_mmq_grid_request request{rows,columns,bound,channels_x,channels,samples_x,samples,80,stream};
     lie_mmq_grid_plan actual;
     require(lie_mmq_grid_make(&request,&t,units,&actual),"valid original grid refused");
     require(actual.tiled.x==expected.tiled.x && actual.tiled.y==expected.tiled.y &&
      actual.tiled.z==expected.tiled.z && actual.block_x==expected.block_x && actual.block_y==expected.block_y &&
      actual.channel_ratio==expected.channel_ratio && actual.sample_ratio==expected.sample_ratio &&
      actual.column_tiles==expected.column_tiles && actual.need_row_check==expected.need_row_check &&
      actual.stream.x==expected.stream.x && actual.stream.y==expected.stream.y && actual.stream.z==expected.stream.z &&
      actual.fixup.x==expected.fixup.x && actual.fixup.y==expected.fixup.y && actual.fixup.z==expected.fixup.z &&
      actual.fixup_block_y==expected.fixup_block_y && actual.fixup_needed==expected.fixup_needed &&
      actual.fixup_bytes==expected.fixup_bytes && actual.fixup_floats==expected.fixup_floats,"original grid/fixup differs");
     ++grid_cases;
    }
 // Invalid metadata must refuse without publishing partial output.
 size_t bytes=123;require(!lie_mmq_shared_bytes(0,16,64,32,4,true,&bytes)&&bytes==123,"unsupported storage published");
 lie_mmq_device d{32,20,64,1,65536,true,false,false};lie_mmq_tile_plan t;
 require(lie_mmq_tile_select(8,2048,0,&d,&t),"invalid-case seed");
 lie_mmq_grid_request invalid{2560,2048,0,1,512,1,1,UINT32_MAX,true};
 lie_mmq_grid_plan g{},saved=g;require(!lie_mmq_grid_make(&invalid,&t,20,&g)&&std::memcmp(&g,&saved,sizeof(g))==0,
  "stream-K kbc overflow was not refused atomically");
 for(uint32_t y:{32u,64u,128u})for(uint32_t ncw:{1u,2u,4u}){
  d.wmma_rows=y;d.wmma_column_waves=ncw;
  require(lie_mmq_tile_select(8,2048,0,&d,&t)&&t.rows==y&&t.waves==(y/16)*ncw,
   "compiled WMMA constants not propagated");
 }
 std::cout<<"shared_layout_cases="<<shared_cases<<" original_selector_cases="<<select_cases
  <<" original_grid_cases="<<grid_cases<<" gpu_execution=false\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
