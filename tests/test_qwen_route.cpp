// SPDX-License-Identifier: MIT
#include "lie/qwen_route.h"
#include "lie/gpu_scratch.h"
#include "reference/qwen_route_original.hpp"
#include "reference/qwen_route_adapter.hpp"
#include "reference/qwen_route_mmq_adapter.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace ref=lie::route_reference;
namespace adapter=lie::route_adapter;
static void require(bool ok,const char* what){if(!ok)throw std::runtime_error(what);}
static void state_equal(const ref::Executor& a,const lie_qwen_route_state& b){
 require(a.routed_max_rows_==b.max_rows && a.routed_n_tiles_==b.down_tiles &&
  a.routed_64_tiles_==b.tiles64 && a.routed_pair_offset_==b.pair_offset &&
  a.routed_pair_tiles_==b.pair_tiles && a.routed_pair_rows_==b.pair_rows &&
  a.routed_iq2_tail_tiles_==b.tail_tiles && a.routed_iq2_mixed_==b.mixed &&
  a.routed_tile_rows_==b.tile_rows && a.routed_tile_cols_==b.tile_cols,
  "original route state differs");
}
static void wrappers(){
 namespace mmq=lie::route_mmq_adapter;
 const float x=1;float out=0,other=0;const int32_t id=0;
 const lie_qwen_route_limits limits{91,48};
 auto *scratch=reinterpret_cast<lie_gpu_scratch*>(&out);
 for(auto fn:{mmq::lie_qwen_mmq_q8_0_moe_raw,mmq::lie_qwen_mmq_q4_K_moe_raw,
               mmq::lie_qwen_mmq_q5_1_moe_raw,mmq::lie_qwen_mmq_q5_K_moe_raw}){
  require(fn(scratch,&x,&x,&id,&out,320,2560,2048,512,10,nullptr,limits)==37,"raw wrapper status");
  require(mmq::call.arena_owner==scratch && mmq::call.limits.max_rows==91 && mmq::call.limits.tile_cols==48 &&
   mmq::call.input_k==0 && !mmq::call.pair && !mmq::call.pair_out &&
   mmq::call.tokens==2048 && mmq::call.experts==512 && mmq::call.used==10,
   "raw wrapper lost per-call limits or original operands");
 }
 require(mmq::lie_qwen_mmq_q2_K_moe_raw(scratch,&x,&x,&id,&out,2560,768,2048,512,1,nullptr,640,limits)==37,
  "Q2 wrapper status");
 require(mmq::call.arena_owner==scratch && mmq::call.input_k==640 && mmq::call.limits.max_rows==91,"logical Q2 width/limits/root");
 require(mmq::lie_qwen_mmq_iq2_xxs_moe_raw(scratch,&x,&x,&id,&out,640,2560,2048,512,10,nullptr,&x,&other,limits)==37,
  "IQ2 pair wrapper status");
 require(mmq::call.arena_owner==scratch && mmq::call.pair==&x && mmq::call.pair_out==&other && mmq::call.limits.tile_cols==48,
  "IQ2 pair lost limits or second output");
 require(mmq::lie_qwen_mmq_q4_K_moe_pair_unique(scratch,&x,&x,&x,&id,&out,&other,640,2560,2048,512,10,nullptr,limits)==37,
  "Q4 pair wrapper status");
 require(mmq::call.arena_owner==scratch && mmq::call.pair==&x && mmq::call.pair_out==&other && mmq::call.limits.tile_cols==48,
  "Q4 pair lost limits or second output");
 require(mmq::lie_qwen_mmq_q4_K_moe_pair_unique(scratch,&x,nullptr,&x,&id,&out,&other,640,2560,2048,512,10,nullptr,limits)==-1,
  "Q4 null-pair refusal changed");
}
static void mixed_pair_append() {
    constexpr int32_t sentinel = -77;
    constexpr auto wide = [](uint32_t value) {
        return std::bit_cast<int32_t>(value | UINT32_C(0x80000000));
    };
    const std::array<int32_t, 13> source{
        99, 11, 11 | (1 << 16), 19, 5, 11 | (4 << 16), 20,
        sentinel, sentinel, sentinel, sentinel, sentinel, sentinel};
    lie_qwen_route_state state{};
    state.mixed = true;
    state.pair_rows = 128;
    state.pair_offset = 1;
    state.pair_tiles = 3;
    state.tail_tiles = 3;
    auto map = source;
    size_t upload = 7;
    require(!lie_qwen_route_append_mixed_pair(map.data(), 12, &state, &upload) &&
            upload == 7 && map == source, "short mixed pair append changed data");
    map[3] = 7;
    auto invalid = map;
    require(!lie_qwen_route_append_mixed_pair(map.data(), map.size(), &state, &upload) &&
            upload == 7 && map == invalid, "unordered mixed pair append changed data");
    map = source;
    require(lie_qwen_route_append_mixed_pair(map.data(), map.size(), &state, &upload) &&
            upload == map.size(), "mixed pair append failed");
    constexpr std::array<int32_t, 6> expected{
        5, wide(11), wide(11 | (1 << 16)), 11 | (4 << 16), wide(19), 20};
    require(std::equal(source.begin(), source.begin()+7, map.begin()) &&
            std::equal(expected.begin(), expected.end(), map.begin()+7),
            "mixed pair order or preservation differs");
}
int main(){try{
 mixed_pair_append();
 size_t cases=0,mixed_cases=0,wide_cases=0,tail_cases=0,empty_cases=0;
 for(uint32_t experts:{1u,2u,8u,16u,64u,512u})
  for(uint32_t used:{1u,std::min(experts,4u),std::min(experts,10u)})
   for(uint32_t tokens:{1u,2u,7u,16u,63u,64u,65u,127u,128u,129u,255u,512u,
                        1023u,1024u,1025u,2048u,4096u,8192u,8193u,16384u})
    for(unsigned distribution=0;distribution<4;++distribution)
     for(bool mixed:{false,true}){
      std::vector<uint32_t> counts(experts);
      if(distribution==1){for(uint32_t e=0;e<used;++e)counts[e]=tokens;}
      if(distribution==2){uint32_t slots=tokens*used;for(uint32_t e=0;e<experts;++e)counts[e]=slots/experts+(e<slots%experts);}
      if(distribution==3){for(uint32_t t=0;t<tokens;++t)for(uint32_t u=0;u<used;++u)++counts[(t*17u+u)%experts];}
      const size_t capacity=3*ref::RoutedTileCapacity(size_t(tokens)*used,{experts,used});
      require(capacity==3*lie_qwen_route_capacity(size_t(tokens)*used,experts),"capacity changed");
      std::vector<int32_t> expected(capacity+8,-77),actual(capacity+8,-77);
      ref::Executor old{{experts,used},counts.data(),expected.data()};
      adapter::Executor next{{experts,used},counts.data(),actual.data()};
      ref::events=adapter::events=ref::uploads=adapter::uploads=0;
      ref::uploaded_bytes=adapter::uploaded_bytes=0;
      std::string old_error,new_error;
      bool ok=old.RouteHints(tokens,&old_error,mixed);
      require(ok==next.RouteHints(tokens,&new_error,mixed),"adapter refusal changed");
      require(ref::events==1 && adapter::events==1,"count-readback fence changed");
      if(!ok){require(old_error==new_error,"refusal diagnostic changed");continue;}
      state_equal(old,next.route_);
      require(expected==actual,"map descriptor order/encoding changed");
      require(ref::uploads==adapter::uploads && ref::uploaded_bytes==adapter::uploaded_bytes,
       "map upload changed");
      const size_t upload=adapter::uploaded_bytes/sizeof(int32_t);
      require(upload<=capacity,"map upload exceeds admitted capacity");
      old.RoutedHints({experts},tokens);
      auto a=next.RoutedHints({experts},tokens);
      require(a.max_rows==ref::limits.rows && a.tile_cols==ref::limits.cols,"MMQ limits changed");
      mixed_cases+=next.route_.mixed;wide_cases+=next.route_.pair_rows==128;
      tail_cases+=next.route_.tail_tiles>0;empty_cases+=upload==0;
      // Smaller destination must fail atomically, before any map publication.
      if(upload){lie_qwen_route_state state=next.route_,saved=state;
       size_t written=123;std::vector<int32_t> untouched(capacity+8,-88);
       require(!lie_qwen_route_prepare(counts.data(),experts,tokens,used,mixed,
        untouched.data(),upload-1,&state,&written),"short map accepted");
       require(written==123 && std::memcmp(&state,&saved,sizeof(state))==0 &&
        std::all_of(untouched.begin(),untouched.end(),[](int32_t v){return v==-88;}),"failed map published state");
      }
      ++cases;
     }
 // Exact old no-matrix and failed-fence reset, including preserved stale fields.
 std::vector<uint32_t> counts{128,128};std::vector<int32_t> a(128),b(128);
 ref::Executor old{{2,2},counts.data(),a.data()};
 adapter::Executor next{{2,2},counts.data(),b.data()};
 require(old.RouteHints(128,nullptr,false)&&next.RouteHints(128,nullptr,false),"reset seed");
 for(bool matrix:{false,true}){
  ref::matrix=adapter::matrix=matrix;ref::event_error=adapter::event_error=1;
  require(old.RouteHints(128,nullptr,false)==next.RouteHints(128,nullptr,false),"early failure changed");
  state_equal(old,next.route_);
  old.RoutedHints({2},128);auto limits=next.RoutedHints({2},128);
  require(limits.max_rows==ref::limits.rows && limits.tile_cols==ref::limits.cols,"fallback limits changed");
 }
 ref::matrix=adapter::matrix=true;ref::event_error=adapter::event_error=0;
 // Limits are values owned by each call, so another executor cannot overwrite them.
 lie_qwen_route_state first{},second{};first.max_rows=123;first.tile_cols=64;
 second.max_rows=27;second.tile_cols=16;
 auto first_call=lie_qwen_route_limits_make(&first,2048,10,512);
 auto second_call=lie_qwen_route_limits_make(&second,2048,10,512);
 require(first_call.max_rows==123 && first_call.tile_cols==64 && second_call.max_rows==27 &&
  second_call.tile_cols==16,"cross-executor hint interference");
 for(uint32_t t:{1u,64u,127u,1024u,8192u,16384u})for(uint32_t e:{0u,1u,8u,512u})for(uint32_t u:{1u,4u,10u}){
  lie_qwen_route_state state{};auto limits=lie_qwen_route_limits_make(&state,t,u,e);
  require(limits.max_rows==int32_t(t)&&limits.tile_cols==ref::RoutedTileCols(t,u,e),"fallback width policy changed");
  ++cases;
 }
 require(lie_qwen_route_tile_cols(nullptr,0)==0 && lie_qwen_route_capacity(SIZE_MAX,512)==0,
  "invalid/overflow capacity");
 wrappers();
 require(mixed_cases&&wide_cases&&tail_cases&&empty_cases,"missing map coverage");
 std::cout<<"original_route_cases="<<cases<<" mixed="<<mixed_cases<<" wide="<<wide_cases
  <<" tail="<<tail_cases<<" empty="<<empty_cases<<" mmq_wrappers=7 gpu_execution=false\n";
 return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
