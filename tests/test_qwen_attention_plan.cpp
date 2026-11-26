// SPDX-License-Identifier: MIT
#include "lie/qwen_attention.h"
#include "lie/qwen_indexer.h"
#include "reference/qwen_attention_launch.hpp"
#include <cstdio>
#include <cstring>
#include <stdexcept>
namespace ref=lie::attention_reference;
#define CHECK(x) do {if(!(x)){std::fprintf(stderr,"Attention plan failed at %d: %s\n",__LINE__,#x);return 1;}}while(0)
static bool grid(const lie_qwen_launch_grid& actual,const ref::Launch& old) {
 return actual.x==old.grid.x&&actual.y==old.grid.y&&actual.z==old.grid.z&&
     actual.threads==old.block.x&&old.block.y==1&&old.block.z==1;
}
int main() {
 lie_qwen_attention_plan plan;lie_qwen_indexer_plan index;
 unsigned comparisons=0;
 for(unsigned rows:{1u,1023u,1024u,2048u})
  for(unsigned max_batch:{1023u,1024u,2048u})
   for(unsigned k:{2560u,2561u})for(unsigned m:{13312u,13311u})
    for(unsigned heads:{24u,23u})for(unsigned kv:{2u,1u})
     for(bool ready:{false,true})for(bool prefill:{false,true}) {
      lie_qwen_fused_qkv_request r{{LIE_GGUF_Q8_0,k,m,rows,prefill,2560},
          max_batch,heads,kv,256,64,ready};
      lie_qwen_dense_route route{};
      const bool f16=lie_qwen_dense_route_make(&r.matrix,&route,nullptr)==LIE_OK &&
          route==LIE_QWEN_DENSE_Q8_F16;
      const bool original=!ready && rows>=1024 && rows<=max_batch && f16 &&
          m==13312 && k==2560 && heads==24 && kv==2;
      CHECK(lie_qwen_attention_fused_qkv_select(&r)==original);
      ++comparisons;
     }
 CHECK(!lie_qwen_attention_fused_qkv_select(nullptr));
 lie_qwen_fused_qkv_request other{{LIE_GGUF_Q8_0,2560,13312,1024,true,2560},
     1024,24,2,256,64,false};
 CHECK(lie_qwen_attention_fused_qkv_select(&other));
 other.rotary_dim=63;CHECK(!lie_qwen_attention_fused_qkv_select(&other));
 other.rotary_dim=64;other.matrix.max_half_cols=2559;
 CHECK(!lie_qwen_attention_fused_qkv_select(&other));
 for(unsigned n:{0u,1u,8u,9u,15u,16u,1024u,2048u})
  for(unsigned context:{0u,1u,8192u,65536u,UINT32_MAX})
   for(unsigned ratio:{0u,4u,32u,256u})
    for(bool prefill:{false,true})for(bool sparse:{false,true})
     for(bool last:{false,true}) {
      if(sparse&&ratio==0)continue; // Existing sparse caller invariant.
      const auto route=lie_qwen_attention_host_route_make(
          n,context,ratio,prefill,sparse,last);
      const bool matrix=prefill||n>8;
      CHECK(route.prefer_wmma==matrix&&route.split_scalar==!matrix);
      if(sparse) {
       const unsigned blocks=(context+ratio-1)/ratio;
       CHECK(route.max_blocks==(blocks+31)/32*32);
       CHECK(route.first_query==(last?(n-1)/16*16:0u));
      } else CHECK(route.max_blocks==0&&route.first_query==0);
      ++comparisons;
     }
 for(unsigned n:{0u,1u,15u,16u,31u,32u,33u,1024u,2048u,8192u})
  for(unsigned heads:{1u,4u,24u})for(unsigned kv:{1u,2u})for(unsigned d:{64u,128u,256u})
   for(bool prefill:{false,true}) {
    unsigned stride=2*(heads+kv)*d;
    CHECK(lie_qwen_attention_prepare_plan(n,stride,heads,kv,d,d/2,prefill,&plan));
    ref::launches.clear();CHECK(ref::PrepareAttention(nullptr,stride,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,n,heads,kv,d,d/2,nullptr,10000.0f,1.0e-6f,nullptr,nullptr,prefill));
    CHECK(plan.noop==(n==0)&&ref::launches.size()==(n?1u:0u));
    if(n){CHECK(grid(plan.launch,ref::launches[0]));CHECK((ref::launches[0].kernel.find("<1>")!=std::string::npos)==(plan.heads_per_block==1));}
    ++comparisons;
   }
 // New cache-only contract: the retained older reference rejects zero query
 // heads. Check the admitted K/V geometry separately, without rewriting it.
 for(unsigned n:{0u,1u,2u,31u,32u,33u,2047u,2048u})
  for(unsigned kv:{1u,2u,5u})for(unsigned d:{64u,128u,256u})
   for(bool prefill:{false,true}) {
    CHECK(lie_qwen_attention_prepare_plan(n,2*kv*d,0,kv,d,d/2,prefill,&plan));
    const auto group=!prefill&&n<32?1u:4u;
    CHECK(plan.noop==(n==0)&&plan.heads_per_block==group);
    CHECK(plan.launch.x==n&&plan.launch.y==(kv+group-1)/group&&plan.launch.threads==256);
    CHECK(!lie_qwen_attention_prepare_plan(n,2*kv*d-1,0,kv,d,d/2,prefill,&plan));
   }
 for(unsigned n:{1u,3u,16u,1025u,2048u})for(unsigned heads:{4u,24u})for(unsigned kv:{1u,2u})
  for(unsigned splits:{0u,1u,2u,4u,8u,17u})for(bool partials:{false,true}) {
   CHECK(lie_qwen_attention_scalar_plan(n,heads,kv,256,4,splits,partials,&plan));
   ref::launches.clear();float scratch;
   ref::Attention(nullptr,nullptr,nullptr,nullptr,0,nullptr,partials?&scratch:nullptr,splits,n,nullptr,heads,kv,256,4,nullptr);
   CHECK(ref::launches.size()==(plan.merge.x?2u:1u));CHECK(grid(plan.launch,ref::launches[0]));
   if(plan.merge.x)CHECK(grid(plan.merge,ref::launches[1]));
   ++comparisons;
  }
 for(unsigned n:{1u,3u,4u,15u,16u,17u,32u,1025u,2048u,8192u})
  for(unsigned start:{0u,65535u,65536u,262143u,262144u,1048575u,UINT32_MAX})
   for(unsigned pitch:{0u,1u,2048u,2049u,8192u,32768u})
    for(bool sparse:{false,true})for(bool last:{false,true}) {
     lie_attention_refusal a,b;
     bool owned=lie_qwen_attention_wmma_plan(n,start,24,2,256,4,pitch,sparse,last,LIE_REFERENCE_LONG_CONTEXT_WMMA!=0,&plan,&a);
     ref::launches.clear();std::uint32_t mask=0;
     bool old=ref::WmmaCausalAttention(nullptr,nullptr,nullptr,nullptr,sparse?&mask:nullptr,pitch,nullptr,n,start,24,2,256,4,nullptr,last,&b);
     CHECK(owned==old&&a==b);
     if(owned) {
      CHECK(ref::launches.size()==1&&grid(plan.launch,ref::launches[0]));
      CHECK(plan.first_query_group==ref::launches[0].last_integer);
      std::string name=ref::launches[0].kernel;name.erase(std::remove_if(name.begin(),name.end(),[](char c){return c==' '||c=='\n';}),name.end());
      CHECK((name.find("kWmmaLongMaskWords")!=std::string::npos)==(plan.mask_capacity==8192));
      CHECK((name.find("true,true")!=std::string::npos)==plan.late_v);
      CHECK(plan.ordered_dense_k16==(!sparse&&!last&&start==0&&n==2048));
     } else CHECK(ref::launches.empty());
     ++comparisons;
    }
 for(unsigned n:{1u,17u,2048u})for(unsigned blocks:{1u,255u,256u,257u,65536u}) {
  CHECK(lie_qwen_indexer_select_plan(n,4,128,4,(blocks+31)/32,blocks,&index));
  ref::launches.clear();ref::SelectBlocks(nullptr,nullptr,nullptr,nullptr,n,nullptr,0,4,128,4,512,(blocks+31)/32,blocks,nullptr);
  CHECK(ref::launches.size()==2&&grid(index.score,ref::launches[0])&&grid(index.mark,ref::launches[1]));++comparisons;
 }
 for(unsigned blocks:{0u,1u,17u,513u}) {
  CHECK(lie_qwen_indexer_pool_plan(blocks,4,128,64,4096,&index));
  ref::launches.clear();ref::PoolIndexerBlocks(nullptr,nullptr,nullptr,nullptr,nullptr,17,blocks,4,128,64,10000.0f,1.0e-6f,4096,nullptr,nullptr);
  CHECK(index.noop==(blocks==0)&&ref::launches.size()==(blocks?1u:0u));
  if(blocks)CHECK(grid(index.score,ref::launches[0]));
  ++comparisons;
 }
 std::memset(&plan,0xa5,sizeof(plan));auto saved=plan;
 CHECK(!lie_qwen_attention_prepare_plan(1,1,24,2,256,64,false,&plan)&&!std::memcmp(&plan,&saved,sizeof(plan)));
 CHECK(!lie_qwen_attention_prepare_plan(1,UINT32_MAX,UINT32_MAX,1,256,64,false,&plan));
 CHECK(!lie_qwen_attention_prepare_plan(1,13312,24,2,256,63,false,&plan));
 CHECK(!lie_qwen_attention_scalar_plan(1,3,2,256,4,1,false,&plan));
 CHECK(!lie_qwen_attention_scalar_plan(1,24,2,256,0,1,false,&plan));
 CHECK(!lie_qwen_attention_scalar_plan(UINT32_MAX,UINT32_MAX,1,256,UINT32_MAX,UINT32_MAX,true,&plan));
 CHECK(!lie_qwen_attention_wmma_plan(0,0,24,2,256,4,0,false,false,true,&plan,nullptr)&&!std::memcmp(&plan,&saved,sizeof(plan)));
 CHECK(!lie_qwen_indexer_pool_plan(1,4,128,64,4095,&index));
 CHECK(!lie_qwen_indexer_pool_plan(1,0,128,64,4096,&index));
 CHECK(!lie_qwen_indexer_pool_plan(1,4,257,64,4096,&index));
 CHECK(lie_qwen_indexer_pool_plan(0,0,0,0,0,&index)&&index.noop);
 CHECK(!lie_qwen_indexer_select_plan(17,4,128,4,1,33,&index));
 CHECK(!lie_qwen_indexer_select_plan(17,8,128,4,2,33,&index));
 lie_qwen_launch_grid rows;
 CHECK(lie_qwen_rows_launch_plan(17,24,256,&rows)&&rows.x==17&&rows.threads==256);
 CHECK(!lie_qwen_rows_launch_plan(UINT32_MAX,UINT32_MAX,UINT32_MAX,&rows));
 std::printf("Original attention/indexer launcher geometry matched: %u cases, long workspace %u; no GPU execution\n",comparisons,unsigned(LIE_REFERENCE_LONG_CONTEXT_WMMA));return 0;
}
