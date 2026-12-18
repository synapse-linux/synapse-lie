// SPDX-License-Identifier: MIT
#include "lie/qwen_attention_model.h"
#include "lie/qwen_point_attention.h"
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
static int point_first_block() {
 const lie_qwen_attention_model_request valid{
     2048,0,24,2,256,4,0,2048,4096,false,false,true};
 lie_qwen_attention_plan plan{};
 for (auto gate : {LIE_GGUF_Q4_K, LIE_GGUF_Q5_K})
  for (auto down : {LIE_GGUF_Q5_1, LIE_GGUF_Q8_0}) {
   CHECK(lie_qwen_point_f32_plan(&valid,gate,gate,down,&plan));
   CHECK(plan.heads_per_block==3 && !plan.sparse && plan.launch.x==8 &&
         plan.launch.y==2048 && plan.launch.z==1 && plan.launch.threads==256);
  }
 CHECK(!lie_qwen_point_f32_plan(&valid,LIE_GGUF_IQ2_XXS,LIE_GGUF_IQ2_XXS,LIE_GGUF_Q2_K,&plan));
 CHECK(!lie_qwen_point_f32_plan(&valid,LIE_GGUF_Q4_K,LIE_GGUF_Q4_K,LIE_GGUF_MXFP4,&plan));
 CHECK(!lie_qwen_point_f32_plan(&valid,LIE_GGUF_Q5_K,LIE_GGUF_Q4_K,LIE_GGUF_Q5_1,&plan));
 CHECK(!lie_qwen_point_f32_plan(&valid,LIE_GGUF_Q4_K,LIE_GGUF_Q4_K,LIE_GGUF_Q5_1,nullptr));
 auto admitted = [&](const lie_qwen_attention_model_request *r) {
   return lie_qwen_point_f32_plan(r,LIE_GGUF_Q4_K,LIE_GGUF_Q4_K,LIE_GGUF_Q5_1,&plan);
 };
 CHECK(!admitted(nullptr));
 auto r=valid;
 r.rows=1; CHECK(!admitted(&r));
 r=valid; r.ordinary_prefill=false; CHECK(!admitted(&r));
 r=valid; r.last_only=true; CHECK(!admitted(&r));
 r=valid; r.sparse=true; CHECK(!admitted(&r));
 r=valid; r.scratch_rows=4096; CHECK(!admitted(&r));
 r=valid; r.context_capacity=262273; CHECK(!admitted(&r));
 r=valid; r.kv_heads=4; CHECK(!admitted(&r));
 r=valid; r.head_dim=128; CHECK(!admitted(&r));
 r=valid; r.start_pos=2048; CHECK(!admitted(&r));
 for (unsigned split=1;split<2048;++split) {
   r=valid; r.rows=split; CHECK(!admitted(&r));
   r.start_pos=split; r.rows=2048-split; CHECK(!admitted(&r));
   r.rows=2048; CHECK(!admitted(&r));
 }
 // Retained Q2 immediate-EOS cases, q2-eos-f32-attention-gpu-2026-10-10.json.
 // Check selection for the complete and restored paths, including chunk zero.
 for (unsigned length : {9765u,9753u}) {
   for (unsigned start : {0u,9475u}) {
     for (unsigned pos=start;pos<length;pos+=2048) {
       r=valid; r.start_pos=pos; r.context_capacity=length;
       r.rows=(length-pos<2048) ? length-pos : 2048;
       CHECK(!admitted(&r));
       CHECK(!lie_qwen_point_f32_plan(&r,LIE_GGUF_IQ2_XXS,LIE_GGUF_IQ2_XXS,LIE_GGUF_Q2_K,&plan));
     }
   }
 }
 return 0;
}
static int q8_merge_plan() {
 const lie_qwen_dense_request output{LIE_GGUF_Q8_0, 6144, 2560, 1, false, 8192};
 lie_qwen_attention_plan plan{};
 CHECK(lie_qwen_attention_q8_merge_plan_make(&output, 24, 2, 256, 4, 8, true, &plan));
 CHECK(plan.launch.x == 24 && plan.launch.y == 1 && plan.launch.z == 8);
 CHECK(plan.merge.x == 24 && plan.merge.y == 1 && plan.merge.z == 1);
 CHECK(plan.launch.threads == 256 && plan.merge.threads == 256);
 CHECK(!lie_qwen_attention_q8_merge_plan_make(&output, 24, 2, 256, 4, 8, false, &plan));
 CHECK(!lie_qwen_attention_q8_merge_plan_make(&output, 24, 2, 256, 4, 1, true, &plan));
 CHECK(!lie_qwen_attention_q8_merge_plan_make(&output, 24, 2, 256, 2, 8, true, &plan));
 auto other = output;
 other.storage_type = LIE_GGUF_F16;
 CHECK(!lie_qwen_attention_q8_merge_plan_make(&other, 24, 2, 256, 4, 8, true, &plan));
 other = output;
 other.rows = 2;
 CHECK(!lie_qwen_attention_q8_merge_plan_make(&other, 24, 2, 256, 4, 8, true, &plan));
 other = output;
 other.prefill = true;
 CHECK(!lie_qwen_attention_q8_merge_plan_make(&other, 24, 2, 256, 4, 8, true, &plan));
 CHECK(plan.launch.z == 8 && plan.merge.threads == 256);
 const auto trunk = lie_qwen_attention_ordered_decode_graph_key(UINT64_C(1) << 35, true);
 CHECK(lie_qwen_attention_q8_merge_graph_key(trunk, false) == trunk);
 CHECK(lie_qwen_attention_q8_merge_graph_key(trunk, true) == (trunk | (UINT64_C(1) << 49)));
 for (std::uint32_t depth : {2048u, 4096u, 6144u, 8192u}) {
  for (std::uint32_t pos : {depth - 1, depth, depth + 127, depth + 128}) {
   const bool suffix = pos >= depth && pos < depth + 128;
   CHECK(lie_qwen_attention_q8_merge_default(pos, true, false) == suffix);
   CHECK(lie_qwen_attention_q8_merge_default(pos, false, false) == (suffix && depth != 4096));
   CHECK(lie_qwen_attention_q8_merge_default(pos, false, true) == (suffix && depth == 8192));
   CHECK(!lie_qwen_attention_q8_merge_default(pos, true, true));
  }
 }
 CHECK(!lie_qwen_attention_q8_merge_default(UINT32_MAX, false, false));
 return 0;
}
static int compact_decode_native_capacity() {
 constexpr std::uint32_t capacity = 256u * 1024u, start = capacity - 2048u;
 const auto route = lie_qwen_attention_host_route_make(1, capacity, 4, false, true, false);
 const auto mask_words = route.max_blocks / 32u;
 CHECK(route.max_blocks == 65536 && mask_words == 2048);
 constexpr auto trunk = UINT64_C(1);
 constexpr auto partition_key = UINT64_C(1) << 39;
 constexpr auto compact_key = UINT64_C(1) << 47;
 constexpr auto ordered_key = UINT64_C(1) << 48;
 constexpr auto paired_key = UINT64_C(1) << 52;
 for (bool paired : {false, true}) {
  for (std::uint32_t pos = start; pos < start + 128; ++pos) {
   const lie_qwen_indexer_partition_request rank_request{
       1, 0, pos, 4, 128, 4, 512, mask_words, route.max_blocks,
       route.max_blocks + 2 * 17 * 512, true};
   const lie_qwen_attention_compact_decode_request attention_request{
       1, pos, capacity, 24, 2, 256, 4, 8, 512, mask_words,
       std::size_t{route.max_blocks} * sizeof(float), true, true, paired};
   lie_qwen_indexer_partition_plan rank{};
   lie_qwen_attention_compact_decode_plan attention{};
   CHECK(!lie_qwen_attention_compact_decode_default(pos));
   CHECK(!lie_qwen_attention_composed_decode_window(pos, capacity));
   CHECK(lie_qwen_indexer_partition_plan_make(&rank_request, &rank));
   CHECK(lie_qwen_attention_compact_decode_plan_make(&attention_request, &attention));
   CHECK(lie_qwen_attention_ordered_decode_bind(&rank, &attention));
   CHECK(rank.score.y == 256 && rank.partitions.x == 17);
   CHECK(rank.publish_ordered && attention.ordered_from_indexer);
   CHECK(attention.paired_heads == paired && attention.scalar.launch.x == (paired ? 12u : 24u));
   const auto compact = lie_qwen_attention_compact_decode_graph_key(
       lie_qwen_indexer_partition_capture_key(trunk, &rank), &attention);
   CHECK(lie_qwen_attention_ordered_decode_graph_key(compact, true) ==
         (trunk | partition_key | compact_key | ordered_key | (paired ? paired_key : 0)));
  }
 }
 return 0;
}
static int compact_decode_plan() {
 constexpr std::size_t bytes = 513 * sizeof(std::uint32_t);
 constexpr auto prefix = UINT64_C(1) << 35;
 constexpr auto packed_hc = UINT64_C(1) << 38;
 constexpr auto partition_key = UINT64_C(1) << 39;
 constexpr auto compact_key = UINT64_C(1) << 47;
 const auto trunk = prefix | packed_hc | partition_key | 1;
 lie_qwen_attention_compact_decode_request request{
     1, 8191, 262273, 24, 2, 256, 4, 8, 512, 2050, bytes, true, true, false};
 for (std::uint32_t pos : {8190u, 8191u, 65535u, 65536u, 65663u, 65664u,
                           262143u, 262144u, 262271u, 262272u}) {
  request.start_pos = pos;
  lie_qwen_attention_compact_decode_plan plan{};
  const bool selected = lie_qwen_attention_compact_decode_plan_make(&request, &plan);
  CHECK(selected == (pos >= 8191 && pos <= 262271));
  const bool qualified_suffix = (pos >= 65536 && pos < 65664) || (pos >= 262144 && pos < 262272);
  CHECK(lie_qwen_attention_compact_decode_default(pos) == qualified_suffix);
  const bool short_suffix = pos >= 65536 && pos < 65664;
  CHECK(lie_qwen_attention_compact_paired_default(pos, 67584) == short_suffix);
  CHECK(lie_qwen_attention_compact_paired_default(pos, request.context_capacity) ==
        (pos >= 262144 && pos < 262272));
  CHECK(lie_qwen_attention_compact_decode_graph_key(trunk, selected ? &plan : nullptr) ==
        (selected ? trunk | compact_key : trunk));
  if (selected) {
   CHECK(plan.mask_words == 2050 && plan.workspace_bytes == bytes && plan.scalar.sparse);
   CHECK(plan.scalar.launch.x == 24 && plan.scalar.launch.y == 1 && plan.scalar.launch.z == 8);
   CHECK(plan.scalar.merge.x == 24 && plan.scalar.merge.y == 1 && plan.scalar.merge.z == 1);
   CHECK(plan.scalar.launch.threads == 256 && plan.scalar.merge.threads == 256);
  }
 }
 CHECK(!lie_qwen_attention_compact_paired_default(65536, 67583));
 CHECK(!lie_qwen_attention_compact_paired_default(65536, 67585));
 CHECK(!lie_qwen_attention_compact_paired_default(262144, 262272));
 CHECK(!lie_qwen_attention_compact_paired_default(262144, 262274));
 request.start_pos = 262271;
 lie_qwen_attention_compact_decode_plan plan{};
 CHECK(lie_qwen_attention_compact_decode_plan_make(&request, &plan));
 CHECK(!plan.paired_heads);
 request.paired_heads = true;
 lie_qwen_attention_compact_decode_plan paired{};
 CHECK(lie_qwen_attention_compact_decode_plan_make(&request, &paired));
 CHECK(paired.paired_heads && paired.scalar.launch.x == 12 && paired.scalar.launch.z == 8);
 CHECK(paired.scalar.merge.x == 24 && paired.workspace_bytes == plan.workspace_bytes);
 constexpr auto paired_key = UINT64_C(1) << 52;
 CHECK(lie_qwen_attention_compact_decode_graph_key(trunk, &paired) == (trunk | compact_key | paired_key));
 request.paired_heads = false;
 auto invalid = request;
 --invalid.workspace_bytes;
 CHECK(!lie_qwen_attention_compact_decode_plan_make(&invalid, &plan) && plan.workspace_bytes == bytes);
 invalid = request; invalid.mask_words = 2048;
 CHECK(!lie_qwen_attention_compact_decode_plan_make(&invalid, &plan));
 invalid = request; invalid.selected_blocks = 511;
 CHECK(!lie_qwen_attention_compact_decode_plan_make(&invalid, &plan));
 invalid = request; invalid.context_capacity = request.start_pos;
 CHECK(!lie_qwen_attention_compact_decode_plan_make(&invalid, &plan));
 invalid = request; invalid.ordinary_decode = false;
 CHECK(!lie_qwen_attention_compact_decode_plan_make(&invalid, &plan));
 invalid = request; invalid.sparse = false;
 CHECK(!lie_qwen_attention_compact_decode_plan_make(&invalid, &plan));

 constexpr auto ordered_key = UINT64_C(1) << 48;
 const auto compact_trunk = trunk | compact_key;
 constexpr std::uint32_t max_blocks = 2050 * 32;
 lie_qwen_indexer_partition_request rank_request{
     1, 0, request.start_pos, 4, 128, 4, 512, request.mask_words,
     max_blocks, max_blocks + 2 * 17 * 512, true};
 lie_qwen_indexer_partition_plan rank{};
 CHECK(lie_qwen_indexer_partition_plan_make(&rank_request, &rank));
 CHECK(!rank.publish_ordered && !plan.ordered_from_indexer);
 CHECK(!lie_qwen_attention_ordered_decode_bind(nullptr, &plan));
 CHECK(!lie_qwen_attention_ordered_decode_bind(&rank, nullptr));
 auto wrong = rank;
 --wrong.mask_words;
 CHECK(!lie_qwen_attention_ordered_decode_bind(&wrong, &plan));
 CHECK(!wrong.publish_ordered && !plan.ordered_from_indexer);
 wrong = rank;
 wrong.keys_offset = 512;
 CHECK(!lie_qwen_attention_ordered_decode_bind(&wrong, &plan));
 auto short_plan = plan;
 short_plan.workspace_bytes -= sizeof(std::uint32_t);
 CHECK(!lie_qwen_attention_ordered_decode_bind(&rank, &short_plan));
 CHECK(!rank.publish_ordered && !short_plan.ordered_from_indexer);
 CHECK(lie_qwen_attention_ordered_decode_graph_key(compact_trunk, false) == compact_trunk);
 CHECK(lie_qwen_attention_ordered_decode_bind(&rank, &plan));
 CHECK(rank.publish_ordered && plan.ordered_from_indexer);
 CHECK(rank.keys_offset == max_blocks && plan.workspace_bytes == bytes);
 CHECK(lie_qwen_attention_ordered_decode_graph_key(compact_trunk, true) ==
       (compact_trunk | ordered_key));

 // The composed 128K route uses the score row for ordered IDs after mark,
 // while the partition scratch starts beyond that row.
 constexpr std::uint32_t context128k = 131201;
 const auto route128k = lie_qwen_attention_host_route_make(1, context128k, 4, false, true, false);
 const auto combined_key = trunk | compact_key | paired_key | ordered_key | partition_key;
 request.context_capacity = context128k;
 request.mask_words = route128k.max_blocks / 32;
 request.paired_heads = false;
 rank_request.mask_words = request.mask_words;
 rank_request.max_blocks = route128k.max_blocks;
 rank_request.score_capacity_words = route128k.max_blocks + 2 * 17 * 512;
 CHECK(!lie_qwen_attention_composed_decode_window(131071, context128k));
 CHECK(!lie_qwen_attention_composed_decode_window(131200, context128k));
 CHECK(!lie_qwen_attention_composed_decode_window(131072, context128k - 1));
 CHECK(!lie_qwen_attention_composed_decode_window(131072, context128k + 1));
 for (std::uint32_t pos = 131072; pos < 131200; ++pos) {
  request.start_pos = rank_request.start_pos = pos;
  CHECK(lie_qwen_attention_composed_decode_window(pos, context128k));
  CHECK(lie_qwen_attention_composed_decode_plan_make(&rank_request, &request, true, &rank, &paired));
  CHECK(rank.publish_ordered && paired.ordered_from_indexer && paired.paired_heads);
  CHECK(rank.partitions.x == 17 && rank.score.y == 129 && paired.scalar.launch.x == 12);
  CHECK(rank.keys_offset * sizeof(std::uint32_t) >= paired.workspace_bytes);
  const auto compact = lie_qwen_attention_compact_decode_graph_key(
      lie_qwen_indexer_partition_graph_key(trunk, true), &paired);
  CHECK(lie_qwen_attention_ordered_decode_graph_key(compact, true) == combined_key);
 }
 auto different = rank_request;
 --different.start_pos;
 lie_qwen_attention_compact_decode_plan unbound_attention{};
 lie_qwen_indexer_partition_plan unbound_rank{};
 CHECK(!lie_qwen_attention_composed_decode_plan_make(&different, &request, true, &unbound_rank, &unbound_attention));
 different = rank_request;
 --different.score_capacity_words;
 CHECK(!lie_qwen_attention_composed_decode_plan_make(&different, &request, true, &unbound_rank, &unbound_attention));
 CHECK(!unbound_rank.publish_ordered && !unbound_attention.ordered_from_indexer);

 // At 256K both formats pair adjacent heads and publish directly from the partition merge.
 const auto fallback128k = rank_request;
 CHECK(!lie_qwen_attention_composed_decode_plan_make(
       &fallback128k, &request, false, &unbound_rank, &unbound_attention));
 constexpr std::uint32_t context256k = 262273;
 const auto route256k = lie_qwen_attention_host_route_make(1, context256k, 4, false, true, false);
 request.context_capacity = context256k;
 request.mask_words = route256k.max_blocks / 32;
 request.workspace_bytes = std::size_t{route256k.max_blocks} * sizeof(float);
 request.paired_heads = true;
 rank_request.mask_words = request.mask_words;
 rank_request.max_blocks = route256k.max_blocks;
 rank_request.score_capacity_words = route256k.max_blocks + 2 * 17 * 512;
 CHECK(!lie_qwen_attention_composed_decode_window(262143, context256k));
 CHECK(!lie_qwen_attention_composed_decode_window(262144, context256k - 1));
 CHECK(!lie_qwen_attention_composed_decode_window(262144, context256k + 1));
 CHECK(!lie_qwen_attention_composed_decode_window(262272, context256k));
 for (std::uint32_t pos = 262144; pos < 262272; ++pos) {
  request.start_pos = rank_request.start_pos = pos;
  CHECK(lie_qwen_attention_composed_decode_window(pos, context256k));
  CHECK(lie_qwen_attention_composed_decode_plan_make(
        &rank_request, &request, true, &rank, &paired));
  CHECK(rank.publish_ordered && paired.ordered_from_indexer && paired.paired_heads);
  CHECK(rank.partitions.x == 17 && rank.score.y == 257 && paired.scalar.launch.x == 12);
  const auto compact_paired = lie_qwen_attention_compact_decode_graph_key(
      lie_qwen_indexer_partition_graph_key(trunk, true), &paired);
  CHECK(lie_qwen_attention_ordered_decode_graph_key(compact_paired, true) == combined_key);
  CHECK(lie_qwen_attention_composed_decode_plan_make(
        &rank_request, &request, false, &rank, &plan));
  CHECK(rank.publish_ordered && plan.ordered_from_indexer && plan.paired_heads);
  CHECK(rank.partitions.x == 17 && rank.score.y == 257 && plan.scalar.launch.x == 12);
  CHECK(rank.keys_offset * sizeof(std::uint32_t) >= plan.workspace_bytes);
  CHECK(rank.ids_offset == rank.keys_offset + 17 * 512);
  CHECK(rank.scratch_end == rank_request.score_capacity_words);
  const auto compact = lie_qwen_attention_compact_decode_graph_key(
      lie_qwen_indexer_partition_graph_key(trunk, true), &plan);
  CHECK(lie_qwen_attention_ordered_decode_graph_key(compact, true) == combined_key);
 }
 auto too_short = rank_request;
 --too_short.score_capacity_words;
 CHECK(!lie_qwen_attention_composed_decode_plan_make(
       &too_short, &request, false, &unbound_rank, &unbound_attention));
 CHECK(!lie_qwen_attention_composed_decode_plan_make(
       &too_short, &request, true, &unbound_rank, &unbound_attention));
 CHECK(!unbound_rank.publish_ordered && !unbound_attention.ordered_from_indexer);

 request.start_pos = 65536;
 request.context_capacity = 67584;
 request.mask_words = 2050;
 request.paired_heads = false;
 CHECK(lie_qwen_attention_compact_decode_plan_make(&request, &plan));
 constexpr auto native_blocks = LIE_QWEN_INDEXER_NATIVE_ORDERED_MAX_BLOCKS;
 const lie_qwen_indexer_partition_request native_request{
     1, 0, request.start_pos, 4, 128, 4, 512, request.mask_words,
     native_blocks, native_blocks, true};
 CHECK(!lie_qwen_attention_native_ordered_decode_bind(nullptr, &plan));
 CHECK(!lie_qwen_attention_native_ordered_decode_bind(&native_request, nullptr));
 CHECK(!lie_qwen_attention_native_ordered_decode_bind(&native_request, &short_plan));
 auto bad_native = native_request;
 bad_native.score_capacity_words--;
 CHECK(!lie_qwen_attention_native_ordered_decode_bind(&bad_native, &plan));
 bad_native = native_request;
 bad_native.mask_words--;
 CHECK(!lie_qwen_attention_native_ordered_decode_bind(&bad_native, &plan));
 bad_native = native_request;
 bad_native.start_pos = 65664;
 CHECK(!lie_qwen_attention_native_ordered_decode_bind(&bad_native, &plan));
 CHECK(!plan.ordered_from_indexer);
 CHECK(lie_qwen_attention_native_ordered_decode_bind(&native_request, &plan));
 CHECK(plan.ordered_from_indexer && plan.workspace_bytes == bytes);
 return 0;
}
static int head_pair_plan() {
 for(unsigned start=0;start<65536;start+=2048) {
  const unsigned words=(start+2048)/128;
  lie_qwen_attention_model_request r{2048,start,24,2,256,4,words,2048,65536,
      start!=0,false,true};
  lie_qwen_attention_plan plan{};
  CHECK(lie_qwen_attention_head_pair_prefill_plan(&r,&plan));
  CHECK(plan.heads_per_block==2&&plan.sparse==r.sparse);
  CHECK(plan.launch.x==12&&plan.launch.y==2048&&plan.launch.z==1&&
        plan.launch.threads==256&&plan.merge.x==0);
  auto invalid=r;
  ++invalid.start_pos;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.sparse=!r.sparse;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.scratch_rows=2047;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.context_capacity=start+2047;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.last_only=true;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.ordinary_prefill=false;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.heads=12;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.kv_heads=4;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.head_dim=128;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  invalid=r;invalid.ratio=8;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  if(r.sparse) {
   invalid=r;--invalid.mask_words;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  }
  CHECK(plan.heads_per_block==2&&plan.launch.x==12);
  for(unsigned rows:{0u,1u,2047u}) {
   invalid=r;invalid.rows=rows;CHECK(!lie_qwen_attention_head_pair_prefill_plan(&invalid,&plan));
  }
  CHECK(lie_qwen_attention_f32_prefill_plan(&r,true,&plan));
  const unsigned head_group=start<8192?3:2;
  CHECK(plan.heads_per_block==head_group&&plan.launch.x==24/head_group);
  CHECK(plan.sparse==r.sparse&&plan.launch.y==2048&&plan.launch.z==1&&
        plan.launch.threads==256&&plan.merge.x==0);
  CHECK(lie_qwen_attention_f32_prefill_plan(&r,false,&plan));
  CHECK(plan.heads_per_block==2&&plan.launch.x==12);
 }
 lie_qwen_attention_model_request beyond{2048,65536,24,2,256,4,544,2048,69632,true,false,true};
 lie_qwen_attention_plan plan{};
 CHECK(!lie_qwen_attention_head_pair_prefill_plan(&beyond,&plan));
 CHECK(!lie_qwen_attention_f32_prefill_plan(&beyond,true,&plan));
 CHECK(!lie_qwen_attention_head_pair_prefill_plan(nullptr,&plan));
 lie_qwen_attention_model_request deep{2048,63488,24,2,256,4,512,2048,65536,true,false,true};
 CHECK(lie_qwen_attention_head_pair_prefill_plan(&deep,&plan));
 constexpr std::size_t workspace_bytes=4202496;
 CHECK(lie_qwen_attention_head_pair_compact_workspace(&plan,63488,512,workspace_bytes)==workspace_bytes);
 CHECK(lie_qwen_attention_head_pair_compact_workspace(&plan,32768,512,workspace_bytes)==workspace_bytes);
 CHECK(!lie_qwen_attention_head_pair_compact_workspace(&plan,30720,512,workspace_bytes));
 CHECK(!lie_qwen_attention_head_pair_compact_workspace(&plan,65536,512,workspace_bytes));
 CHECK(!lie_qwen_attention_head_pair_compact_workspace(&plan,32769,512,workspace_bytes));
 CHECK(!lie_qwen_attention_head_pair_compact_workspace(&plan,63488,513,workspace_bytes));
 CHECK(!lie_qwen_attention_head_pair_compact_workspace(&plan,63488,512,workspace_bytes-1));
 plan.sparse=false;
 CHECK(!lie_qwen_attention_head_pair_compact_workspace(&plan,63488,512,workspace_bytes));
 return 0;
}
static int f32_bitmap_dpp_selection() {
 constexpr unsigned chunk = 2048, full = 262144+129;
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_select(nullptr,true));
 for (unsigned capacity : {16384u,32768u,131201u,full-1,full,full+1}) {
  for (unsigned start : {0u,2048u,2049u,4096u,6144u,8192u,30720u}) {
   const lie_qwen_attention_model_request request{chunk,start,24,2,256,4,(capacity+127)/128,
       chunk,capacity,start!=0,false,true};
   const bool sparse_window = start==2048 || start==4096 || start==6144;
   const bool native = capacity==16384 && sparse_window;
   CHECK(lie_qwen_attention_f32_bitmap_dpp_default(&request)==native);
   CHECK(lie_qwen_attention_f32_bitmap_dpp_select(&request,false)==native);
   CHECK(lie_qwen_attention_f32_bitmap_dpp_select(&request,true)==
         (native || (capacity==full && sparse_window)));
  }
 }
 const lie_qwen_attention_model_request good{chunk,6144,24,2,256,4,2050,chunk,full,true,false,true};
 auto bad=good;
 bad.ordinary_prefill=false;
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_select(&bad,true));
 bad=good; bad.last_only=true;
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_select(&bad,true));
 bad=good; bad.sparse=false;
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_select(&bad,true));
 bad=good; --bad.rows;
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_select(&bad,true));
 bad=good; bad.mask_words=63;
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_select(&bad,true));
 bad=good; bad.heads=12;
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_select(&bad,true));
 return 0;
}

static int f32_compact_route() {
 constexpr unsigned chunk = 2048, bitmap_limit = 65536, compact_limit = 262144;
 constexpr std::size_t workspace_bytes = 4202496;
 // The retained short Q2 comparison forces compact four heads. Before the
 // compact frontier it must reach the same launch as ordinary selection.
 constexpr unsigned short_capacity = 16384;
 for (unsigned start = 0; start < 8192; start += chunk) {
  const lie_qwen_attention_model_request request{chunk,start,24,2,256,4,short_capacity/128,
      chunk,short_capacity,start!=0,false,true};
  CHECK(lie_qwen_attention_f32_bitmap_dpp_default(&request)==request.sparse);
  auto unqualified = request;
  unqualified.start_pos += 1;
  CHECK(!lie_qwen_attention_f32_bitmap_dpp_default(&unqualified));
  unqualified = request;
  unqualified.context_capacity *= 2;
  CHECK(!lie_qwen_attention_f32_bitmap_dpp_default(&unqualified));
  const unsigned default_heads = lie_qwen_attention_f32_compact_default_heads(start,true);
  CHECK(default_heads==3);
  lie_qwen_attention_plan ordinary{}, measured{};
  std::size_t ordinary_bytes=workspace_bytes, measured_bytes=workspace_bytes;
  CHECK(lie_qwen_attention_f32_prefill_compact_model_route(&request,true,true,default_heads,
        512,workspace_bytes,&ordinary,&ordinary_bytes));
  CHECK(lie_qwen_attention_f32_prefill_compact_model_route(&request,true,true,4,
        512,workspace_bytes,&measured,&measured_bytes));
  CHECK(ordinary_bytes==0&&measured_bytes==0);
  CHECK(ordinary.heads_per_block==3&&measured.heads_per_block==3);
  CHECK(ordinary.sparse==measured.sparse&&ordinary.launch.x==measured.launch.x&&
        ordinary.launch.y==measured.launch.y&&ordinary.launch.z==measured.launch.z&&
        ordinary.launch.threads==measured.launch.threads);
  CHECK(lie_qwen_attention_f32_prefill_early_compact_route(&request,512,workspace_bytes,
        &measured,&measured_bytes)==request.sparse);
  CHECK(measured.heads_per_block==3&&measured.launch.x==ordinary.launch.x);
  CHECK(measured_bytes==(request.sparse?workspace_bytes:0));
  CHECK(!lie_qwen_attention_f32_prefill_early_compact_route(&request,512,workspace_bytes-1,
        &measured,&measured_bytes));
  CHECK(!lie_qwen_attention_f32_prefill_early_compact_route(&request,513,workspace_bytes,
        &measured,&measured_bytes));
  CHECK(measured.heads_per_block==3&&measured_bytes==(request.sparse?workspace_bytes:0));
 }
 lie_qwen_attention_model_request later{chunk,8192,24,2,256,4,short_capacity/128,
      chunk,short_capacity,true,false,true};
 CHECK(!lie_qwen_attention_f32_bitmap_dpp_default(&later));
 for (unsigned start = 0; start < compact_limit; start += chunk) {
  const lie_qwen_attention_model_request r{chunk,start,24,2,256,4,(start+chunk)/128,
      chunk,compact_limit,start!=0,false,true};
  CHECK(lie_qwen_attention_f32_compact_four_default(start)==(start>=32768&&start<compact_limit));
  CHECK(!lie_qwen_attention_f32_compact_four_default(start+1));
  CHECK(lie_qwen_attention_f32_compact_default_heads(start,true)==(start>=32768?6u:3u));
  CHECK(lie_qwen_attention_f32_compact_default_heads(start,false)==(start>=32768?4u:3u));
  CHECK(lie_qwen_attention_f32_compact_default_heads(start+1,true)==3u);
  lie_qwen_attention_plan plan{};
  std::size_t bytes{};
  CHECK(lie_qwen_attention_f32_prefill_route(&r,true,512,workspace_bytes,&plan,&bytes));
  if (start >= 8192)
   CHECK(!lie_qwen_attention_f32_prefill_early_compact_route(&r,512,workspace_bytes,&plan,&bytes));
  CHECK(plan.heads_per_block==(start<8192?3u:2u));
  CHECK(bytes==(start>=32768?workspace_bytes:0u));
  const auto control = plan;
  CHECK(lie_qwen_attention_f32_prefill_grouped_route(&r,true,true,512,workspace_bytes,&plan,&bytes));
  CHECK(plan.sparse==control.sparse&&plan.launch.y==control.launch.y&&
        plan.launch.z==control.launch.z&&plan.launch.threads==control.launch.threads);
  CHECK(plan.heads_per_block==(start>=32768?3u:control.heads_per_block));
  CHECK(plan.launch.x==24/plan.heads_per_block);
  CHECK(bytes==(start>=32768?workspace_bytes:0u));
  CHECK(lie_qwen_attention_f32_prefill_compact_route(&r,true,4,512,workspace_bytes,&plan,&bytes));
  CHECK(plan.sparse==control.sparse&&plan.launch.y==control.launch.y&&
        plan.launch.z==control.launch.z&&plan.launch.threads==control.launch.threads);
  CHECK(plan.heads_per_block==(start>=32768?4u:control.heads_per_block));
  CHECK(plan.launch.x==24/plan.heads_per_block);
  CHECK(bytes==(start>=32768?workspace_bytes:0u));
  CHECK(lie_qwen_attention_f32_prefill_compact_route(&r,true,6,512,workspace_bytes,&plan,&bytes));
  CHECK(plan.sparse==control.sparse&&plan.launch.y==control.launch.y&&
        plan.launch.z==control.launch.z&&plan.launch.threads==control.launch.threads);
  CHECK(plan.heads_per_block==(start>=32768?6u:control.heads_per_block));
  CHECK(plan.launch.x==24/plan.heads_per_block);
  CHECK(bytes==(start>=32768?workspace_bytes:0u));
  CHECK(lie_qwen_attention_f32_prefill_compact_model_route(&r,true,true,6,512,workspace_bytes,&plan,&bytes));
  CHECK(plan.sparse==control.sparse&&plan.launch.y==control.launch.y&&
        plan.launch.z==control.launch.z&&plan.launch.threads==control.launch.threads);
  CHECK(plan.heads_per_block==(start>=32768?6u:3u));
  CHECK(plan.launch.x==24/plan.heads_per_block);
  CHECK(bytes==(start>=32768?workspace_bytes:0u));
  CHECK(lie_qwen_attention_f32_prefill_compact_model_route(&r,false,true,6,512,workspace_bytes,&plan,&bytes));
  CHECK(plan.heads_per_block==(start>=32768?6u:2u));
  CHECK(bytes==(start>=32768?workspace_bytes:0u));
  CHECK(lie_qwen_attention_f32_prefill_compact_route(&r,true,6,512,workspace_bytes,&plan,&bytes));
  CHECK(!lie_qwen_attention_f32_prefill_compact_route(&r,true,1,512,workspace_bytes,&plan,&bytes));
  CHECK(!lie_qwen_attention_f32_prefill_compact_route(&r,true,5,512,workspace_bytes,&plan,&bytes));
  CHECK(!lie_qwen_attention_f32_prefill_compact_route(&r,true,7,512,workspace_bytes,&plan,&bytes));
  CHECK(plan.heads_per_block==(start>=32768?6u:control.heads_per_block));
  CHECK(lie_qwen_attention_f32_prefill_grouped_route(&r,false,true,512,workspace_bytes,&plan,&bytes));
  const unsigned compact_heads = start >= 32768 ? 3 : 2;
  CHECK(plan.heads_per_block==compact_heads&&plan.launch.x==24/compact_heads);
  CHECK(bytes==(start>=32768?workspace_bytes:0u));
  const auto saved = plan;
  const auto saved_bytes = bytes;
  if (start >= bitmap_limit) {
   CHECK(!lie_qwen_attention_f32_prefill_grouped_route(&r,true,true,512,workspace_bytes-1,&plan,&bytes));
   CHECK(!lie_qwen_attention_f32_prefill_grouped_route(&r,true,true,513,workspace_bytes,&plan,&bytes));
   CHECK(plan.launch.x==saved.launch.x&&bytes==saved_bytes);
  } else {
   CHECK(lie_qwen_attention_f32_prefill_grouped_route(&r,true,true,512,0,&plan,&bytes)&&!bytes);
   CHECK(plan.heads_per_block==(start<8192?3u:2u));
  }
 }
 lie_qwen_attention_plan plan{};
 std::size_t bytes{};
 CHECK(!lie_qwen_attention_f32_compact_four_default(compact_limit));
 CHECK(lie_qwen_attention_f32_compact_default_heads(compact_limit,true)==3u);
 const lie_qwen_attention_model_request r{chunk,compact_limit,24,2,256,4,2064,
     chunk,compact_limit+chunk,true,false,true};
 CHECK(!lie_qwen_attention_f32_prefill_route(&r,true,512,workspace_bytes,&plan,&bytes));
 return 0;
}
static int q4_quad_finalize_default() {
 constexpr unsigned chunk = 2048, frontier = 262144, capacity = frontier + 129;
 for (unsigned allocation : {65536u,67584u,131201u,frontier,capacity-1,capacity,capacity+1})
  for (unsigned start = 0; start <= frontier; start += chunk) {
   lie_qwen_attention_model_request r{chunk,start,24,2,256,4,allocation/128,
       chunk,allocation,start!=0,false,true};
   const bool reached = allocation == capacity && start >= 32768 && start < frontier;
   CHECK(lie_qwen_attention_q4_quad_finalize_default(&r) == reached);
   ++r.start_pos;
   CHECK(!lie_qwen_attention_q4_quad_finalize_default(&r));
  }
 lie_qwen_attention_model_request r{chunk,32768,24,2,256,4,capacity/128,
     chunk,capacity,true,false,true};
 CHECK(lie_qwen_attention_q4_quad_finalize_default(&r));
 r.rows = chunk - 1;
 CHECK(!lie_qwen_attention_q4_quad_finalize_default(&r));
 r.rows = chunk;
 r.last_only = true;
 CHECK(!lie_qwen_attention_q4_quad_finalize_default(&r));
 r.last_only = false;
 r.ordinary_prefill = false;
 CHECK(!lie_qwen_attention_q4_quad_finalize_default(&r));
 r.ordinary_prefill = true;
 r.sparse = false;
 CHECK(!lie_qwen_attention_q4_quad_finalize_default(&r));
 CHECK(!lie_qwen_attention_q4_quad_finalize_default(nullptr));
 return 0;
}
static int mtp_first_chunk_default() {
 for (const char* knob : {static_cast<const char*>(nullptr), "0", "1", "invalid"}) {
  const bool enabled = knob == nullptr || (knob[0] == '1' && knob[1] == 0);
  CHECK(lie_qwen_attention_f32_quad_scores(LIE_QWEN_QUAD_DENSE_DPP, false, knob) ==
        (enabled ? LIE_QWEN_QUAD_SCATTER_AR : LIE_QWEN_QUAD_DENSE_DPP));
  CHECK(lie_qwen_attention_f32_quad_scores(LIE_QWEN_QUAD_SCORE_PREFETCH, true, knob) ==
        (enabled ? LIE_QWEN_QUAD_SCATTER_PREFETCH : LIE_QWEN_QUAD_SCORE_PREFETCH));
  CHECK(lie_qwen_attention_f32_quad_scores(LIE_QWEN_QUAD_SOFTMAX_DPP, true, knob) == LIE_QWEN_QUAD_SOFTMAX_DPP);
  CHECK(lie_qwen_attention_f32_quad_scores(LIE_QWEN_QUAD_DENSE_DPP, true, knob) == LIE_QWEN_QUAD_DENSE_DPP);
  CHECK(lie_qwen_attention_f32_quad_scores(LIE_QWEN_QUAD_SCORE_PREFETCH, false, knob) == LIE_QWEN_QUAD_SCORE_PREFETCH);
  for (auto variant : {LIE_QWEN_QUAD_DENSE_DPP, LIE_QWEN_QUAD_SCORE_PREFETCH,
                       LIE_QWEN_QUAD_SOFTMAX_DPP, LIE_QWEN_QUAD_SCATTER_AR,
                       LIE_QWEN_QUAD_SCATTER_PREFETCH}) {
   const bool opt_in = variant == LIE_QWEN_QUAD_SCATTER_AR && knob && knob[0]=='1' && !knob[1];
   CHECK(lie_qwen_attention_f32_quad_key_load(variant, 4096, knob) ==
         (opt_in ? LIE_QWEN_QUAD_SCATTER_PREFETCH : variant));
   CHECK(lie_qwen_attention_f32_quad_key_load(variant, 262273, knob) == variant);
   CHECK(lie_qwen_attention_f32_quad_key_load(variant, 4095, knob) == variant);
   for (bool halo_antirez_c1 : {false, true}) {
    const bool prefetch = variant == LIE_QWEN_QUAD_SCATTER_AR &&
                          (knob ? enabled : halo_antirez_c1);
    CHECK(lie_qwen_attention_f32_quad_key_select(variant, 4096, halo_antirez_c1, knob) ==
          (prefetch ? LIE_QWEN_QUAD_SCATTER_PREFETCH : variant));
    for (auto cap : {4095u, 4097u, 16384u, 262273u})
     CHECK(lie_qwen_attention_f32_quad_key_select(variant, cap, halo_antirez_c1, knob) == variant);
   }
  }
 }
 // Overrides never authorize Q4 or AR. Score lookahead is a prerequisite.
 for (const char* knob : {static_cast<const char*>(nullptr), "0", "1", "invalid"}) {
  CHECK(lie_qwen_attention_f32_quad_variant(false, true, "1", knob) == LIE_QWEN_QUAD_DENSE_DPP);
  CHECK(lie_qwen_attention_f32_quad_variant(true, true, "0", knob) == LIE_QWEN_QUAD_DENSE_DPP);
  CHECK(lie_qwen_attention_f32_quad_variant(true, false, nullptr, knob) == LIE_QWEN_QUAD_SCORE_PREFETCH);
 }
 CHECK(lie_qwen_attention_f32_quad_variant(true, true, nullptr, nullptr) == LIE_QWEN_QUAD_SCORE_PREFETCH);
 CHECK(lie_qwen_attention_f32_quad_variant(true, true, nullptr, "1") == LIE_QWEN_QUAD_SOFTMAX_DPP);
 CHECK(lie_qwen_attention_f32_quad_variant(true, true, "1", "1") == LIE_QWEN_QUAD_SOFTMAX_DPP);
 CHECK(lie_qwen_attention_f32_quad_variant(true, true, nullptr, "0") == LIE_QWEN_QUAD_SCORE_PREFETCH);
 CHECK(lie_qwen_attention_f32_quad_variant(true, true, "1", "10") == LIE_QWEN_QUAD_SCORE_PREFETCH);
 constexpr unsigned chunk = 2048, capacity = 4096;
 const lie_qwen_attention_model_request qualified{
     chunk,0,24,2,256,4,capacity/128,chunk,capacity,false,false,true};
 CHECK(lie_qwen_attention_mtp_f32_prefill_default(&qualified));
 // Eight configured decode slots only affect prompt admission. A decode
 // row, verifier, partial prompt or restored suffix must stay on its path.
 auto c8 = qualified;
 c8.context_capacity = 16384;
 c8.mask_words = c8.context_capacity / 128;
 CHECK(lie_qwen_attention_q4_c8_dense_prefill(&c8, true));
 CHECK(!lie_qwen_attention_c8_cold_prefill(nullptr, true, true, true));
 for (unsigned flags = 0; flags < 8; ++flags) {
  const bool isolated = flags & 1, dense = flags & 2, sparse = flags & 4;
  for (unsigned i = 0; i <= 4; ++i) {
   auto request = c8;
   request.start_pos = i * chunk;
   request.sparse = i != 0;
   const auto admitted = [&]() {
    return lie_qwen_attention_c8_cold_prefill(&request, isolated, dense, sparse);
   };
   CHECK(admitted() == (isolated && i < 4 && (i ? sparse : dense)));
   request.sparse = !request.sparse;
   CHECK(!admitted());
   request.sparse = i != 0;
   ++request.start_pos;
   CHECK(!admitted());
   --request.start_pos;
   request.ordinary_prefill = false;
   CHECK(!admitted());
   request.ordinary_prefill = true;
   request.last_only = true;
   CHECK(!admitted());
   request.last_only = false;
   if (i) {
    request.mask_words = 0;
    CHECK(!admitted());
    request.mask_words = c8.mask_words;
   }
   for (unsigned n : {1u, 2u, 8u, 16u, 2047u, 2049u}) {
    request.rows = n;
    CHECK(!admitted());
   }
   request.rows = chunk;
   for (unsigned cap : {4096u, 8192u, 16383u, 16385u, 262273u}) {
    request.context_capacity = cap;
    CHECK(!admitted());
   }
  }
 }
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(nullptr, true));
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&qualified, true));
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&c8, false));
 for (unsigned rows : {1u,2u,3u,8u,16u,2047u,2049u}) {
  auto other = c8;
  other.rows = rows;
  CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&other, true));
 }
 auto other = c8;
 other.ordinary_prefill = false;
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&other, true));
 other = c8;
 other.last_only = true;
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&other, true));
 other = c8;
 other.start_pos = chunk;
 other.sparse = true;
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&other, true));
 other = c8;
 other.context_capacity = 262273;
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&other, true));
 other = c8;
 --other.scratch_rows;
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&other, true));
 other = c8;
 --other.heads;
 CHECK(!lie_qwen_attention_q4_c8_dense_prefill(&other, true));
 lie_qwen_attention_plan wide{};
 CHECK(lie_qwen_attention_f32_quad_dense_plan(&qualified, &wide));
 CHECK(wide.heads_per_block == 4 && !wide.sparse &&
       wide.launch.x == 6 && wide.launch.y == chunk &&
       wide.launch.z == 1 && wide.launch.threads == 256);
 auto full = qualified;
 full.context_capacity = 262273;
 full.mask_words = ((full.context_capacity + 3u) / 4u + 31u) / 32u;
 CHECK(!lie_qwen_attention_f32_quad_dense_plan(&full, &wide));
 for (const char* knob : {static_cast<const char*>(nullptr), "", "0", "1", "10", "invalid"}) {
  for (bool enabled : {false,true}) {
   lie_qwen_attention_plan candidate{};
   const bool opt_in = knob && knob[0]=='1' && knob[1]=='\0';
   CHECK(lie_qwen_attention_f32_quad_dispatch(&full, enabled, knob, &candidate) == opt_in);
   if (opt_in) {
    CHECK(!candidate.sparse && candidate.heads_per_block == 4 &&
          candidate.launch.x == 6 && candidate.launch.y == chunk &&
          candidate.launch.z == 1 && candidate.launch.threads == 256);
   } else {
    CHECK(candidate.launch.x == 0);
   }
   CHECK(lie_qwen_attention_f32_quad_dispatch(&qualified, enabled, knob, &candidate) == enabled);
   for (bool release_default : {false,true}) {
    const bool automatic = knob ? opt_in : release_default;
    candidate.launch.x = 37;
    CHECK(lie_qwen_attention_f32_quad_select(&full, enabled, release_default, knob, &candidate) == automatic);
    CHECK(candidate.launch.x == (automatic ? 6u : 37u));
    if (automatic) {
     CHECK(candidate.heads_per_block == 4 && !candidate.sparse && candidate.launch.y == chunk &&
           candidate.launch.z == 1 && candidate.launch.threads == 256);
    }
    CHECK(lie_qwen_attention_f32_quad_select(&qualified, enabled, release_default, knob, &candidate) == enabled);
   }
  }
 }
 auto reject = [](const lie_qwen_attention_model_request& r) {
  lie_qwen_attention_plan sentinel{};
  sentinel.launch.x = 37;
  return !lie_qwen_attention_f32_quad_dispatch(&r, true, "1", &sentinel) &&
         !lie_qwen_attention_f32_quad_select(&r, true, true, nullptr, &sentinel) &&
         sentinel.launch.x == 37;
 };
 CHECK(!lie_qwen_attention_f32_quad_dispatch(nullptr, true, "1", &wide));
 CHECK(!lie_qwen_attention_f32_quad_dispatch(&full, true, "1", nullptr));
 for (unsigned other : {8192u,16384u,262144u,262272u,262274u}) {
  auto wrong=full; wrong.context_capacity=other; CHECK(reject(wrong));
 }
 auto bad=full; bad.ordinary_prefill=false; CHECK(reject(bad));
 bad=full; bad.last_only=true; CHECK(reject(bad));
 bad=full; bad.sparse=true; CHECK(reject(bad));
 bad=full; bad.start_pos=chunk; CHECK(reject(bad));
 bad.sparse=true; CHECK(reject(bad));
 bad=full; bad.rows=1; CHECK(reject(bad));
 bad=full; bad.rows=chunk-1; CHECK(reject(bad));
 bad=full; bad.scratch_rows=chunk-1; CHECK(reject(bad));
 bad=full; bad.kv_heads=4; CHECK(reject(bad));
 bad=full; bad.head_dim=128; CHECK(reject(bad));
 for (unsigned allocation : {capacity-1,capacity+1,8192u}) {
  auto request=qualified;
  request.context_capacity=allocation;
  CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
  CHECK(!lie_qwen_attention_f32_quad_dense_plan(&request, &wide));
 }
 auto request=qualified;
 request.start_pos=chunk;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 CHECK(!lie_qwen_attention_f32_quad_dense_plan(&request, &wide));
 request=qualified;request.sparse=true;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 CHECK(!lie_qwen_attention_f32_quad_dense_plan(&request, &wide));
 request=qualified;request.rows=chunk-1;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 CHECK(!lie_qwen_attention_f32_quad_dense_plan(&request, &wide));
 request=qualified;request.last_only=true;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 CHECK(!lie_qwen_attention_f32_quad_dense_plan(&request, &wide));
 request=qualified;request.ordinary_prefill=false;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 CHECK(!lie_qwen_attention_f32_quad_dense_plan(&request, &wide));
 request=qualified;request.kv_heads=4;
 CHECK(!lie_qwen_attention_f32_quad_dense_plan(&request, &wide));
 CHECK(wide.heads_per_block == 4 && wide.launch.x == 6);
 return 0;
}
static int mtp_16k_prefill_default() {
 constexpr unsigned chunk = 2048, frontier = 8192, capacity = 16384;
 for (unsigned start = 0; start < capacity; start += chunk) {
  const lie_qwen_attention_model_request request{chunk,start,24,2,256,4,capacity/128,
      chunk,capacity,start!=0,false,true};
  CHECK(lie_qwen_attention_mtp_f32_prefill_default(&request) == (start < frontier));
  auto unqualified = request;
  ++unqualified.start_pos;
  CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&unqualified));
  unqualified = request;
  unqualified.sparse = !request.sparse;
  CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&unqualified));
 }
 const lie_qwen_attention_model_request sparse{chunk,frontier-chunk,24,2,256,4,
     capacity/128,chunk,capacity,true,false,true};
 for (unsigned allocation : {capacity-1,capacity+1,32768u}) {
  auto request = sparse;
  request.context_capacity = allocation;
  CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 }
 auto request = sparse;
 --request.rows;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 request = sparse;
 request.last_only = true;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 request = sparse;
 request.ordinary_prefill = false;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 request = sparse;
 request.mask_words = frontier/128-1;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 request = sparse;
 request.kv_heads = 4;
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 return 0;
}
static int grouped_softmax_default() {
 constexpr unsigned chunk = 2048, frontier = 65536, capacity = 67584, deep = 262144;
 for (bool q2 : {false,true})
  for (unsigned allocation : {capacity, deep+129u})
   for (unsigned start = 0; start <= deep; start += chunk) {
    lie_qwen_attention_model_request request{chunk,start,24,2,256,4,allocation/128,
        chunk,allocation,start!=0,false,true};
    const bool reached = start >= 32768 &&
        (allocation == capacity ? start < frontier : q2 && start < deep);
    CHECK(lie_qwen_attention_grouped_softmax_default(&request,q2) == reached);
    CHECK(lie_qwen_attention_q2_wave_keys_default(&request) ==
          (allocation == deep+129u && start >= 32768 && start < deep));
    CHECK(lie_qwen_attention_mtp_f32_prefill_default(&request) ==
          (allocation == deep+129u && start < deep));
    ++request.start_pos;
    CHECK(!lie_qwen_attention_grouped_softmax_default(&request,q2));
    CHECK(!lie_qwen_attention_q2_wave_keys_default(&request));
    CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
   }
 lie_qwen_attention_model_request request{chunk,32768,24,2,256,4,capacity/128,
     chunk,capacity,true,false,true};
 for (const unsigned wrong : {capacity-1,capacity+1,deep+128u,deep+130u}) {
  request.context_capacity=wrong;
  CHECK(!lie_qwen_attention_grouped_softmax_default(&request,true));
  CHECK(!lie_qwen_attention_q2_wave_keys_default(&request));
  CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 }
 request.context_capacity=capacity;
 request.rows=chunk-1;
 CHECK(!lie_qwen_attention_grouped_softmax_default(&request,true));
 request.rows=chunk;
 request.last_only=true;
 CHECK(!lie_qwen_attention_grouped_softmax_default(&request,true));
 request.last_only=false;
 request.ordinary_prefill=false;
 CHECK(!lie_qwen_attention_grouped_softmax_default(&request,true));
 request.ordinary_prefill=true;
 request.sparse=false;
 CHECK(!lie_qwen_attention_grouped_softmax_default(&request,true));
 CHECK(!lie_qwen_attention_grouped_softmax_default(nullptr,true));
 CHECK(!lie_qwen_attention_q2_wave_keys_default(nullptr));
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(nullptr));
 request.context_capacity=deep+129u;
 request.mask_words=(deep+129u)/128;
 request.sparse=true;
 CHECK(lie_qwen_attention_q2_wave_keys_default(&request));
 request.rows=chunk-1;
 CHECK(!lie_qwen_attention_q2_wave_keys_default(&request));
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 request.rows=chunk;
 request.ordinary_prefill=false;
 CHECK(!lie_qwen_attention_q2_wave_keys_default(&request));
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 request.ordinary_prefill=true;
 request.last_only=true;
 CHECK(!lie_qwen_attention_q2_wave_keys_default(&request));
 CHECK(!lie_qwen_attention_mtp_f32_prefill_default(&request));
 request.last_only=false;
 request.sparse=false;
 CHECK(!lie_qwen_attention_q2_wave_keys_default(&request));
 return 0;
}
int main() {
 CHECK(mtp_first_chunk_default() == 0);
 CHECK(mtp_16k_prefill_default() == 0);
 CHECK(point_first_block() == 0);
 CHECK(q8_merge_plan() == 0);
 CHECK(compact_decode_plan() == 0);
 CHECK(compact_decode_native_capacity() == 0);
 CHECK(!head_pair_plan());
 CHECK(!f32_compact_route());
 CHECK(!f32_bitmap_dpp_selection());
 CHECK(!grouped_softmax_default());
 CHECK(!q4_quad_finalize_default());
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
 const std::uint32_t max_blocks = 17 * 4096;
 const std::size_t capacity = max_blocks + 2 * 17 * 512;
 lie_qwen_indexer_partition_request partition_request{
     1, 0, 0, 4, 128, 4, 512, max_blocks / 32, max_blocks, capacity, true};
 const std::uint64_t prefix = UINT64_C(1) << 35;
 const std::uint64_t trunk = UINT64_C(1) | (UINT64_C(1) << 38);
 const std::uint64_t partition_bit = UINT64_C(1) << 39;
 for (std::uint32_t pos : {98302u, 98303u, 262143u, 262147u, 278530u, 278531u}) {
  partition_request.start_pos = pos;
  lie_qwen_indexer_partition_plan partition{};
  const bool selected = lie_qwen_indexer_partition_plan_make(&partition_request, &partition);
  CHECK(selected == (pos >= 98303u && pos < 278531u));
  const auto expected = selected ? trunk | partition_bit : trunk;
  CHECK(lie_qwen_indexer_partition_graph_key(trunk, selected) == expected);
  CHECK(lie_qwen_indexer_partition_graph_key(trunk | prefix, selected) == (expected | prefix));
  CHECK(lie_qwen_indexer_partition_capture_key(trunk, selected ? &partition : nullptr) == expected);
  if (selected) {
   CHECK(!partition.publish_word_scan);
   CHECK(partition.score.x == 1 && partition.score.y == 272 && partition.score.threads == 256);
   CHECK(partition.partitions.x == 17 && partition.partitions.threads == 256);
   CHECK(partition.merge.x == 1 && partition.merge.threads == 256);
   CHECK(partition.keys_offset == max_blocks && partition.ids_offset == max_blocks + 17 * 512);
   CHECK(partition.scratch_end == capacity);
  }
 }
 partition_request.start_pos = 262147;
 lie_qwen_indexer_partition_plan partition{};
 CHECK(lie_qwen_indexer_partition_plan_make(&partition_request, &partition));
 const std::uint64_t word_scan_bit = UINT64_C(1) << 56;
 partition.publish_word_scan = true;
 CHECK(lie_qwen_indexer_partition_capture_key(trunk, &partition) == (trunk | partition_bit));
 partition.publish_ordered = true;
 CHECK(lie_qwen_indexer_partition_capture_key(trunk | prefix, &partition) ==
       (trunk | prefix | partition_bit | word_scan_bit));
 --partition_request.score_capacity_words;
 CHECK(!lie_qwen_indexer_partition_plan_make(&partition_request, &partition));
 CHECK(partition.scratch_end == capacity);
 partition_request.score_capacity_words = capacity;
 partition_request.ordinary_decode = false;
 CHECK(!lie_qwen_indexer_partition_plan_make(&partition_request, &partition));
 lie_qwen_launch_grid rows;
 CHECK(lie_qwen_rows_launch_plan(17,24,256,&rows)&&rows.x==17&&rows.threads==256);
 CHECK(!lie_qwen_rows_launch_plan(UINT32_MAX,UINT32_MAX,UINT32_MAX,&rows));
 std::printf("Original attention/indexer launcher geometry matched: %u cases, long workspace %u; no GPU execution\n",comparisons,unsigned(LIE_REFERENCE_LONG_CONTEXT_WMMA));return 0;
}
