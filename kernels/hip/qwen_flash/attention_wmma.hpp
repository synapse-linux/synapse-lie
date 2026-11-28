// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared numerical body extracted from attention.hpp. Native four-query
// arithmetic/storage are preserved; the private one-query port changes packing.
#ifndef LIE_HIP_QWEN_ATTENTION_WMMA_HPP
#define LIE_HIP_QWEN_ATTENTION_WMMA_HPP
#include "scalar.hpp"
#include "f16_math.hpp"
#include <algorithm>
#include <cmath>
#if defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
#include "attention_k_wave_layout.h"
#endif
#if defined(LIE_PRIVATE_ATTN_QK_TILE_PRUNE)
#include "attention_qk_tile_visibility.h"
#if defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
#error "QK tile pruning is a separate axis from K staging ownership"
#endif
#endif
#if defined(LIE_PRIVATE_ATTN_QK_TAGGED)
#include "attention_qk_compact_tag.h"
#if defined(LIE_PRIVATE_ATTN_QK_TILE_PRUNE) || defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
#error "Compact QK tags are a separate axis from per-tile probes or K ownership"
#endif
#endif
namespace lie::qwen_hip::attention {
using scalar::SigmoidF;
using namespace f16_math;
// F16 fragments are used by attention and projection kernels below.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// Masked prefill attention on the WMMA matrix cores, ported from the Qwen
// 27B route (src/models/qwen/hip/kernels/attention_wmma.hip) to this
// model's 24 x 256 query heads over two KV heads. Wave32 fragment layout: A
// holds row L%16 and 16 contiguous k, B holds column L%16 and 16 contiguous
// k, and C element i is row 2i + L/16, column L%16. Dense blocks pack16
// queries x2 heads; native sparse blocks pack4 queries x12 heads. Private
// single-query packing uses12 live rows of one tile. Two score waves per
// row tile split the head dimension; the next K/V tile is prefetched behind S,
// softmax and PV phases. V reaches LDS transposed with one key per lane so
// the writes stay conflict-free. The optional block mask follows the model's
// sparse selection: keys at or past the query's incomplete tail block are
// always visible, earlier blocks only when their bit is set.
constexpr std::uint32_t kWmmaHeadDim = 256;
constexpr std::uint32_t kWmmaQueryHeads = 24;
constexpr std::uint32_t kWmmaKvHeads = 2;
constexpr std::uint32_t kWmmaGqa = kWmmaQueryHeads / kWmmaKvHeads;
constexpr std::uint32_t kWmmaAttnWidth = kWmmaQueryHeads * kWmmaHeadDim;
constexpr std::uint32_t kWmmaKvWidth = kWmmaKvHeads * kWmmaHeadDim;
constexpr std::uint32_t kWmmaHeads = 2;  // query heads per block, divides GQA
// Sixteen queries keep the causal-tail accumulator in registers.
constexpr std::uint32_t kWmmaQueryRows = 16;
constexpr std::uint32_t kWmmaKeys = 16;
constexpr std::uint32_t kWmmaRatio = 4;
constexpr std::uint32_t kWmmaKSteps = kWmmaHeadDim / 16;
// Row padding keeps a 16-byte-per-lane fragment read off a single bank group.
constexpr std::uint32_t kWmmaKStride = kWmmaHeadDim + 8;
// Union-mask capacity: one bit per 4-token block, 262,144 tokens of context.
constexpr std::uint32_t kWmmaMaxMaskWords = 2048;
// Separate long specialization; never enlarge the short kernel workspace.
constexpr std::uint32_t kWmmaLongMaskWords = 8192;

/// Two row layouts share the kernel. The dense window packs 16 queries x 2
/// heads (a row block is 16 queries of one head, grid.y over head pairs).
/// The native sparse window packs four queries x twelve heads into three row
/// blocks without padding. One-query qualification uses twelve live rows of one
/// tile; adjacent blocks still cover both KV heads. The key
/// tiles are gathered from the union of the block's query selections and
/// four selections overlap far less than 32 (measured at 16k depth: 846
/// versus 2,478 selected blocks against 512 per query).
#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
#define WmmaCausalAttentionKernel WmmaDensePackedVKernel
#endif
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kPackHeads,
         bool kLateV = false,
         std::uint32_t kMaskCapacity = kWmmaMaxMaskWords,
         bool kOrderedDenseK16 = false>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group = 0) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  static_assert(!kOrderedDenseK16 || (!kPackHeads && !kLateV &&
                kQueryRows == 16 && kKeys == 16));
#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
  static_assert(kOrderedDenseK16, "packed V requires an ordered, complete dense K16 tile");
#endif
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kWmmaGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(!kPackHeads || kQueryRows == 1 || kQueryRows == 4,
                "qualified sparse packing uses one or four queries");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kSTiles == (kPackHeads ? kRowBlocks : 2), "two waves per S tile");
  static_assert(2 * kSTiles <= 8, "score tiles fit the eight waves");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");
#if defined(LIE_PRIVATE_ATTN_QK_TILE_PRUNE) || defined(LIE_PRIVATE_ATTN_QK_TAGGED)
  static_assert(kPackHeads && kQueryRows==4 && kKeys==16 &&
                kMaskCapacity==kWmmaMaxMaskWords,
                "private QK pruning retains native four-query sparse geometry");
#endif
#if defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
  static_assert(kPackHeads && kQueryRows == 4 && kKeys == 16 &&
                kMaskCapacity == kWmmaMaxMaskWords,
                "private wave-owned K staging retains native sparse four-query geometry");
  static_assert(kWmmaKStride == LIE_ATTN_K_STAGE_K_STRIDE &&
                kVtStride == LIE_ATTN_K_STAGE_V_STRIDE &&
                kHeadDim == LIE_ATTN_K_STAGE_DIM,
                "packet ownership is specific to the native K/V LDS alias");
#if defined(__AMDGCN_WAVEFRONT_SIZE)
  static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "wave-owned K staging requires wave32");
#endif
#endif

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? linear / kWmmaKvHeads : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? linear % kWmmaKvHeads : blockIdx.y / (kWmmaGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kWmmaGqa
                 : (kv_head * kWmmaGqa) +
                       ((blockIdx.y % (kWmmaGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kWmmaGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kWmmaGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kWmmaGqa);
  };

  constexpr std::uint32_t kKvLdsHalves =
      (kKeys * kWmmaKStride > kHeadDim * kVtStride) ? (kKeys * kWmmaKStride)
                                                    : (kHeadDim * kVtStride);
  __shared__ __half kv_lds[kKvLdsHalves];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  __shared__ float s_lds[2][kSTiles][16][17];
  __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];
#if defined(LIE_PRIVATE_ATTN_QK_TILE_PRUNE)
  // Four integer producers reuse the existing post-K block barrier. The
  // original loop-entry barrier retires readers before the next overwrite.
  __shared__ std::uint32_t qk_query_live[4];
#endif

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q +
        (static_cast<std::size_t>(live ? local_query : 0) * kWmmaAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Each query contributes a 512-block selection plus its incomplete tail.
  // Four-query storage remains exactly unchanged. The same LDS
  // stores a mask for arbitrary wider selections used by operator callers.
  constexpr unsigned kListCapacity =
      kPackHeads ? kQueryRows * 512 + kQueryRows : 4 * 512 + 4;
  // Keep compact selection semantics unchanged; wider operator masks use
  // the separate full-word union storage. Every specialization is bounded.
  static_assert(kMaskCapacity == kWmmaMaxMaskWords ||
                (kPackHeads && kMaskCapacity == kWmmaLongMaskWords),
                "supported sparse mask workspace");
  constexpr unsigned kUnionCapacity =
      kMaskCapacity > kListCapacity ? kMaskCapacity : kListCapacity;
  constexpr unsigned kLocalWords = (kMaskCapacity + 255) / 256;
  __shared__ unsigned union_words[kUnionCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
    const unsigned word_count = (n_blocks + 31) / 32;
    const unsigned words_per_thread = (word_count + 255) / 256;
    unsigned local_words[kLocalWords];
    unsigned count = 0;
#pragma unroll
    for (unsigned j = 0; j < kLocalWords; ++j) {
      const unsigned w = tid * words_per_thread + j;
      unsigned bits = 0;
      if (j < words_per_thread && w < word_count) {
        for (unsigned r = 0; r < live_rows; ++r)
          bits |= mask[size_t(query_start + r) * mask_words + w];
        if (w * 32 >= tail_block)
          bits = ~0u;
        else if ((w + 1) * 32 > tail_block)
          bits |= ~0u << (tail_block % 32);
        if ((w + 1) * 32 > n_blocks)
          bits &= (1u << (n_blocks % 32)) - 1u;
      }
      local_words[j] = bits;
      count += __popc(bits);
    }
    unsigned scan = count;
#pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
      unsigned before = __shfl_up(scan, offset, 32);
      if (lane >= offset)
        scan += before;
    }
    if (lane == 31)
      wave_counts[wave] = scan;
    __syncthreads();
    unsigned prefix = scan - count;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      if (w < wave)
        prefix += wave_counts[w];
      selected += wave_counts[w];
    }
    compact = selected <= kListCapacity;
#pragma unroll
    for (unsigned j = 0; j < kLocalWords; ++j) {
      const unsigned word = tid * words_per_thread + j;
      unsigned bits = local_words[j];
      if (compact) {
#if defined(LIE_PRIVATE_ATTN_QK_TAGGED)
        // Prepare once per selected mask word, outside the key-tile sweep.
        // Four flags occupy unused high bits of each original 16-bit block ID.
        // Only these local four words live across the bit-emission loop.
        unsigned visible[4] = {};
        if(bits) {
#pragma unroll
          for(unsigned row=0;row<4;++row) {
            if(row<live_rows)
              visible[row]=lie_attn_qk_visible_word(
                  mask[size_t(query_start+row)*mask_words+word],word,
                  start_pos+query_start+row);
          }
        }
#endif
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
#if defined(LIE_PRIVATE_ATTN_QK_TAGGED)
          union_words[prefix++] = lie_attn_qk_tag_block(word*32+bit,bit,
              visible[0],visible[1],visible[2],visible[3]);
#else
          union_words[prefix++] = word * 32 + bit;
#endif
          bits &= bits - 1;
        }
      } else if (j < words_per_thread && word < word_count) {
        union_words[word] = bits;
      }
    }
    __syncthreads();
  }
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_words[b / 32] >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
#if defined(LIE_PRIVATE_ATTN_QK_TAGGED)
    std::uint32_t query_flags;
#endif
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if constexpr (kOrderedDenseK16) {
      // The admission plan selects a complete first PP2048 chunk.
      // Each 16-query group ends at a complete, consecutive K16 tile.
      tile.block[0] = b;
      tile.count = b < n_blocks ? kBlocksPerTile : 0;
      return b + tile.count;
    }
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
#if defined(LIE_PRIVATE_ATTN_QK_TAGGED)
      tile.query_flags=0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const bool have=b+i<selected;
        const unsigned entry=have?union_words[b+i]:0;
        tile.block[i]=have?lie_attn_qk_tag_id(entry):n_blocks;
        tile.query_flags|=lie_attn_qk_tag_flags(entry);
      }
#else
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i)
        tile.block[i] = b + i < selected ? union_words[b + i] : n_blocks;
#endif
      return b + tile.count;
    }
#if defined(LIE_PRIVATE_ATTN_QK_TAGGED)
    // Wider/full-word masks retain native QK. No per-tile mask probing and
    // no timing-derived context cutoff is introduced by this fallback.
    tile.query_flags=15u;
#endif
    tile.count = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    if constexpr (kOrderedDenseK16) {
      return tile.block[0] * ratio + r;
    }
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base =
      v_cache + (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = k_cache + (static_cast<std::size_t>(kv_head) * kHeadDim);
#if defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
  static_assert(kKRegs == LIE_ATTN_K_STAGE_PACKETS_PER_THREAD,
                "each thread retains the same two K vectors");
  // This integer map changes the writer, never a K source/destination pair.
  // Hoist its coordinates out of the key sweep; no lookup table or LDS is added.
  std::uint32_t k_stage_packet[kKRegs];
#pragma unroll
  for (std::uint32_t n = 0; n < kKRegs; ++n)
    k_stage_packet[n] = lie_attn_k_wave_packet(tid, n);
#endif

#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
  static_assert(kKRegs == 2 && kVRegs == 2);
  struct Packets {
    uint4 first, second;
  };
  const auto load_v = [&](const Tile& tile) -> Packets {
    const unsigned tile_index = tile.block[0] / kBlocksPerTile;
    const auto* packed = reinterpret_cast<const uint4*>(v_cache) +
        (static_cast<std::size_t>(tile_index) * kWmmaKvHeads + kv_head) * kHeadDim * 2;
    return {packed[tid], packed[tid + 256]};
  };
  const auto load_k_packet = [&](const Tile& tile, unsigned packet) {
    const unsigned index = tid + packet * 256;
    const unsigned key_position = tile_key(tile, index / (kHeadDim / 8));
    const unsigned offset = (index % (kHeadDim / 8)) * 8;
    return key_position < context_end
        ? *reinterpret_cast<const uint4*>(k_base + static_cast<std::size_t>(key_position) * kWmmaKvWidth + offset)
        : make_uint4(0, 0, 0, 0);
  };
  const auto load_k = [&](const Tile& tile) -> Packets {
    return {load_k_packet(tile, 0), load_k_packet(tile, 1)};
  };
  Packets k_cur{}, v_cur{}, k_pre{}, v_pre{};
  Tile cur, pre;
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    k_cur = load_k(cur);
    v_cur = load_v(cur);
  }
#else
  const auto load_v = [&](const Tile& tile, uint4* dst) {
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    const auto* src =
        v_base +
        (static_cast<std::size_t>(live ? key_position : 0) * kWmmaKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  // Native: a wave reads one key row's 512 contiguous bytes. The private
  // ownership experiment changes lane/source grouping; measure its coalescing.
  const auto load_k = [&](const Tile& tile, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
#if defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
      const std::uint32_t packet = k_stage_packet[n];
      const std::uint32_t key_position = tile_key(tile, packet / 33u);
      const std::uint32_t d8 = (packet % 33u) * 8u;
#else
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
#endif
      const bool live = key_position < context_end;
      dst[n] =
          live ? *reinterpret_cast<const uint4*>(
                     k_base +
                     (static_cast<std::size_t>(key_position) * kWmmaKvWidth) +
                     d8)
               : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  uint4 k_cur[kKRegs];
  uint4 v_cur[kVRegs];
  uint4 k_pre[kKRegs];
  uint4 v_pre[kVRegs];
  Tile cur;
  Tile pre;
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_cur);
    load_v(cur, v_cur);
  }
#endif

  while (cur.count != 0) {
    // --- stage K from the registers the previous iteration prefetched
#if defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
    // Only this wave read the prior V cells that its K packets overwrite.
    // Wave synchronization must order those LDS reads before these writes.
    // All lanes participate; other shared buffers are not written here.
    __syncwarp();
#else
    __syncthreads();
#endif
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
#if defined(LIE_PRIVATE_ATTN_WAVE_OWNED_K)
      *reinterpret_cast<uint4*>(&kv_lds[k_stage_packet[n] * 8u]) = k_cur[n];
#else
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&kv_lds[(key_row * kWmmaKStride) + d8]) =
#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
          n == 0 ? k_cur.first : k_cur.second;
#else
          k_cur[n];
#endif
#endif
    }
#if defined(LIE_PRIVATE_ATTN_QK_TILE_PRUNE)
    if(tid<4) {
      const std::uint32_t query=query_start+tid;
      qk_query_live[tid]=query<n_tokens && mask!=nullptr &&
          lie_attn_qk_query_tile_live(cur.block,cur.count,start_pos+query,
              mask+static_cast<std::size_t>(query)*mask_words,mask_words);
    }
#endif
    // Keep this block barrier in both variants: QK consumes K across waves;
    // it also retires the prior PV reads before later S/P/row-scale writes.
    __syncthreads();

    // --- prefetch the next tile. Everything below covers its latency.
    cursor = gather_tile(cursor, pre);
    if (pre.count != 0) {
#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
      k_pre = load_k(pre);
      v_pre = load_v(pre);
#else
      load_k(pre, k_pre);
      if constexpr (!kLateV)
        load_v(pre, v_pre);
#endif
    }

    // --- S = Q K^T ---
    if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#if defined(LIE_PRIVATE_ATTN_QK_TILE_PRUNE)
      // Row tiles cover queries(0,1),(1,2),(2,3). If both are wholly masked,
      // their scores are discarded by the unchanged softmax. Publish zeros
      // rather than leaving score LDS uninitialized. PV always runs unchanged,
      // including multiplication by zero and its NaN/Inf behavior.
      if(qk_query_live[(s_rb*16)/kWmmaGqa] |
         qk_query_live[(s_rb*16+15)/kWmmaGqa]) {
#elif defined(LIE_PRIVATE_ATTN_QK_TAGGED)
      if(cur.query_flags & ((1u<<((s_rb*16)/kWmmaGqa)) |
                            (1u<<((s_rb*16+15)/kWmmaGqa)))) {
#endif
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&kv_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
      }
#if defined(LIE_PRIVATE_ATTN_QK_TILE_PRUNE) || defined(LIE_PRIVATE_ATTN_QK_TAGGED)
      }
#endif
      // Each half writes its own slot; the reader sums them.
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
    __syncthreads();

    // QK has finished reading K. V and softmax P use separate LDS, so
    // their writes can share the barrier at the end of softmax.
    {
#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
#pragma unroll
      for (std::uint32_t packet = 0; packet < kVRegs; ++packet) {
        const unsigned index = tid + packet * 256;
        const unsigned dim = index / 2;
        const unsigned key = (index % 2) * 8;
        *reinterpret_cast<uint4*>(&kv_lds[dim * kVtStride + key]) =
            packet == 0 ? v_cur.first : v_cur.second;
      }
#else
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        const auto* packed = reinterpret_cast<const __half*>(&v_cur[j]);
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          kv_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
        }
      }
#endif
    }
#if !defined(LIE_QWEN_PACKED_DENSE_V_BODY)
    if constexpr (kLateV) {
      if (pre.count != 0)
        load_v(pre, v_pre);
    }
#endif

    // --- online softmax: kSoftmaxLanes threads per query row ---
    {
      const std::uint32_t rg = tid / kSoftmaxLanes;
      if (rg < kRows) {
        const std::uint32_t seg = tid % kSoftmaxLanes;
        constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
        const std::uint32_t rb = rg / 16;
        const std::uint32_t row = rg % 16;
        const std::uint32_t local_query = row_query(rb, row);
        const bool live_row = row_live(rb, row);
        const std::uint32_t absolute_query = start_pos + local_query;
        // Keys in the query's own incomplete block are always visible; earlier
        // blocks follow the selection mask.
        const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
        const std::uint32_t* words =
            mask == nullptr || !live_row
                ? nullptr
                : mask + static_cast<std::size_t>(local_query) * mask_words;
        float part_max = -INFINITY;
        float vals[kPerLane];
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m) {
          const std::uint32_t col = (seg * kPerLane) + m;
          const std::uint32_t key_position = tile_key(cur, col);
          bool valid = live_row && key_position <= absolute_query &&
                       key_position < context_end;
          if (valid && words != nullptr && key_position < tail_start) {
            const std::uint32_t b = key_position / ratio;
            valid = ((words[b / 32] >> (b % 32)) & 1u) != 0u;
          }
          const std::uint32_t tile = ((col / 16) * kRowBlocks) + rb;
          vals[m] = valid ? (s_lds[0][tile][row][col % 16] +
                             s_lds[1][tile][row][col % 16])
                          : -INFINITY;
          part_max = fmaxf(part_max, vals[m]);
        }
#pragma unroll
        for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
          part_max = fmaxf(part_max, __shfl_xor(part_max, off));
        }
        const float prev_max = running_max;
        const float next_max = fmaxf(prev_max, part_max);
        const float prior_scale =
            isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
        float part_sum = 0.0F;
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m) {
          const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
          part_sum += w;
          p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
        }
#pragma unroll
        for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
          part_sum += __shfl_xor(part_sum, off);
        }
        running_max = next_max;
        running_sum = (running_sum * prior_scale) + part_sum;
        if (seg == 0) {
          row_scale[rg] = prior_scale;
        }
      }
    }
    __syncthreads();

    // --- rescale the running O by the new maximum. A lane touches only rows
    // 2i + half_id, so the factors are read once per row block.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }

    // --- O += P V ---
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] = LoadFrag(
            &kv_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = cur.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > start_pos + query_start) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            kv_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }

#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
    if (pre.count == 0)
      break;
    k_cur = k_pre;
    v_cur = v_pre;
#else
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      k_cur[n] = k_pre[n];
    }
#pragma unroll
    for (std::uint32_t n = 0; n < kVRegs; ++n) {
      v_cur[n] = v_pre[n];
    }
#endif
    cur = pre;
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  __syncthreads();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kWmmaAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        out[offset] = value;
      }
    }
  }
}
#if defined(LIE_QWEN_PACKED_DENSE_V_BODY)
#undef WmmaCausalAttentionKernel
#endif

}
#endif
