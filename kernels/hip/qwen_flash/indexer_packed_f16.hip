// SPDX-License-Identifier: MIT
// Native F32 refine follows Gufo f783fedb, see third_party/gufo/LICENSE.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "lie/qwen_indexer_packed.h"
#include "indexer_packed_bounds.hpp"
#include <cstdint>

namespace {
struct IndexerProbe {
  const float* query;
  const void* key;
  std::uint16_t* packed_query;
  std::uint16_t* packed_key;
  float2* query_norm;
  float2* key_norm;
  float* score;
  // Keep the measured kernel argument layout without a second score array.
  float* unused_bound_slot;
  float* cutoff;
  std::uint32_t* mask;
  const std::uint32_t* position;
  unsigned rows, first, keys, pitch, mask_pitch;
};

// Each row can publish from a compact set of exact score and key pairs.
// Larger shortlists fall back to the existing full-length exact buffer.
inline constexpr unsigned indexer_list_capacity=4096;
struct IndexerExactList {
  std::uint32_t* counts;
  std::uint64_t* ranks;
};

constexpr unsigned width = 128, heads = 4, ratio = 4, budget = 512;
constexpr unsigned wave = 32, threads = 128, tile = 16;
constexpr unsigned group_rows = threads / wave * (tile / heads);
constexpr unsigned histogram_bins = 4096, bin_shift = packed_bounds::shift;

__device__ unsigned complete(const IndexerProbe& p, unsigned row) {
  return (*p.position + p.first + row + 1) / ratio;
}
__device__ std::uint16_t normal_or_zero(std::uint16_t bits) {
  // Charge any subnormal flush to the operand bound.
  return (bits & 0x7c00u) ? bits : std::uint16_t{0};
}
__device__ float unpack(std::uint16_t x) {
  return __half2float(__ushort_as_half(x));
}

__global__ void PrepareQuery(IndexerProbe p) {
  const unsigned row = blockIdx.x;
  const unsigned lane = threadIdx.x;
  const auto base = static_cast<std::size_t>(row) * heads * width;
  float sum = 0.0f, error = 0.0f;
  bool valid = true;
  for (unsigned i = lane; i < heads * width; i += wave) {
    const float x = p.query[base + i];
    const bool admissible = isfinite(x) && fabsf(x) <= 65504.0f;
    valid &= admissible;
    const auto bits = admissible ? normal_or_zero(__half_as_ushort(__float2half_rn(x)))
                                 : std::uint16_t{0};
    p.packed_query[base + i] = bits;
    if (admissible) {
      sum += fabsf(x);
      error += fabsf(x - unpack(bits));
    }
  }
  for (unsigned delta = 16; delta; delta /= 2) {
    sum += __shfl_xor(sum, delta, wave);
    error += __shfl_xor(error, delta, wave);
    valid &= __shfl_xor(static_cast<unsigned>(valid), delta, wave) != 0;
  }
  if (!lane)
    p.query_norm[row] = valid ? make_float2(sum * 0x1.0001p0f, error * 0x1.0001p0f)
                              : make_float2(INFINITY, INFINITY);
}

__global__ void PrepareKey(IndexerProbe p) {
  const unsigned key = blockIdx.x * (threads / wave) + threadIdx.x / wave;
  if (key >= p.keys) return;
  const unsigned lane = threadIdx.x % wave;
  const auto base = static_cast<std::size_t>(key) * width;
  const auto* original = static_cast<const __half*>(p.key);
  float largest = 0.0f, error = 0.0f;
  bool valid = true;
  for (unsigned i = lane; i < width; i += wave) {
    const float x = __half2float(original[base + i]);
    const bool admissible = isfinite(x);
    valid &= admissible;
    const auto bits = admissible ? normal_or_zero(__half_as_ushort(original[base+i]))
                                 : std::uint16_t{0};
    p.packed_key[base + i] = bits;
    if (admissible) {
      largest = fmaxf(largest, fabsf(x));
      error = fmaxf(error, fabsf(x - unpack(bits)));
    }
  }
  for (unsigned delta = 16; delta; delta /= 2) {
    largest = fmaxf(largest, __shfl_xor(largest, delta, wave));
    error = fmaxf(error, __shfl_xor(error, delta, wave));
    valid &= __shfl_xor(static_cast<unsigned>(valid), delta, wave) != 0;
  }
  if (!lane)
    p.key_norm[key] = valid ? make_float2(largest, error) : make_float2(INFINITY, INFINITY);
}

using F16Tile = _Float16 __attribute__((ext_vector_type(16)));
using Accum = float __attribute__((ext_vector_type(8)));

// Consecutive K rows start 16 bytes apart modulo LDS bank address.
constexpr unsigned key_stride=width+8;

__device__ F16Tile load_padded_key(const std::uint16_t* row) {
  union TileWords { F16Tile frag; uint4 words[2]; } tile_words;
  tile_words.words[0]=*reinterpret_cast<const uint4*>(row);
  tile_words.words[1]=*reinterpret_cast<const uint4*>(row+8);
  return tile_words.frag;
}

__global__ __launch_bounds__(threads) void BoundScores(IndexerProbe p) {
  // 4 query heads per query row in A. All four waves share the same 16 K rows.
  alignas(32) __shared__ std::uint16_t keys[tile * key_stride];
  const unsigned lane = threadIdx.x % wave;
  const unsigned col = lane % tile;
  const unsigned base_key = blockIdx.x * tile;
  for (unsigned v = threadIdx.x; v < tile * width / 8; v += threads) {
    const unsigned key = base_key + (v * 8) / width;
    const auto* input = reinterpret_cast<const uint4*>(p.packed_key);
    reinterpret_cast<uint4*>(keys)[v+(v/(width/8))] = key < p.keys
        ? input[static_cast<std::size_t>(base_key) * (width / 8) + v]
        : uint4{};
  }
  __syncthreads();
  const unsigned first = blockIdx.y * group_rows + threadIdx.x / wave * (tile / heads);
  const unsigned query_index = first + col / heads;
  const auto* q = p.packed_query +
      (static_cast<std::size_t>(query_index < p.rows ? query_index : 0) * heads + col % heads) * width;
  const auto* k = keys + col * key_stride;
  Accum accum{};
  for (unsigned d = 0; d < width; d += tile) {
    const auto af = *reinterpret_cast<const F16Tile*>(q + d);
    const auto bf=load_padded_key(k+d);
    accum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, accum);
  }
  const unsigned key = base_key + col;
  for (unsigned row = 0; row < tile / heads; ++row) {
    const float h0 = fmaxf(accum[2 * row], 0.0f);
    const float h2 = fmaxf(accum[2 * row + 1], 0.0f);
    const float h1 = __shfl_xor(h0, 16, wave);
    const float h3 = __shfl_xor(h2, 16, wave);
    const unsigned qrow = first + row;
    if (lane >= tile || qrow >= p.rows || key >= p.keys) continue;
    const unsigned visible = complete(p, qrow);
    if (visible <= budget || key >= visible) continue;
    const float2 a = p.query_norm[qrow];
    const float2 b = p.key_norm[key];
    const float score = ((h0 + h1) + h2) + h3;
    const float magnitude = a.x * b.x + (a.x + a.y) * (b.x + b.y);
    // Operand error by L1 * L-infinity and a separate allowance for both
    // F32 evaluation orders, directed-bound construction and tiny terms.
    const float error = (a.y * b.x + (a.x + a.y) * b.y + 0x1p-12f * magnitude)
                        * 0x1.0001p0f + 0x1p-30f;
    const auto at = static_cast<std::size_t>(qrow) * p.pitch + key;
    const bool bounded = isfinite(error);
    const float lower = bounded ? fmaxf(0.0f, score - error) : 0.0f;
    const float upper = bounded ? score + error : INFINITY;
    p.score[at] = __uint_as_float(packed_bounds::pack(
        __float_as_uint(lower), __float_as_uint(upper)));
  }
}

__global__ void Threshold(IndexerProbe p) {
  __shared__ unsigned histogram[histogram_bins];
  __shared__ unsigned sample;
  __shared__ unsigned wave_totals[256/wave];
  const unsigned row = blockIdx.x;
  const unsigned count = complete(p, row);
  if (count <= budget) return;
  const auto* low = p.score + static_cast<std::size_t>(row) * p.pitch;
  if (threadIdx.x == 0) sample = 0;
  for (unsigned i = threadIdx.x; i < histogram_bins; i += blockDim.x)
    histogram[i] = 0;
  __syncthreads();
  atomicMax(&sample, packed_bounds::lower_bin(__float_as_uint(low[threadIdx.x])));
  __syncthreads();
  const unsigned sampled_bin = sample;
  const unsigned first = sampled_bin > 2047 ? sampled_bin - 2047 : 0;
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
    const unsigned code = packed_bounds::lower_bin(__float_as_uint(low[i]));
    atomicAdd(&histogram[code <= first ? 0u : min(code - first, histogram_bins - 1)], 1u);
  }
  __syncthreads();
  // Descending ranges of 16 bins, with the same inclusive rank as
  // FindHistogramThreshold<16> in the retained F32 indexer (Gufo MIT).
  constexpr unsigned bins_per_thread=histogram_bins/256;
  const unsigned high=histogram_bins-1-threadIdx.x*bins_per_thread;
  const unsigned lane=threadIdx.x%wave, warp=threadIdx.x/wave;
  unsigned amount=0;
#pragma unroll
  for (unsigned j=0;j<bins_per_thread;++j)
    amount+=histogram[high-j];
  unsigned scan=amount;
#pragma unroll
  for (unsigned distance=1;distance<wave;distance*=2) {
    const unsigned prior=__shfl_up(scan,distance,wave);
    if (lane>=distance) scan+=prior;
  }
  if (lane==wave-1) wave_totals[warp]=scan;
  __syncthreads();
  unsigned before=scan-amount;
  for (unsigned w=0;w<warp;++w) before+=wave_totals[w];
  if (before<budget && before+amount>=budget) {
    for (unsigned j=0;j<bins_per_thread;++j) {
      const unsigned bin=high-j;
      before+=histogram[bin];
      if (before>=budget) {
        p.cutoff[row]=bin ? __uint_as_float((bin+first)<<bin_shift) : 0.0f;
        break;
      }
    }
  }
}

constexpr unsigned refine_threads=128, refine_keys=1024;

__device__ float exact_score_wave(const float* query, const __half* key, unsigned lane) {
#pragma clang fp reassociate(off)
  float values[4];
#pragma unroll
  for (unsigned i=0;i<4;++i) values[i]=__half2float(key[lane+i*wave]);
  float total=0.0f;
#pragma unroll
  for (unsigned head=0;head<heads;++head) {
    const float* q=query+head*width;
    float sum=0.0f;
#pragma unroll
    for (unsigned i=0;i<4;++i)
      sum=fmaf(q[lane+i*wave],values[i],sum);
#pragma unroll
    for (unsigned delta=16;delta;delta/=2)
      sum+=__shfl_down(sum,delta,wave);
    total+=fmaxf(sum,0.0f);
  }
  return total;
}

// Key indices fit in 16 bits through a physical prefix of 262,144.
constexpr unsigned key_mask=65535;
__device__ std::uint64_t rank_of(float score,unsigned key) {
  return (static_cast<std::uint64_t>(__float_as_uint(score))<<16) | (key_mask-key);
}

template<bool Overflow>
__global__ void Refine(IndexerProbe p, IndexerExactList list) {
  const unsigned row=blockIdx.y;
  const unsigned begin=blockIdx.x*refine_keys;
  const unsigned limit=complete(p,row);
  if (limit<=budget || begin>=limit) return;
  if constexpr (Overflow) {
    if (list.counts[row]<=indexer_list_capacity) return;
  }
  const unsigned lane=threadIdx.x%wave, warp=threadIdx.x/wave;
  const unsigned end=min(begin+refine_keys,limit);
  const auto base=static_cast<std::size_t>(row)*p.pitch;
  const auto cutoff=__float_as_uint(p.cutoff[row]);
  __shared__ unsigned count, output_first;
  __shared__ unsigned candidates[refine_keys];
  if (threadIdx.x==0) count=0;
  __syncthreads();
  for (unsigned key=begin+threadIdx.x;key<end;key+=refine_threads) {
    const auto at=base+key;
    const auto upper=packed_bounds::upper_bits(__float_as_uint(p.score[at]));
    if constexpr (Overflow) p.score[at]=0.0f;
    if (upper>=cutoff)
      candidates[atomicAdd(&count,1u)]=key;
  }
  __syncthreads();
  if constexpr (!Overflow) {
    if (threadIdx.x==0) output_first=count ? atomicAdd(list.counts+row,count) : 0;
    __syncthreads();
    // A racing tile can overflow a previously populated row. No packed
    // element from that row will be consumed once all counts are visible.
    if (output_first+count>indexer_list_capacity) return;
  }
  const auto* query=p.query+static_cast<std::size_t>(row)*heads*width;
  for (unsigned i=warp;i<count;i+=refine_threads/wave) {
    const unsigned key=candidates[i];
    const auto* original=static_cast<const __half*>(p.key)+static_cast<std::size_t>(key)*width;
    const float result=exact_score_wave(query,original,lane);
    if (!lane) {
      if constexpr (Overflow) p.score[base+key]=result;
      else list.ranks[static_cast<std::size_t>(row)*indexer_list_capacity+output_first+i]=rank_of(result,key);
    }
  }
}

__global__ void PublishExactList(IndexerProbe p, IndexerExactList list) {
  constexpr unsigned bins=256;
  const unsigned row=blockIdx.x;
  const unsigned visible=complete(p,row);
  auto* mask=p.mask+static_cast<std::size_t>(row)*p.mask_pitch;
  const bool dense=visible<=budget;
  for (unsigned word=threadIdx.x;word<p.mask_pitch;word+=blockDim.x)
    mask[word]=dense ? ~0u : 0u;
  if (dense) return;
  const unsigned retained=list.counts[row];
  const bool overflow=retained>indexer_list_capacity;
  const unsigned length=overflow ? visible : retained;
  const auto* dense_scores=p.score+static_cast<std::size_t>(row)*p.pitch;
  const auto* ranks=list.ranks+static_cast<std::size_t>(row)*indexer_list_capacity;
  const auto read_rank=[&](unsigned i) {
    return overflow ? rank_of(dense_scores[i],i) : ranks[i];
  };
  __shared__ unsigned histogram[bins];
  __shared__ unsigned remaining, matches;
  __shared__ std::uint64_t prefix;
  if (threadIdx.x==0) {
    remaining=budget;
    matches=length;
    prefix=0;
  }
  __syncthreads();
  for (unsigned bits=48;bits && matches!=remaining;) {
    bits-=8;
    const auto high_mask=~std::uint64_t{0}<<(bits+8);
    histogram[threadIdx.x]=0;
    __syncthreads();
    for (unsigned i=threadIdx.x;i<length;i+=blockDim.x) {
      const auto score=read_rank(i);
      if ((score&high_mask)==prefix) atomicAdd(&histogram[(score>>bits)&255u],1u);
    }
    __syncthreads();
    if (threadIdx.x==0) {
      for (unsigned bin=bins;bin-- > 0;) {
        if (histogram[bin]>=remaining) {
          matches=histogram[bin];
          prefix|=static_cast<std::uint64_t>(bin)<<bits;
          break;
        }
        remaining-=histogram[bin];
      }
    }
    __syncthreads();
  }
  for (unsigned i=threadIdx.x;i<length;i+=blockDim.x) {
    const auto score=read_rank(i);
    if (score>=prefix) {
      const unsigned key=key_mask-static_cast<unsigned>(score&key_mask);
      atomicOr(&mask[key/32],1u<<(key%32));
    }
  }
}

void preview_indexer(const IndexerProbe& p, hipStream_t stream, bool prepare_keys) {
  PrepareQuery<<<p.rows, wave, 0, stream>>>(p);
  if (prepare_keys)
    PrepareKey<<<(p.keys + threads / wave - 1) / (threads / wave), threads, 0, stream>>>(p);
  BoundScores<<<dim3((p.keys + tile - 1) / tile, (p.rows + group_rows - 1) / group_rows),
      threads, 0, stream>>>(p);
  Threshold<<<p.rows, 256, 0, stream>>>(p);
}

hipError_t publish_indexer(const IndexerProbe& p, const IndexerExactList& list, hipStream_t stream) {
  const auto status=hipMemsetAsync(list.counts,0,p.rows*sizeof(*list.counts),stream);
  if (status!=hipSuccess) return status;
  const auto grid=dim3((p.keys+refine_keys-1)/refine_keys,p.rows);
  Refine<false><<<grid,refine_threads,0,stream>>>(p,list);
  Refine<true><<<grid,refine_threads,0,stream>>>(p,list);
  PublishExactList<<<p.rows,256,0,stream>>>(p,list);
  return hipGetLastError();
}

constexpr unsigned model_rows=512, model_pitch=65600;
constexpr unsigned max_keys=65536;

struct alignas(LIE_QWEN_INDEXER_PACKED_SCRATCH_ALIGNMENT) PackedWorkspace {
  std::uint16_t packed_query[std::size_t{model_rows}*heads*width];
  std::uint16_t packed_key[std::size_t{max_keys}*width];
  float2 query_norm[model_rows];
  float2 key_norm[max_keys];
  float cutoff[model_rows];
  std::uint32_t counts[model_rows];
  std::uint64_t ranks[std::size_t{model_rows}*indexer_list_capacity];
};
static_assert(sizeof(PackedWorkspace)==LIE_QWEN_INDEXER_PACKED_SCRATCH_BYTES);
static_assert(alignof(PackedWorkspace)>=alignof(uint4));
static_assert(alignof(PackedWorkspace)>=alignof(F16Tile));
static_assert((std::size_t{model_rows}*model_pitch*sizeof(float))%alignof(PackedWorkspace)==0);
} // namespace

extern "C" bool lie_hip_qwen_indexer_packed_f16(
    const lie_qwen_indexer_pair_binding* binding, std::uint32_t start,
    std::size_t score_storage_bytes, void* stream_handle) {
  void* workspace=nullptr;
  if (!lie_qwen_indexer_packed_workspace(binding, start, score_storage_bytes, &workspace))
    return false;
  auto& memory=*static_cast<PackedWorkspace*>(workspace);
  const unsigned visible=(start+binding->first_token+binding->rows)/ratio;
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const IndexerProbe probe{binding->query,binding->keys,memory.packed_query,
    memory.packed_key,memory.query_norm,memory.key_norm,binding->scores,nullptr,
    memory.cutoff,binding->mask,binding->position,binding->rows,binding->first_token,
    visible,binding->max_blocks,binding->mask_words};
  preview_indexer(probe,stream,true);
  return publish_indexer(probe,{memory.counts,memory.ranks},stream)==hipSuccess;
}

extern "C" bool lie_hip_qwen_indexer_packed_f16_chunk(
    const lie_qwen_indexer_pair_binding* binding, std::uint32_t start,
    std::size_t score_storage_bytes, void* stream_handle) {
  void* workspace=nullptr;
  if (!lie_qwen_indexer_packed_chunk_workspace(binding,start,score_storage_bytes,&workspace))
    return false;
  auto& memory=*static_cast<PackedWorkspace*>(workspace);
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const unsigned complete_chunk=(start+binding->rows)/ratio;
  IndexerProbe probe{binding->query,binding->keys,memory.packed_query,
    memory.packed_key,memory.query_norm,memory.key_norm,binding->scores,nullptr,
    memory.cutoff,binding->mask,binding->position,model_rows,0,complete_chunk,
    binding->max_blocks,binding->mask_words};
  // PoolIndexerBlocks has published this full PP2048 prefix on the same
  // stream. Only the prepared key view survives across the four slices.
  PrepareKey<<<(complete_chunk+threads/wave-1)/(threads/wave),threads,0,stream>>>(probe);
  if (hipGetLastError()!=hipSuccess) return false;
  for (unsigned first=0;first<binding->rows;first+=model_rows) {
    probe.first=first;
    probe.keys=(start+first+model_rows)/ratio;
    probe.query=binding->query+std::size_t{first}*heads*width;
    probe.mask=binding->mask+std::size_t{first}*binding->mask_words;
    preview_indexer(probe,stream,false);
    if (hipGetLastError()!=hipSuccess || publish_indexer(probe,{memory.counts,memory.ranks},stream)!=hipSuccess)
      return false;
  }
  return true;
}
