// SPDX-License-Identifier: MIT
// Progressive score bounds and exact native Q8_0 greedy refinement.
#include "vocabulary_preview_layout.hpp"
#include "vector_math.hpp"

namespace {
using lie::qwen_hip::vector_math::block_q8_0;
using lie::qwen_hip::vector_math::block_q8_1;
using lie::qwen_hip::vector_math::get_int_b2;
using lie::qwen_hip::vector_math::ggml_hip_dp4a;
using lie::qwen_hip::vocabulary_preview::pack;
using lie::qwen_hip::vocabulary_preview::first;
using lie::qwen_hip::vocabulary_preview::second;

constexpr unsigned Vocab = 248320;
constexpr unsigned Blocks = 80;
constexpr unsigned Slots = Blocks * 4;

struct InputTerms {
    int a, b;
    float sum, l1;
    float scale;
};

__device__ float total(float value) {
#pragma unroll
    for (unsigned delta = 16; delta > 0; delta >>= 1)
        value += __shfl_xor(value,delta,32);
    return value;
}
}

extern "C" __global__ __launch_bounds__(256)
void PackPreview5Codes(const int* original_codes, uint32_t* high4, uint8_t* bit3) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Vocab*Slots)
        return;
    const auto codes = pack(static_cast<uint32_t>(original_codes[2*i]),
                            static_cast<uint32_t>(original_codes[2*i+1]));
    high4[i] = codes.high4;
    bit3[i] = codes.bit3;
}

extern "C" __global__ __launch_bounds__(256)
void PackRawPreview5Codes(const block_q8_0* original, uint32_t* high4,
                          uint8_t* bit3, uint16_t* scales) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Vocab*Slots)
        return;
    const unsigned b = i/4;
    const unsigned word = (i%4)*2;
    const auto& weights = original[b];
    const auto codes = pack(static_cast<uint32_t>(get_int_b2(weights.qs,word)),
                            static_cast<uint32_t>(get_int_b2(weights.qs,word+1)));
    high4[i] = codes.high4;
    bit3[i] = codes.bit3;
    if (word == 0)
        __builtin_memcpy(scales+b,&weights.d,sizeof(uint16_t));
}

extern "C" __global__ __launch_bounds__(256)
void PreparePreview5Input(const block_q8_1* input, InputTerms* terms) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= Slots)
        return;
    const auto& block = input[i/4];
    const unsigned word = (i%4)*2;
    const auto* src = reinterpret_cast<const int*>(block.qs) + word;
    int sum = 0;
    int l1 = 0;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        const int q = block.qs[word*4+j];
        sum += q;
        l1 += abs(q);
    }
    terms[i] = {src[0],src[1],static_cast<float>(sum),static_cast<float>(l1),
                __low2float(block.ds)};
}

extern "C" __global__ __launch_bounds__(32)
void Preview5Vocabulary(const uint32_t* high4, const uint8_t* bit3,
                        const uint16_t* scales, const InputTerms* input, float2* bounds) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x;
    float value = 0.0f;
    float error = 0.0f;
    float abs_bound = 0.0f;
#pragma unroll 1
    for (unsigned i = lane; i < Slots; i += 32) {
        const unsigned offset = row*Slots+i;
        const auto h = high4[offset];
        const auto b = bit3[offset];
        const auto x = input[i];
        const int dot = ggml_hip_dp4a(static_cast<int>(second(h,b)),x.b,
                         ggml_hip_dp4a(static_cast<int>(first(h,b)),x.a,0));
        const float scale = __half2float(__ushort_as_half(scales[row*Blocks+i/4])) * x.scale;
        const float approx = scale * (static_cast<float>(dot) - 0.5f*x.sum);
        const float radius = fabsf(scale) * (3.5f*x.l1);
        value += approx;
        error += radius;
        abs_bound += fabsf(approx)+radius;
    }
    value = total(value);
    error = total(error);
    // Covers roundoff in both the F32 preview and original Q8 kernel.
    const float safety = total(abs_bound) * 0x1p-12f;
    if (!lane)
        bounds[row] = make_float2(value-error-safety,value+error+safety);
}

#include "lie/hip_gpu_selection.h"
#include "lie/hip_qwen_greedy_vocabulary.h"
#include "lie/hip_qwen_q8_planar.h"
#include "q8_native_math.hpp"
#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using Candidate = lie_gpu_argmax_candidate;
using lie::qwen_hip::vector_math::get_int_b4;
using lie::qwen_hip::vector_math::vec_dot_q8_0_q8_1_impl;
using lie::qwen_hip::vector::native_q8::warp_reduce_sum;
constexpr unsigned Workgroup = 256;
constexpr unsigned LowerParts = 128;
constexpr unsigned RefineGroups = 256;
constexpr unsigned RefineThreads = 128;
constexpr unsigned RefineParts = RefineGroups * (RefineThreads / 32);
constexpr unsigned VocabGroups = (Vocab + Workgroup - 1) / Workgroup;

struct Selection {
    unsigned candidates;
    unsigned fallback;
    unsigned row_zero_nan;
    Candidate seed;
};

__device__ __forceinline__ Candidate better(Candidate a, Candidate b) {
    return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ __forceinline__ Candidate none() {
    return {-INFINITY, INT32_MAX};
}

__device__ Candidate reduce_group(Candidate best, Candidate* shared) {
#pragma unroll
    for (unsigned delta = 16; delta; delta >>= 1)
        best = better(best, {__shfl_xor(best.value, delta, 32),
                             __shfl_xor(best.index, delta, 32)});
    if ((threadIdx.x & 31u) == 0)
        shared[threadIdx.x/32] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (unsigned i = 1; i < Workgroup/32; ++i)
            best = better(best, shared[i]);
        shared[0] = best;
    }
    __syncthreads();
    return shared[0];
}

// Identical K and lane ordering to Q8PlanarVocabularyKernel. The source
// weights, activation scale and F32 native reduction are shared with control.
__device__ __forceinline__ float exact_row(const int* codes, const uint16_t* scales,
    const block_q8_1* input, unsigned row) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned word = (lane % 4)*2;
    const unsigned row_offset = row*Blocks;
    float sum = 0.0f;
    for (unsigned kb = lane/4; kb < Blocks; kb += 8) {
        int v[2], x[2];
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            v[j] = codes[(row_offset+kb)*8+word+j];
            x[j] = get_int_b4(input[kb].qs,word+j);
        }
        sum += vec_dot_q8_0_q8_1_impl<float,2>(v,x,
                   __ushort_as_half(scales[row_offset+kb]),__low2half(input[kb].ds));
    }
    return warp_reduce_sum<32>(sum);
}

__device__ __forceinline__ float raw_exact_row(const block_q8_0* weights,
    const block_q8_1* input, unsigned row) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned word = (lane % 4)*2;
    const unsigned row_offset = row*Blocks;
    float sum = 0.0f;
    for (unsigned kb = lane/4; kb < Blocks; kb += 8) {
        const auto& weights_block = weights[row_offset+kb];
        int v[2], x[2];
#pragma unroll
        for (unsigned j = 0; j < 2; ++j) {
            v[j] = get_int_b2(weights_block.qs,word+j);
            x[j] = get_int_b4(input[kb].qs,word+j);
        }
        sum += vec_dot_q8_0_q8_1_impl<float,2>(v,x,
                   weights_block.d,__low2half(input[kb].ds));
    }
    return warp_reduce_sum<32>(sum);
}

__global__ void PreviewLowerParts(const float2* bounds, Candidate* partial,
                                    unsigned* invalid) {
    __shared__ Candidate shared[Workgroup/32];
    Candidate best = none();
    unsigned bad = 0;
    for (unsigned row = blockIdx.x*Workgroup+threadIdx.x; row < Vocab;
         row += LowerParts*Workgroup) {
        const auto bound = bounds[row];
        const bool valid = isfinite(bound.x) && isfinite(bound.y) && bound.x <= bound.y;
        bad |= !valid;
        if (valid)
            best = better(best,{bound.x,static_cast<int>(row)});
    }
    const auto count = __syncthreads_count(bad);
    best = reduce_group(best,shared);
    if (!threadIdx.x) {
        partial[blockIdx.x] = best;
        invalid[blockIdx.x] = count != 0;
    }
}

__global__ void PreviewExactSeed(const Candidate* partial, const unsigned* invalid,
    const int* codes, const uint16_t* scales, const block_q8_1* input, Selection* selection) {
    __shared__ Candidate shared[Workgroup/32];
    const unsigned i = threadIdx.x;
    const auto bad = __syncthreads_count(i < LowerParts && invalid[i]);
    const auto seed = reduce_group(i < LowerParts ? partial[i] : none(),shared);
    const bool fallback = bad || seed.index >= static_cast<int>(Vocab);
    float score = -INFINITY;
    if (!fallback && i < 32)
        score = exact_row(codes,scales,input,static_cast<unsigned>(seed.index));
    if (!i)
        *selection = {0, static_cast<unsigned>(fallback || !isfinite(score)), 0,
                      {score,seed.index}};
}

__global__ void RawPreviewExactSeed(const Candidate* partial, const unsigned* invalid,
    const block_q8_0* weights, const block_q8_1* input, Selection* selection) {
    __shared__ Candidate shared[Workgroup/32];
    const unsigned i = threadIdx.x;
    const auto bad = __syncthreads_count(i < LowerParts && invalid[i]);
    const auto seed = reduce_group(i < LowerParts ? partial[i] : none(),shared);
    const bool fallback = bad || seed.index >= static_cast<int>(Vocab);
    float score = -INFINITY;
    if (!fallback && i < 32)
        score = raw_exact_row(weights,input,static_cast<unsigned>(seed.index));
    if (!i)
        *selection = {0, static_cast<unsigned>(fallback || !isfinite(score)), 0,
                      {score,seed.index}};
}

__global__ void PreviewCompactRows(const float2* bounds, Selection* selection, unsigned* ids) {
    if (selection->fallback)
        return;
    __shared__ unsigned wave_counts[Workgroup/32];
    __shared__ unsigned offsets[Workgroup/32];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wave = threadIdx.x >> 5;
    const unsigned row = blockIdx.x*Workgroup+threadIdx.x;
    const bool keep = row < Vocab && bounds[row].y >= selection->seed.value;
    const unsigned ballot = static_cast<unsigned>(__ballot(keep));
    if (!lane)
        wave_counts[wave] = __popc(ballot);
    __syncthreads();
    if (!threadIdx.x) {
        unsigned count = 0;
        for (unsigned i = 0; i < Workgroup/32; ++i)
            count += wave_counts[i];
        unsigned offset = count ? atomicAdd(&selection->candidates,count) : 0;
        for (unsigned i = 0; i < Workgroup/32; ++i) {
            offsets[i] = offset;
            offset += wave_counts[i];
        }
    }
    __syncthreads();
    if (keep)
        ids[offsets[wave] + __popc(ballot & ((1u << lane)-1u))] = row;
}

__global__ void PreviewRefineRows(const int* codes, const uint16_t* scales,
    const block_q8_1* input, Selection* selection, const unsigned* ids, Candidate* partial) {
    const unsigned wave = blockIdx.x*(RefineThreads/32) + threadIdx.x/32;
    const unsigned lane = threadIdx.x & 31u;
    const bool fallback = selection->fallback;
    const unsigned count = fallback ? Vocab : selection->candidates;
    Candidate best = none();
    for (unsigned j = wave; j < count; j += RefineParts) {
        const unsigned row = fallback ? j : ids[j];
        const float value = exact_row(codes,scales,input,row);
        if (!lane) {
            if (!row && isnan(value))
                selection->row_zero_nan = 1;
            best = better(best,{value,static_cast<int>(row)});
        }
    }
    if (!lane)
        partial[wave] = best;
}

__global__ void RawPreviewRefineRows(const block_q8_0* weights,
    const block_q8_1* input, Selection* selection, const unsigned* ids, Candidate* partial) {
    const unsigned wave = blockIdx.x*(RefineThreads/32) + threadIdx.x/32;
    const unsigned lane = threadIdx.x & 31u;
    const bool fallback = selection->fallback;
    const unsigned count = fallback ? Vocab : selection->candidates;
    Candidate best = none();
    for (unsigned j = wave; j < count; j += RefineParts) {
        const unsigned row = fallback ? j : ids[j];
        const float value = raw_exact_row(weights,input,row);
        if (!lane) {
            if (!row && isnan(value))
                selection->row_zero_nan = 1;
            best = better(best,{value,static_cast<int>(row)});
        }
    }
    if (!lane)
        partial[wave] = best;
}

__global__ void PreviewFinish(const Candidate* partial, const Selection* selection, lie_qwen_preview_result* output) {
    __shared__ Candidate shared[Workgroup/32];
    Candidate best = none();
    for (unsigned i = threadIdx.x; i < RefineParts; i += Workgroup)
        best = better(best,partial[i]);
    best = reduce_group(best,shared);
    if (!threadIdx.x)
        *output = {selection->row_zero_nan ? Candidate{NAN,0} : best, selection->fallback};
}

}

using lie::qwen_hip::vocabulary_preview::first4;
using lie::qwen_hip::vocabulary_preview::second4;
using lie::qwen_hip::vocabulary_preview::correction4;

constexpr unsigned PreviewGroups = 2048;
constexpr unsigned PreviewThreads = 128;
constexpr unsigned PreviewWaves = PreviewGroups*(PreviewThreads/32);

extern "C" __global__ __launch_bounds__(32)
void Preview4Vocabulary(const uint32_t* high4, const uint16_t* scales,
    const InputTerms* input, float2* bounds, float2* approximation) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x;
    float value = 0.0f, radius = 0.0f, envelope = 0.0f;
#pragma unroll 1
    for (unsigned i = lane; i < Slots; i += 32) {
        const auto h = high4[row*Slots+i];
        const auto x = input[i];
        const auto dot = ggml_hip_dp4a(static_cast<int>(second4(h)),x.b,
                           ggml_hip_dp4a(static_cast<int>(first4(h)),x.a,0));
        const float scale = __half2float(__ushort_as_half(scales[row*Blocks+i/4])) * x.scale;
        const float midpoint = scale * (static_cast<float>(dot)-0.5f*x.sum);
        const float error = fabsf(scale)*(7.5f*x.l1);
        value += midpoint;
        radius += error;
        envelope += fabsf(midpoint)+error;
    }
    value = total(value);
    radius = total(radius);
    envelope = total(envelope);
    const float safety = envelope*0x1p-12f;
    if (!lane) {
        bounds[row] = make_float2(value-radius-safety,value+radius+safety);
        approximation[row] = make_float2(value,envelope);
    }
}

extern "C" __global__ __launch_bounds__(PreviewThreads)
void PreviewTightenCompact(const uint8_t* bit3, const uint16_t* scales,
    const InputTerms* input, float2* bounds, const float2* approximation,
    Selection* selection, unsigned* ids) {
    if (selection->fallback)
        return;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned wave = blockIdx.x*(PreviewThreads/32) + threadIdx.x/32;
    const float cutoff = selection->seed.value;
    for (unsigned row = wave; row < Vocab; row += PreviewWaves) {
        float previous_upper = lane ? 0.0f : bounds[row].y;
        previous_upper = __shfl(previous_upper,0,32);
        if (previous_upper < cutoff)
            continue;
        float delta = 0.0f, radius = 0.0f, envelope = 0.0f;
#pragma unroll 1
        for (unsigned i = lane; i < Slots; i += 32) {
            const auto code = bit3[row*Slots+i];
            const auto x = input[i];
            const auto dot = ggml_hip_dp4a(static_cast<int>(correction4(code >> 4)),x.b,
                               ggml_hip_dp4a(static_cast<int>(correction4(code)),x.a,0));
            const float scale = __half2float(__ushort_as_half(scales[row*Blocks+i/4])) * x.scale;
            const float correction = scale * static_cast<float>(dot);
            const float error = fabsf(scale)*(3.5f*x.l1);
            delta += correction;
            radius += error;
            envelope += fabsf(correction)+error;
        }
        delta = total(delta);
        radius = total(radius);
        envelope = total(envelope);
        if (!lane) {
            const auto saved = approximation[row];
            const float score = saved.x+delta;
            const float safety = (saved.y+envelope)*0x1p-12f;
            const float2 tight = make_float2(score-radius-safety,score+radius+safety);
            float upper = previous_upper;
            if (isfinite(tight.x) && isfinite(tight.y) && tight.x <= tight.y) {
                bounds[row] = tight;
                upper = tight.y;
            }
            if (upper >= cutoff)
                ids[atomicAdd(&selection->candidates,1u)] = row;
        }
    }
}

namespace {
struct Workspace {
    uint32_t high4[Vocab*Slots];
    uint8_t bit3[Vocab*Slots];
    InputTerms terms[Slots];
    float2 bounds[Vocab];
    Candidate lower[LowerParts], partial[RefineParts];
    unsigned invalid[LowerParts], ids[Vocab];
    Selection selection;
    lie_qwen_preview_result result;
};

struct ProgressiveWorkspace {
    Workspace preview;
    float2 approximation[Vocab];
};
static_assert(offsetof(ProgressiveWorkspace, approximation) == sizeof(Workspace));

bool progressive_preview_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("LIE_DIAG_Q8_SESSION_PROGRESSIVE");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}
}

extern "C" size_t lie_hip_qwen_preview_workspace_bytes(void) {
    return progressive_preview_enabled() ? sizeof(ProgressiveWorkspace) : sizeof(Workspace);
}

extern "C" int lie_hip_qwen_preview_pack(void* workspace,const void* codes,void* opaque) {
    auto& w=*static_cast<Workspace*>(workspace);
    auto stream=static_cast<hipStream_t>(opaque);
    PackPreview5Codes<<<(Vocab*Slots+255)/256,256,0,stream>>>(
        static_cast<const int*>(codes),w.high4,w.bit3);
    return hipGetLastError()==hipSuccess ? 0 : -1;
}

extern "C" int lie_hip_qwen_preview_launch(void* workspace,const void* mirror,
    size_t scales_offset,const void* input,lie_qwen_preview_frontier* mailbox,void* opaque) {
    auto& w=*static_cast<Workspace*>(workspace);
    auto stream=static_cast<hipStream_t>(opaque);
    auto* codes=static_cast<const int*>(mirror);
    auto* scales=reinterpret_cast<const uint16_t*>(
        static_cast<const unsigned char*>(mirror)+scales_offset);
    auto* x=static_cast<const block_q8_1*>(input);
    static_assert(sizeof(mailbox->activation)==Blocks*sizeof(block_q8_1));
    PreparePreview5Input<<<(Slots+255)/256,256,0,stream>>>(x,w.terms);
    const bool progressive = progressive_preview_enabled();
    float2* const approximation = progressive ?
        static_cast<ProgressiveWorkspace*>(workspace)->approximation : nullptr;
    if (progressive)
        Preview4Vocabulary<<<Vocab,32,0,stream>>>(w.high4,scales,w.terms,w.bounds,approximation);
    else
        Preview5Vocabulary<<<Vocab,32,0,stream>>>(w.high4,w.bit3,scales,w.terms,w.bounds);
    PreviewLowerParts<<<LowerParts,Workgroup,0,stream>>>(w.bounds,w.lower,w.invalid);
    PreviewExactSeed<<<1,Workgroup,0,stream>>>(w.lower,w.invalid,codes,scales,x,&w.selection);
    if (progressive)
        PreviewTightenCompact<<<PreviewGroups,PreviewThreads,0,stream>>>(
            w.bit3,scales,w.terms,w.bounds,approximation,&w.selection,w.ids);
    else
        PreviewCompactRows<<<VocabGroups,Workgroup,0,stream>>>(w.bounds,&w.selection,w.ids);
    PreviewRefineRows<<<RefineGroups,RefineThreads,0,stream>>>(codes,scales,x,&w.selection,w.ids,w.partial);
    PreviewFinish<<<1,Workgroup,0,stream>>>(w.partial,&w.selection,&w.result);
    if (hipGetLastError()!=hipSuccess)
        return -1;
    if (hipMemcpyAsync(&mailbox->result,&w.result,sizeof(w.result),hipMemcpyDeviceToHost,stream)!=hipSuccess)
        return -1;
    return hipMemcpyAsync(mailbox->activation,x,sizeof(mailbox->activation),hipMemcpyDeviceToHost,stream)==hipSuccess ? 0 : -1;
}

namespace {
constexpr std::size_t ScaleBytes = std::size_t{Vocab}*Blocks*sizeof(uint16_t);
constexpr std::size_t RawBytes = std::size_t{Vocab}*Blocks*sizeof(block_q8_0);
static_assert(ScaleBytes == 39731200 && RawBytes == 675430400);
static_assert(sizeof(Workspace) % alignof(uint16_t) == 0 &&
              sizeof(ProgressiveWorkspace) % alignof(uint16_t) == 0);

bool raw_span(const void* ptr, std::size_t bytes, std::size_t alignment) {
    const auto address = reinterpret_cast<uintptr_t>(ptr);
    return ptr && address % alignment == 0 && address <= UINTPTR_MAX - bytes;
}

bool raw_disjoint(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto x = reinterpret_cast<uintptr_t>(a);
    const auto y = reinterpret_cast<uintptr_t>(b);
    return x + an <= y || y + bn <= x;
}

uint16_t* raw_scales(void* workspace) {
    return reinterpret_cast<uint16_t*>(static_cast<unsigned char*>(workspace)
                                       + lie_hip_qwen_preview_workspace_bytes());
}
}

extern "C" size_t lie_hip_qwen_preview_raw_workspace_bytes(void) {
    return lie_hip_qwen_preview_workspace_bytes() + ScaleBytes;
}

extern "C" int lie_hip_qwen_preview_raw_pack(void* workspace, size_t workspace_bytes,
    const void* raw, size_t raw_bytes, void* opaque) {
    const std::size_t need = lie_hip_qwen_preview_raw_workspace_bytes();
    if (workspace_bytes < need || raw_bytes < RawBytes ||
        !raw_span(workspace,need,alignof(Workspace)) || !raw_span(raw,RawBytes,2) ||
        !raw_disjoint(workspace,need,raw,RawBytes))
        return -1;
    auto& w = *static_cast<Workspace*>(workspace);
    auto stream = static_cast<hipStream_t>(opaque);
    PackRawPreview5Codes<<<(Vocab*Slots+255)/256,256,0,stream>>>(
        static_cast<const block_q8_0*>(raw),w.high4,w.bit3,raw_scales(workspace));
    return hipGetLastError()==hipSuccess ? 0 : -1;
}

extern "C" int lie_hip_qwen_preview_raw_launch(void* workspace, size_t workspace_bytes,
    const void* raw, size_t raw_bytes, const void* input, size_t input_bytes,
    lie_qwen_preview_frontier* mailbox, void* opaque) {
    const std::size_t need = lie_hip_qwen_preview_raw_workspace_bytes();
    constexpr std::size_t input_need = Blocks*sizeof(block_q8_1);
    if (!mailbox || workspace_bytes < need || raw_bytes < RawBytes || input_bytes < input_need ||
        !raw_span(workspace,need,alignof(Workspace)) || !raw_span(raw,RawBytes,2) ||
        !raw_span(input,input_need,alignof(block_q8_1)) ||
        !raw_disjoint(workspace,need,raw,RawBytes) || !raw_disjoint(workspace,need,input,input_need) ||
        !raw_disjoint(raw,RawBytes,input,input_need))
        return -1;
    auto& w=*static_cast<Workspace*>(workspace);
    auto stream=static_cast<hipStream_t>(opaque);
    auto* weights=static_cast<const block_q8_0*>(raw);
    auto* scales=raw_scales(workspace);
    auto* x=static_cast<const block_q8_1*>(input);
    static_assert(sizeof(mailbox->activation)==Blocks*sizeof(block_q8_1));
    PreparePreview5Input<<<(Slots+255)/256,256,0,stream>>>(x,w.terms);
    const bool progressive = progressive_preview_enabled();
    float2* const approximation = progressive ?
        static_cast<ProgressiveWorkspace*>(workspace)->approximation : nullptr;
    if (progressive)
        Preview4Vocabulary<<<Vocab,32,0,stream>>>(w.high4,scales,w.terms,w.bounds,approximation);
    else
        Preview5Vocabulary<<<Vocab,32,0,stream>>>(w.high4,w.bit3,scales,w.terms,w.bounds);
    PreviewLowerParts<<<LowerParts,Workgroup,0,stream>>>(w.bounds,w.lower,w.invalid);
    RawPreviewExactSeed<<<1,Workgroup,0,stream>>>(w.lower,w.invalid,weights,x,&w.selection);
    if (progressive)
        PreviewTightenCompact<<<PreviewGroups,PreviewThreads,0,stream>>>(
            w.bit3,scales,w.terms,w.bounds,approximation,&w.selection,w.ids);
    else
        PreviewCompactRows<<<VocabGroups,Workgroup,0,stream>>>(w.bounds,&w.selection,w.ids);
    RawPreviewRefineRows<<<RefineGroups,RefineThreads,0,stream>>>(weights,x,&w.selection,w.ids,w.partial);
    PreviewFinish<<<1,Workgroup,0,stream>>>(w.partial,&w.selection,&w.result);
    if (hipGetLastError()!=hipSuccess)
        return -1;
    if (hipMemcpyAsync(&mailbox->result,&w.result,sizeof(w.result),hipMemcpyDeviceToHost,stream)!=hipSuccess)
        return -1;
    return hipMemcpyAsync(mailbox->activation,x,sizeof(mailbox->activation),hipMemcpyDeviceToHost,stream)==hipSuccess ? 0 : -1;
}
