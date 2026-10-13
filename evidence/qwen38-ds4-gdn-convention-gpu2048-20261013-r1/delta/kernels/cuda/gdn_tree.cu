// SPDX-License-Identifier: MIT AND Apache-2.0
// Numerical body: TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
// src/tensorfold/cuda/kernels/gdn.cu, Apache-2.0.
// License: third_party/tensorfold-v061-path/LICENSE.
// Complete tree/replay body with immutable guards and GGUF tiled-head selection.
// The C ABI launch wrappers below are first-party MIT.
#include "lie/cuda_gdn_tree.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace lie_original_gdn_tree {


constexpr int DK = 128;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int m = 16; m; m >>= 1) x += __shfl_xor_sync(0xffffffffu, x, m);
    return x;
}

__device__ __forceinline__ void load4(const __nv_bfloat16* p, float (&x)[4]) {
    const uint2 w = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
    x[0] = __low2float(a); x[1] = __high2float(a); x[2] = __low2float(b); x[3] = __high2float(b);
}

__device__ __forceinline__ void load4(const float* p, float (&x)[4]) {
    const float4 w = *reinterpret_cast<const float4*>(p);
    x[0] = w.x; x[1] = w.y; x[2] = w.z; x[3] = w.w;
}

// A node's inputs for one warp: its key head's q and k (this lane's 4 elements), R values, the gates.
template <typename QK, int R>
struct Inputs {
    float q[4], k[4], v[R], g, beta;

    __device__ __forceinline__ void load(const QK* qp, const QK* kp, const __nv_bfloat16* vp, const float* gp,
                                         const float* bp, int node, int key_head, int head, int value0, int hk,
                                         int hv, int dv, int lane, bool with_q) {
        const size_t key = (static_cast<size_t>(node) * hk + key_head) * DK + lane * 4;
        if (with_q) load4(qp + key, q);
        load4(kp + key, k);
        const size_t val = (static_cast<size_t>(node) * hv + head) * dv + value0;
#pragma unroll
        for (int r = 0; r < R; ++r) v[r] = value0 + r < dv ? __bfloat162float(vp[val + r]) : 0.0f;
        g = gp[node * hv + head];
        beta = bp[node * hv + head];
    }
};

// One step for one value row: ``s`` holds the parent's state on entry and the node's on exit.
__device__ __forceinline__ void step(float (&s)[4], const float (&k)[4], float v, float g, float beta) {
    float mem = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s[i] = s[i] * g;
        mem = mem + s[i] * k[i];
    }
    const float delta = (v - warp_sum(mem)) * beta;
#pragma unroll
    for (int i = 0; i < 4; ++i) s[i] = s[i] + k[i] * delta;
}

// Lane r stores value row value0 + r's output (every lane holds every row's sum after the butterfly).
template <int R>
__device__ __forceinline__ void store_y(__nv_bfloat16* y, const float (&out)[R], int node, int head, int value0,
                                        int hv, int dv, int lane) {
    if (lane < R && value0 + lane < dv) {
        float o = out[0];
#pragma unroll
        for (int r = 1; r < R; ++r) o = lane == r ? out[r] : o;
        y[(static_cast<size_t>(node) * hv + head) * dv + value0 + lane] = __float2bfloat16_rn(o);
    }
}

// The previous round's accepted rows not yet folded into each stream's committed state (k null: none).
template <typename QK>
struct Pending {
    const QK* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const int* rows;
    int row_stride;
    const int* counts;
    int count_stride;
};

// Entries (node, source, dest): source -1 committed, -2 the node just run, else a slot; dest -1 none, else a slot.
template <typename QK, int SLOTS, int R, int WARPS, bool CHAIN, bool GUARDED>
__global__ void __launch_bounds__(32 * WARPS) tree_kernel(
        const QK* __restrict__ q, const QK* __restrict__ k, const __nv_bfloat16* __restrict__ v,
        const float* __restrict__ g, const float* __restrict__ beta, const float* __restrict__ state,
        const long long* __restrict__ table, const int* __restrict__ starts, const int* __restrict__ plan,
        int nodes, __nv_bfloat16* __restrict__ y, int hk, int hv, int dv, Pending<QK> pending, float* final_state,
        const long long* __restrict__ final_table, const unsigned* guard,unsigned convention) {
    if constexpr (GUARDED) { if (*guard) return; }
    extern __shared__ float4 smem[];
    int* order = reinterpret_cast<int*>(smem + WARPS * SLOTS * R * 32);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y, stream = blockIdx.z;
    const int value0 = (blockIdx.x * WARPS + warp) * R;
    const int key_head = convention == LIE_GDN_GGUF_TILED ? head % hk : head / (hv / hk);
    const int begin = starts ? starts[stream] : 0, end = starts ? starts[stream + 1] : nodes;
    if (!CHAIN) {
        for (int i = threadIdx.x; i < 3 * (end - begin); i += 32 * WARPS) order[i] = plan[3 * begin + i];
        __syncthreads();
    }
    if (value0 >= dv) return;
    const float* s0 = table ? reinterpret_cast<const float*>(table[stream]) : state;
    float cur[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = value0 + r < dv ? value0 + r : value0;
        load4(s0 + (static_cast<size_t>(head) * dv + row) * DK + lane * 4, cur[r]);
    }
    if (pending.k != nullptr) {
        // the last commit's rows as replay steps them; each thread writes back only the elements it loaded
        const int n = pending.counts[stream * pending.count_stride];
        const int* rows = pending.rows + stream * pending.row_stride;
        Inputs<QK, R> nx;
        if (n > 0) nx.load(nullptr, pending.k, pending.v, pending.g, pending.beta, rows[0], key_head, head, value0, hk, hv, dv,
                           lane, false);
        for (int j = 0; j < n; ++j) {
            const Inputs<QK, R> in = nx;
            if (j + 1 < n)
                nx.load(nullptr, pending.k, pending.v, pending.g, pending.beta, rows[j + 1], key_head, head, value0, hk, hv, dv,
                        lane, false);
#pragma unroll
            for (int r = 0; r < R; ++r) step(cur[r], in.k, in.v[r], in.g, in.beta);
        }
        if (n > 0) {
            float* committed = const_cast<float*>(s0);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if (value0 + r >= dv) break;
                *reinterpret_cast<float4*>(committed + (static_cast<size_t>(head) * dv + value0 + r) * DK + lane * 4) =
                    make_float4(cur[r][0], cur[r][1], cur[r][2], cur[r][3]);
            }
        }
    }
    float4* slots = smem + warp * SLOTS * R * 32;
    const int count = end - begin;
    Inputs<QK, R> next;
    if (count > 0) next.load(q, k, v, g, beta, CHAIN ? begin : order[0], key_head, head, value0, hk, hv, dv, lane, true);
    // Each node's read-out sum goes through the next node's butterfly (same order), so a step waits on one, not two.
    float pend[R];
    int pend_node = -1;
    for (int e = 0; e < count; ++e) {
        const Inputs<QK, R> in = next;
        const int node = CHAIN ? begin + e : order[3 * e];
        const int source = CHAIN ? (e == 0 ? -1 : -2) : order[3 * e + 1], dest = CHAIN ? -1 : order[3 * e + 2];
        if (e + 1 < count)
            next.load(q, k, v, g, beta, CHAIN ? begin + e + 1 : order[3 * e + 3], key_head, head, value0, hk, hv, dv,
                      lane, true);
        float s[R][4], mem[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (source >= 0 && SLOTS > 0) {
                const float4 t = slots[(source * R + r) * 32 + lane];
                s[r][0] = t.x; s[r][1] = t.y; s[r][2] = t.z; s[r][3] = t.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) s[r][i] = cur[r][i];
            }
            mem[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[r][i] = s[r][i] * in.g;
                mem[r] = mem[r] + s[r][i] * in.k[i];
            }
        }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                mem[r] += __shfl_xor_sync(0xffffffffu, mem[r], m);
                if (pend_node >= 0) pend[r] += __shfl_xor_sync(0xffffffffu, pend[r], m);
            }
        }
        if (pend_node >= 0) store_y(y, pend, pend_node, head, value0, hv, dv, lane);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float delta = (in.v[r] - mem[r]) * in.beta;
            pend[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[r][i] = s[r][i] + in.k[i] * delta;
                pend[r] = pend[r] + s[r][i] * in.q[i];
            }
            if (SLOTS > 0 && dest >= 0)
                slots[(dest * R + r) * 32 + lane] = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) cur[r][i] = s[r][i];
        }
        pend_node = node;
    }
    if (pend_node >= 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) pend[r] = warp_sum(pend[r]);
        store_y(y, pend, pend_node, head, value0, hv, dv, lane);
    }
    float* last = final_table ? reinterpret_cast<float*>(final_table[stream]) : final_state;
    if (CHAIN && last != nullptr && count > 0) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (value0 + r >= dv) break;
            *reinterpret_cast<float4*>(last + (static_cast<size_t>(head) * dv + value0 + r) * DK + lane * 4) =
                make_float4(cur[r][0], cur[r][1], cur[r][2], cur[r][3]);
        }
    }
}

// Commit: each (stream, layer) replays its rows into out[stream][layer], or over its state when out is null.
template <typename QK, int R, int WARPS, bool GUARDED>
__global__ void __launch_bounds__(32 * WARPS) replay_kernel(
        const long long* __restrict__ table, int layers, const int* __restrict__ rows, int row_stride,
        const int* __restrict__ counts, int count_stride, float* __restrict__ out, int hk, int hv, int dv, const unsigned* guard,unsigned convention) {
    if constexpr (GUARDED) { if (*guard) return; }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.y, stream = blockIdx.z / layers, layer = blockIdx.z % layers;
    const int value0 = (blockIdx.x * WARPS + warp) * R;
    if (value0 >= dv) return;
    const int key_head = convention == LIE_GDN_GGUF_TILED ? head % hk : head / (hv / hk);
    const auto* k = reinterpret_cast<const QK*>(table[4 * layer]);
    const auto* v = reinterpret_cast<const __nv_bfloat16*>(table[4 * layer + 1]);
    const auto* g = reinterpret_cast<const float*>(table[4 * layer + 2]);
    const auto* beta = reinterpret_cast<const float*>(table[4 * layer + 3]);
    const auto* s0 = reinterpret_cast<const float*>(table[4 * layers + stream * layers + layer]);
    // in place (no out): each thread stores exactly the elements it loaded, so blocks never overlap
    float* dst = out ? out + (static_cast<size_t>(stream) * layers + layer) * hv * dv * DK : const_cast<float*>(s0);
    float s[R][4];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = value0 + r < dv ? value0 + r : value0;
        load4(s0 + (static_cast<size_t>(head) * dv + row) * DK + lane * 4, s[r]);
    }
    const int* path = rows + stream * row_stride;
    const int count = counts[stream * count_stride];
    Inputs<QK, R> next;
    if (count > 0) next.load(nullptr, k, v, g, beta, path[0], key_head, head, value0, hk, hv, dv, lane, false);
    for (int j = 0; j < count; ++j) {
        const Inputs<QK, R> in = next;
        if (j + 1 < count)
            next.load(nullptr, k, v, g, beta, path[j + 1], key_head, head, value0, hk, hv, dv, lane, false);
#pragma unroll
        for (int r = 0; r < R; ++r) step(s[r], in.k, in.v[r], in.g, in.beta);
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (value0 + r >= dv) break;
        *reinterpret_cast<float4*>(dst + (static_cast<size_t>(head) * dv + value0 + r) * DK + lane * 4) =
            make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
}

} // namespace lie_original_gdn_tree

// First-party C ABI launch wrappers (MIT).
namespace {
static lie_status result(cudaError_t r, lie_error* e) {
    if (r == cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message),
                        "CUDA original GDN tree/replay failed: %s; drain stream", cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
static lie_status current_device(const lie_cuda_gdn_tree_launch& launch, lie_error* e) {
    int device = -1;
    cudaError_t r = cudaGetDevice(&device);
    if (r != cudaSuccess) return result(r, e);
    if (device == launch.device) return LIE_OK;
    if (e) std::snprintf(e->message, sizeof(e->message), "Original GDN launch belongs to another CUDA device");
    return LIE_WRONG_OWNER;
}
template <typename T>
static T* operand(const lie_cuda_gdn_tree_args* a, lie_cuda_gdn_tree_buffer i) {
    return static_cast<T*>(a->buffers[i].data);
}
template <typename QK, int SLOTS, int R, int WARPS, bool CHAIN, bool GUARDED>
static lie_status launch_tree(const lie_cuda_gdn_tree_args* a, const lie_cuda_gdn_tree_sizes& s,
                             lie_cuda_span guard, lie_error* e) {
    using namespace lie_original_gdn_tree;
    Pending<QK> pending{operand<const QK>(a, LIE_GDN_TREE_PENDING_K),
        operand<const __nv_bfloat16>(a, LIE_GDN_TREE_PENDING_V), operand<const float>(a, LIE_GDN_TREE_PENDING_G),
        operand<const float>(a, LIE_GDN_TREE_PENDING_BETA), operand<const int>(a, LIE_GDN_TREE_PENDING_ROWS),
        static_cast<int>(a->pending_row_stride), operand<const int>(a, LIE_GDN_TREE_PENDING_COUNTS),
        static_cast<int>(a->pending_count_stride)};
    auto kernel = tree_kernel<QK, SLOTS, R, WARPS, CHAIN, GUARDED>;
    if (s.shared_bytes > 48u * 1024u) {
        cudaError_t r = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, s.shared_bytes);
        if (r != cudaSuccess) return result(r, e);
    }
    kernel<<<dim3(s.grid_x, s.grid_y, s.grid_z), 32 * WARPS, s.shared_bytes,
             static_cast<cudaStream_t>(a->stream)>>>(
        operand<const QK>(a, LIE_GDN_TREE_Q), operand<const QK>(a, LIE_GDN_TREE_K),
        operand<const __nv_bfloat16>(a, LIE_GDN_TREE_V), operand<const float>(a, LIE_GDN_TREE_G),
        operand<const float>(a, LIE_GDN_TREE_BETA), operand<const float>(a, LIE_GDN_TREE_STATE),
        operand<const long long>(a, LIE_GDN_TREE_TABLE), operand<const int>(a, LIE_GDN_TREE_STARTS),
        operand<const int>(a, LIE_GDN_TREE_PLAN), static_cast<int>(a->nodes),
        operand<__nv_bfloat16>(a, LIE_GDN_TREE_Y), static_cast<int>(a->hk), static_cast<int>(a->hv),
        static_cast<int>(a->dv), pending, operand<float>(a, LIE_GDN_TREE_FINAL_STATE),
        operand<const long long>(a, LIE_GDN_TREE_FINAL_TABLE), static_cast<const unsigned*>(guard.data),a->convention);
    return result(cudaGetLastError(), e);
}
template <typename QK, bool GUARDED>
static lie_status dispatch_tree(const lie_cuda_gdn_tree_args* a, const lie_cuda_gdn_tree_sizes& s,
                               lie_cuda_span guard, lie_error* e) {
    // Exact original six selections; ordinary and guarded kernels are separate.
#define TREE(S, R, W, C) launch_tree<QK, S, R, W, C, GUARDED>(a, s, guard, e)
    if (a->slots == 0) return TREE(0, 8, 4, true);
    if (a->slots <= 2) return TREE(2, 4, 4, false);
    if (a->slots <= 4) return TREE(4, 2, 4, false);
    if (a->slots <= 8) return TREE(8, 2, 4, false);
    if (a->slots <= 16) return TREE(16, 2, 2, false);
    return TREE(32, 2, 1, false);
#undef TREE
}
template <bool GUARDED>
static lie_status submit_tree(const lie_cuda_gdn_tree_args* a, lie_cuda_span guard, lie_error* e) {
    lie_cuda_gdn_tree_sizes s;
    lie_status status;
    if constexpr (GUARDED) {
        status = lie_cuda_gdn_tree_guard_validate(a, guard, e);
        if (status != LIE_OK) return status;
        status = lie_cuda_gdn_tree_layout(a, &s, e);
    } else status = lie_cuda_gdn_tree_validate(a, &s, e);
    if (status != LIE_OK) return status;
    status = current_device(a->launch, e);
    if (status != LIE_OK) return status;
    if (a->key_type == LIE_GDN_TREE_F32) return dispatch_tree<float, GUARDED>(a, s, guard, e);
    return dispatch_tree<__nv_bfloat16, GUARDED>(a, s, guard, e);
}
template <typename QK, bool GUARDED>
static lie_status launch_replay(const lie_cuda_gdn_replay_args* a, const lie_cuda_gdn_replay_sizes& s,
                               lie_cuda_span guard, lie_error* e) {
    lie_original_gdn_tree::replay_kernel<QK, 8, 4, GUARDED>
        <<<dim3(s.grid_x, s.grid_y, s.grid_z), 128, 0, static_cast<cudaStream_t>(a->stream)>>>(
            static_cast<const long long*>(a->buffers[LIE_GDN_REPLAY_TABLE].data), static_cast<int>(a->layers),
            static_cast<const int*>(a->buffers[LIE_GDN_REPLAY_ROWS].data), static_cast<int>(a->row_stride),
            static_cast<const int*>(a->buffers[LIE_GDN_REPLAY_COUNTS].data), static_cast<int>(a->count_stride),
            static_cast<float*>(a->buffers[LIE_GDN_REPLAY_OUT].data), static_cast<int>(a->hk),
            static_cast<int>(a->hv), static_cast<int>(a->dv), static_cast<const unsigned*>(guard.data),a->convention);
    return result(cudaGetLastError(), e);
}
template <bool GUARDED>
static lie_status submit_replay(const lie_cuda_gdn_replay_args* a, lie_cuda_span guard, lie_error* e) {
    lie_cuda_gdn_replay_sizes s;
    lie_status status;
    if constexpr (GUARDED) {
        status = lie_cuda_gdn_replay_guard_validate(a, guard, e);
        if (status != LIE_OK) return status;
        status = lie_cuda_gdn_replay_layout(a, &s, e);
    } else status = lie_cuda_gdn_replay_validate(a, &s, e);
    if (status != LIE_OK) return status;
    status = current_device(a->launch, e);
    if (status != LIE_OK) return status;
    if (a->key_type == LIE_GDN_TREE_F32) return launch_replay<float, GUARDED>(a, s, guard, e);
    return launch_replay<__nv_bfloat16, GUARDED>(a, s, guard, e);
}
} // namespace

extern "C" lie_status lie_cuda_gdn_tree_prepare(lie_cuda_gdn_tree_launch* out, lie_error* e) {
    if (!out) {
        if (e) std::snprintf(e->message, sizeof(e->message), "Missing original GDN launch output");
        return LIE_INVALID;
    }
    int device = -1;
    cudaDeviceProp prop{};
    cudaError_t r = cudaGetDevice(&device);
    if (r == cudaSuccess) r = cudaGetDeviceProperties(&prop, device);
    if (r != cudaSuccess) return result(r, e);
    if (prop.maxThreadsPerBlock < 128 || prop.maxGridSize[0] <= 0 || prop.maxGridSize[1] <= 0 || prop.maxGridSize[2] <= 0) {
        if (e) std::snprintf(e->message, sizeof(e->message), "CUDA device cannot admit original GDN launch geometry");
        return LIE_BACKEND_FAILED;
    }
    size_t shared = prop.sharedMemPerBlockOptin ? prop.sharedMemPerBlockOptin : prop.sharedMemPerBlock;
    if (shared > UINT32_MAX) shared = UINT32_MAX;
    *out = {LIE_CUDA_GDN_TREE_ABI, sizeof(*out), device, static_cast<uint32_t>(prop.maxGridSize[0]),
            static_cast<uint32_t>(prop.maxGridSize[1]), static_cast<uint32_t>(prop.maxGridSize[2]),
            static_cast<uint32_t>(shared)};
    return LIE_OK;
}
extern "C" lie_status lie_cuda_gdn_tree_enqueue(const lie_cuda_gdn_tree_args* a, lie_error* e) {
    return submit_tree<false>(a, {}, e);
}
extern "C" lie_status lie_cuda_gdn_tree_guard_enqueue(const lie_cuda_gdn_tree_args* a, lie_cuda_span guard, lie_error* e) {
    return submit_tree<true>(a, guard, e);
}
extern "C" lie_status lie_cuda_gdn_replay_enqueue(const lie_cuda_gdn_replay_args* a, lie_error* e) {
    return submit_replay<false>(a, {}, e);
}
extern "C" lie_status lie_cuda_gdn_replay_guard_enqueue(const lie_cuda_gdn_replay_args* a, lie_cuda_span guard, lie_error* e) {
    return submit_replay<true>(a, guard, e);
}
