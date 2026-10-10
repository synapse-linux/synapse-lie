// SPDX-License-Identifier: MIT AND Apache-2.0
// Copyright (c) 2026 TensorFold contributors.
// Numerical v0.6.1 source from 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// See third_party/tensorfold-v061-path/{LICENSE,NOTICE} and TensorFold-LICENSE.
// Original numerical helpers/architecture branches; C launch guards are LIE-owned.
// Lane matmul: acc = fma(xs, b, fma(P, s, acc)) per group in order, K slices set by shape, so no row affects another.

#include "qmm_internal.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "qmm_frag.cuh"

namespace {

using namespace qmm_frag;

template <int GS, int BM, int BN, int WM, int WN, int STAGES, bool F32, bool CLUSTER, bool PIPE = false, bool GUARDED = false>
__global__ void __launch_bounds__(WM * WN * 32) qmm_kernel(
        const __nv_bfloat16* __restrict__ x, const float* __restrict__ xs, const uint32_t* __restrict__ w,
        const __nv_bfloat16* __restrict__ scales, const __nv_bfloat16* __restrict__ biases,
        void* __restrict__ out, float* __restrict__ part, int M, int N, int K, int SK, int npad, int ldx, int group, const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    using T = LaneTile<GS, BM, BN, WM, WN, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int KG = K / GS, per = KG / SK;
    const int2 at = tile_of(blockIdx.x, M, N, BM, BN, group);
    const int m0 = at.x, n0 = at.y, slice = blockIdx.z, g0 = slice * per;

    auto stage = [&](int s) { return buf + s * T::STAGE; };
    // one group's inputs, weights, scales, biases and input sums into stage s
    auto load = [&](int s, int g, int m0) {
        unsigned char* p = stage(s);
        for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16, x + static_cast<size_t>(row) * ldx + g * GS + ch * 8,
                  m0 + r < M);
        }
        unsigned char* pw = p + T::X;
        constexpr int TILE_BYTES = 64 * GS / 2;           // one stored 64-column tile's group block
        for (int c = tid; c < T::W / 16; c += T::THREADS) {
            const int t = c / (TILE_BYTES / 16), off = c % (TILE_BYTES / 16);
            const size_t tile = static_cast<size_t>(n0 / 64 + t) * KG + g;
            cp16(pw + c * 16, reinterpret_cast<const unsigned char*>(w) + tile * TILE_BYTES + off * 16);
        }
        unsigned char* ps = pw + T::W;
        for (int c = tid; c < 2 * (T::S / 16); c += T::THREADS) {
            const int which = c / (T::S / 16), off = c % (T::S / 16);
            const __nv_bfloat16* src = (which ? biases : scales) + static_cast<size_t>(g) * npad + n0 + off * 8;
            cp16(ps + which * T::S + off * 16, src);
        }
        float* px = reinterpret_cast<float*>(ps + 2 * T::S);
        for (int r = tid; r < BM; r += T::THREADS)
            cp4(px + r, xs + static_cast<size_t>(min(m0 + r, M - 1)) * KG + g);
    };

    {
        float acc[T::MT][T::NT][4];
#pragma unroll
        for (int i = 0; i < T::MT; ++i)
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
        // acc = fma(xs, b, fma(p, s, acc)) per output, the order every row gets
        auto epilogue = [&](float (&acc_)[T::MT][T::NT][4], const float (&d_)[T::MT][T::NT][4],
                            const float (&s_)[T::NT][2], const float (&b_)[T::NT][2], const float (&x_)[T::MT][2]) {
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc_[i][j][e] = __fmaf_rn(x_[i][e >> 1], b_[j][e & 1], __fmaf_rn(d_[i][j][e], s_[j][e & 1],
                                                                                       acc_[i][j][e]));
        };
        float dp[T::MT][T::NT][4], sp[T::NT][2], bp[T::NT][2], xp[T::MT][2];
#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            if (s < per) load(s, g0 + s, m0);
            commit();
        }
        for (int it = 0; it < per; ++it) {
            wait<STAGES - 2>();
            __syncthreads();
            const int next = it + STAGES - 1;
            if (next < per) load(next % STAGES, g0 + next, m0);
            commit();
            const unsigned char* p = stage(it % STAGES);
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(p + T::X);
            const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(p + T::X + T::W);
            const float* px = reinterpret_cast<const float*>(p + T::X + T::W + 2 * T::S);
            uint32_t words[T::NT][GS / 32];
#pragma unroll
            for (int j = 0; j < T::NT; ++j)
#pragma unroll
                for (int v = 0; v < GS / 32; ++v)
                    words[j][v] = pw[((wn * T::NT + j) * 32 + lane) * (GS / 32) + v];
            float d[T::MT][T::NT][4];
#pragma unroll
            for (int kt = 0; kt < GS / 16; ++kt) {
                uint32_t a[T::MT][4];
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    const int ch = kt * 2 + (lane >> 4);
                    ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
                }
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    const uint32_t b0 = pair(words[j][kt / 2], (kt & 1) * 8);
                    const uint32_t b1 = pair(words[j][kt / 2], (kt & 1) * 8 + 4);
#pragma unroll
                    for (int i = 0; i < T::MT; ++i) {
                        if (kt == 0) mma0(d[i][j], a[i], b0, b1);
                        else mma(d[i][j], a[i], b0, b1);
                    }
                }
                if (PIPE && kt == 0 && it > 0) epilogue(acc, dp, sp, bp, xp);      // the previous group's, between MMAs
            }
            float sv[T::NT][2], bv[T::NT][2], xv[T::MT][2];
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const int col = wn * (BN / WN) + j * 8 + (lane & 3) * 2;
                const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(ps + col);
                const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(ps + BN + col);
                sv[j][0] = __low2float(s2); sv[j][1] = __high2float(s2);
                bv[j][0] = __low2float(b2); bv[j][1] = __high2float(b2);
            }
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int row = wm * (BM / WM) + i * 16 + (lane >> 2);
                xv[i][0] = px[row];
                xv[i][1] = px[row + 8];
            }
            if constexpr (PIPE) {
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) dp[i][j][e] = d[i][j][e];
                    xp[i][0] = xv[i][0]; xp[i][1] = xv[i][1];
                }
#pragma unroll
                for (int j = 0; j < T::NT; ++j) {
                    sp[j][0] = sv[j][0]; sp[j][1] = sv[j][1]; bp[j][0] = bv[j][0]; bp[j][1] = bv[j][1];
                }
            } else {
                epilogue(acc, d, sv, bv, xv);
            }
        }
        if (PIPE && per > 0) epilogue(acc, dp, sp, bp, xp);
        wait<0>();
        __syncthreads();
        if constexpr (CLUSTER) {
#if __CUDA_ARCH__ < 900
            __trap();                                     // no clusters before sm_90: the host never launches this
#else
            // K slices of a tile form a cluster: slice 0 adds peers' partials in slice order, as reduce_kernel does
            constexpr int E = T::MT * T::NT * 4;
            auto cluster = cooperative_groups::this_cluster();
            float* mine = reinterpret_cast<float*>(buf);
            if (slice != 0) {
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e) mine[((i * T::NT + j) * 4 + e) * T::THREADS + tid] = acc[i][j][e];
            }
            cluster.sync();
            if (slice == 0) {
                for (int peer = 1; peer < SK; ++peer) {
                    const float* theirs = cluster.map_shared_rank(mine, peer);
#pragma unroll
                    for (int i = 0; i < T::MT; ++i)
#pragma unroll
                        for (int j = 0; j < T::NT; ++j)
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                acc[i][j][e] = acc[i][j][e] + theirs[((i * T::NT + j) * 4 + e) * T::THREADS + tid];
                }
            }
            cluster.sync();                               // peers keep their memory until slice 0 has read it
            if (slice != 0) return;
#endif
        }
#pragma unroll
        for (int i = 0; i < T::MT; ++i)
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                    if (row >= M) continue;
                    const float v0 = acc[i][j][2 * h], v1 = acc[i][j][2 * h + 1];
                    if (SK > 1 && !CLUSTER) {
                        float* dst = part + (static_cast<size_t>(slice) * M + row) * N + col;
                        if (col < N) dst[0] = v0;
                        if (col + 1 < N) dst[1] = v1;
                    } else if (F32) {
                        float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                        if (col < N) dst[0] = v0;
                        if (col + 1 < N) dst[1] = v1;
                    } else {
                        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                        if (col + 1 < N && (N & 1) == 0)
                            *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                        else {
                            if (col < N) dst[0] = __float2bfloat16_rn(v0);
                            if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                        }
                    }
                }
            }
    }
}

// The K slices' partial sums added in slice order, then rounded once.
template <bool F32, bool GUARDED>
__global__ void reduce_kernel(const float* __restrict__ part, void* __restrict__ out, long long total, int SK, const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float acc = part[i];
    for (int s = 1; s < SK; ++s) acc = acc + part[s * total + i];
    if (F32) reinterpret_cast<float*>(out)[i] = acc;
    else reinterpret_cast<__nv_bfloat16*>(out)[i] = __float2bfloat16_rn(acc);
}

template <int BM, bool F32, bool CLUSTER, bool GUARDED=false>
lie_status launch(const lie_cuda_qmm_args& a, const lie_cuda_qmm_sizes& s,lie_error *e,bool partials=false,const unsigned *guard=nullptr,bool buffered=false) {
    using T = LaneTile<32, BM, 64, 1, 4, 4>;
    auto kernel = qmm_kernel<32, BM, 64, 1, 4, 4, F32, CLUSTER, false, GUARDED>;
    lie_status result=lie_qmm_configure(a,reinterpret_cast<const void *>(kernel),T::SMEM,e);
    if(result!=LIE_OK)return result;
    const int M=a.m,N=a.n,K=a.k,SK=s.split_k;
    int row_tiles=(M+BM-1)/BM;
    int group=std::max(1,std::min(row_tiles,static_cast<int>((12LL<<20)/(static_cast<long long>(BM)*K*2))));
    cudaLaunchConfig_t config={};
    config.gridDim=dim3(row_tiles*((N+63)/64),1,SK);
    config.blockDim=dim3(T::THREADS);
    config.dynamicSmemBytes=T::SMEM;
    config.stream=static_cast<cudaStream_t>(a.stream);
    cudaLaunchAttribute attr={};
    if (CLUSTER) {
        attr.id=cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim.x=1;attr.val.clusterDim.y=1;attr.val.clusterDim.z=SK;
        config.attrs=&attr;config.numAttrs=1;
    }
    return lie_qmm_cuda_result(cudaLaunchKernelEx(&config,kernel,
        static_cast<const __nv_bfloat16*>(a.x.data),static_cast<const float*>(a.sums.data),
        static_cast<const uint32_t*>(a.words.data),static_cast<const __nv_bfloat16*>(a.scales.data),
        static_cast<const __nv_bfloat16*>(a.biases.data),a.output.data,
        partials?static_cast<float*>(a.output.data):buffered?static_cast<float*>(a.partials.data):nullptr,
        M,N,K,SK,static_cast<int>(s.padded_n),static_cast<int>(a.input_stride),group,guard),e);
}
template <bool F32, bool CLUSTER, bool GUARDED=false>
lie_status dispatch(const lie_cuda_qmm_args& a,const lie_cuda_qmm_sizes& s,lie_error *e,const unsigned *guard=nullptr,bool buffered=false) {
    if (s.row_tile==16) return launch<16,F32,CLUSTER,GUARDED>(a,s,e,false,guard,buffered);
    if (s.row_tile==32) return launch<32,F32,CLUSTER,GUARDED>(a,s,e,false,guard,buffered);
    return launch<64,F32,CLUSTER,GUARDED>(a,s,e,false,guard,buffered);
}
template <bool F32, bool GUARDED>
lie_status buffered_decode(const lie_cuda_qmm_args& a,const lie_cuda_qmm_sizes& s,const unsigned *guard,lie_error *e) {
    lie_status st=dispatch<F32,false,GUARDED>(a,s,e,guard,true);
    if (st!=LIE_OK) return st;
    const long long total=static_cast<long long>(a.m)*a.n;
    const int blocks=static_cast<int>((total+255)/256);
    reduce_kernel<F32,GUARDED><<<blocks,256,0,static_cast<cudaStream_t>(a.stream)>>>(
        static_cast<const float*>(a.partials.data),a.output.data,total,s.split_k,guard);
    return lie_qmm_cuda_result(cudaGetLastError(),e);
}
} // namespace
lie_status lie_qmm_decode_launch(const lie_cuda_qmm_args& a,const lie_cuda_qmm_sizes& s,lie_error *e) {
    if (s.split_k>8) return a.output_f32?buffered_decode<true,false>(a,s,nullptr,e):buffered_decode<false,false>(a,s,nullptr,e);
    if (a.output_f32) return s.split_k>1?dispatch<true,true>(a,s,e):dispatch<true,false>(a,s,e);
    return s.split_k>1?dispatch<false,true>(a,s,e):dispatch<false,false>(a,s,e);
}
lie_status lie_qmm_partials_launch(const lie_cuda_qmm_args& a,const lie_cuda_qmm_sizes& s,lie_error *e) {
    if (s.row_tile==16) return launch<16,true,false>(a,s,e,true);
    if (s.row_tile==32) return launch<32,true,false>(a,s,e,true);
    return launch<64,true,false>(a,s,e,true);
}

lie_status lie_qmm_decode_guarded_launch(const lie_cuda_qmm_args& a,const lie_cuda_qmm_sizes& s,const unsigned *guard,lie_error *e) {
    if (s.split_k>8) return a.output_f32?buffered_decode<true,true>(a,s,guard,e):buffered_decode<false,true>(a,s,guard,e);
    if (a.output_f32) return s.split_k>1?dispatch<true,true,true>(a,s,e,guard):dispatch<true,false,true>(a,s,e,guard);
    return s.split_k>1?dispatch<false,true,true>(a,s,e,guard):dispatch<false,false,true>(a,s,e,guard);
}

lie_status lie_qmm_partials_guarded_launch(const lie_cuda_qmm_args& a,const lie_cuda_qmm_sizes& s,const unsigned *guard,lie_error *e) {
    if (s.row_tile==16) return launch<16,true,false,true>(a,s,e,true,guard);
    if (s.row_tile==32) return launch<32,true,false,true>(a,s,e,true,guard);
    return launch<64,true,false,true>(a,s,e,true,guard);
}
