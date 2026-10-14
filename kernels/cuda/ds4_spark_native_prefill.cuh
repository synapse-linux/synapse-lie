// SPDX-License-Identifier: MIT
// Derived from matrixfede/ds4@31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e,
// ds4_qwen4_cuda.cuh: matrix_tc, pack_half_components, dense_f16_components, hc_rows.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
// Preserve 64x16 tiles, padded TF32 planes, four ordered MMA products and
// separate corrections, flushing accumulation every256 K. BF16 loan loads,
// source F16/F32 access, stride and output stores are boundary adapters.
// HC repeats the source half-component projection and applies hc_rows in
// source stream order with LIE's existing BF16 intermediate boundaries.
#ifndef LIE_DS4_SPARK_NATIVE_PREFILL_CUH
#define LIE_DS4_SPARK_NATIVE_PREFILL_CUH
#include "ds4_spark_native_decode.cuh"
#include <mma.h>
namespace lie_ds4_spark {
template<unsigned TYPE,bool OUTPUT_F32>
__global__ void matrix_tc(void *out, const B *x, const char *w0,
        unsigned T, unsigned K, unsigned M, uint64_t rb, unsigned xs) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32, r0 = blockIdx.x*64;
    /* Padding separates the banks of adjacent rows in the TF32 fragment
     * loads. The leading planes also hold the completed output tiles. */
    __shared__ __align__(32) float ah[64][36], al[64][36];
    __shared__ __align__(32) float bh[16][36], bl[16][36];
    for (unsigned t0 = blockIdx.z*16; t0 < T; t0 += gridDim.z*16) {
        wm::fragment<wm::accumulator,16,16,8,float> acc, corr, total;
        wm::fill_fragment(acc,0);
        wm::fill_fragment(corr,0);
        wm::fill_fragment(total,0);
        for (unsigned k0 = 0; k0 < K; k0 += 32) {
            for (unsigned j = tid; j < 64*32; j += 128) {
                const unsigned r = j/32, kk = j%32, row = r0+r, col = k0+kk;
                const uint64_t off = (uint64_t)row*rb;
                const float a = row < M && col < K ? (TYPE==0?((const float *)(w0+off))[col]:
                    __half2float(((const __half *)(w0+off))[col])) : 0;
                ah[r][kk] = wm::__float_to_tf32(a);
                al[r][kk] = wm::__float_to_tf32(a-ah[r][kk]);
            }
            for (unsigned j = tid; j < 16*32; j += 128) {
                const unsigned item = t0+j/32, kk = j%32, col = k0+kk;
                const float b = item < T && col < K ? __bfloat162float(x[(uint64_t)item*xs+col]) : 0;
                bh[j/32][kk] = wm::__float_to_tf32(b);
                bl[j/32][kk] = wm::__float_to_tf32(b-bh[j/32][kk]);
            }
            __syncthreads();
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 8) {
                wm::fragment<wm::matrix_a,16,16,8,wm::precision::tf32,wm::row_major> a, alo;
                wm::fragment<wm::matrix_b,16,16,8,wm::precision::tf32,wm::col_major> b, blo;
                wm::load_matrix_sync(a,&ah[warp*16][k],36);
                wm::load_matrix_sync(alo,&al[warp*16][k],36);
                wm::load_matrix_sync(b,&bh[0][k],36);
                wm::load_matrix_sync(blo,&bl[0][k],36);
                wm::mma_sync(corr,alo,blo,corr);
                wm::mma_sync(corr,alo,b,corr);
                wm::mma_sync(corr,a,blo,corr);
                wm::mma_sync(acc,a,b,acc);
            }
            __syncthreads();
            /* Bound tensor-core accumulation depth. CUDA FP32 adds the
             * partial sums, avoiding drift on long HC projection rows. */
            if ((k0+32)%256 == 0 || k0+32 >= K) {
                for (unsigned i = 0; i < acc.num_elements; i++) {
                    total.x[i] += acc.x[i] + corr.x[i];
                }
                wm::fill_fragment(acc,0);
                wm::fill_fragment(corr,0);
            }
        }
        wm::store_matrix_sync(&ah[warp*16][0],total,36,wm::mem_row_major);
        __syncthreads();
        for (unsigned j = tid; j < 64*16; j += 128) {
            const unsigned row = r0+j/16, item = t0+j%16;
            if (row < M && item < T) {
                const float v=ah[j/16][j%16];
                native_store<OUTPUT_F32>(out,(uint64_t)item*M+row,v);
            }
        }
        __syncthreads();
    }
#endif
}

// Source pack_half_components, reading exactly expanded BF16 loan values.
// Row powers of two protect half range; scaled residual remains separate.
static __global__ void pack_half_components(float *scales, __half *hi, __half *lo,
        const B *x, unsigned K, unsigned xs) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    __shared__ float maxima[256], inv;
    float mx = 0;
    for (unsigned k = tid; k < K; k += 256) mx = fmaxf(mx,fabsf(__bfloat162float(x[(uint64_t)row*xs+k])));
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (tid < d) maxima[tid] = fmaxf(maxima[tid],maxima[tid+d]);
        __syncthreads();
    }
    if (!tid) {
        const int e = maxima[0] > 0 ? max(-120,min(120,(int)((__float_as_uint(maxima[0])>>23)&255)-127)) : 0;
        inv = ldexpf(1,-e); scales[row] = ldexpf(1,e);
    }
    __syncthreads();
    for (unsigned k = tid; k < K; k += 256) {
        const float v = __bfloat162float(x[(uint64_t)row*xs+k])*inv;
        const __half h = __float2half_rn(v);
        hi[(uint64_t)row*K+k] = h;
        lo[(uint64_t)row*K+k] = __float2half_rn((v-__half2float(h))*4096);
    }
}

__device__ __forceinline__ void copy16(void *dst,const void *src,bool valid) {
    const unsigned shared=(unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::
        "r"(shared),"l"(src),"r"(valid?16:0):"memory");
}
// Source dense_f16_components: 64x64 tile, eight warps, three padded planes,
// two FP32 accumulators and original rescale; HC hc_rows epilogue is fused
// only to preserve LIE's existing compact output loan, not to change math.
template<bool HC,bool OUTPUT_F32=false>
__global__ void dense_f16_components(void *out, const __half *xh, const __half *xl,
        const __half *w, const float *scales, unsigned T, unsigned K, unsigned M, const B *normed=nullptr, B *projected=nullptr) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32;
    const unsigned m0 = blockIdx.x*64, t0 = blockIdx.y*64;
    union Tile { __half data[3][64][72]; float result[64][64]; };
    __shared__ __align__(32) Tile tile;
    float mixed[16]={};
    for(unsigned stream=0;stream<(HC?4u:1u);++stream) {
    wm::fragment<wm::accumulator,16,16,16,float> hi[2], lo[2];
    for (unsigned j = 0; j < 2; j++) {
        wm::fill_fragment(hi[j],0);
        wm::fill_fragment(lo[j],0);
    }
    for (unsigned k0 = 0; k0 < K; k0 += 64) {
        for (unsigned i = tid*8; i < 4096; i += 2048) {
            const unsigned r = i/64, k = i%64;
            const bool valid_w = m0+r < M, valid_x = t0+r < T;
            copy16(&tile.data[0][r][k],w+((uint64_t)stream*M+(valid_w ? m0+r : 0))*K+k0+k,valid_w);
            copy16(&tile.data[1][r][k],xh+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
            copy16(&tile.data[2][r][k],xl+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        for (unsigned k = 0; k < 64; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major> a;
            wm::load_matrix_sync(a,&tile.data[0][(warp%4)*16][k],72);
            for (unsigned j = 0; j < 2; j++) {
                wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major> b, c;
                wm::load_matrix_sync(b,&tile.data[1][(warp/4)*32+j*16][k],72);
                wm::load_matrix_sync(c,&tile.data[2][(warp/4)*32+j*16][k],72);
                wm::mma_sync(hi[j],a,b,hi[j]);
                wm::mma_sync(lo[j],a,c,lo[j]);
            }
        }
        __syncthreads();
    }
    for (unsigned j = 0; j < 2; j++) {
        for (unsigned i = 0; i < hi[j].num_elements; i++) hi[j].x[i] += lo[j].x[i]*0x1p-12f;
        wm::store_matrix_sync(&tile.result[(warp%4)*16][(warp/4)*32+j*16],hi[j],64,wm::mem_row_major);
    }
    __syncthreads();
    for (unsigned i = tid; i < 4096; i += 256) {
        const unsigned m = m0+i%64, t = t0+i/64;
        if (m < M && t < T) {
            const float v=tile.result[i%64][i/64]*scales[t];
            const B rounded=__float2bfloat16_rn(v);
            if constexpr(HC) {
                const uint64_t at=((uint64_t)t*4+stream)*M+m;
                if(projected)projected[at]=rounded;
                const float gate=__bfloat162float(__float2bfloat16_rn(1.f/(1.f+expf(-__bfloat162float(rounded)))));
                mixed[i/256]=__fadd_rn(mixed[i/256],__bfloat162float(__float2bfloat16_rn(gate*__bfloat162float(normed[at]))));
            } else if constexpr(OUTPUT_F32)((float *)out)[(uint64_t)t*M+m]=v;
            else ((B *)out)[(uint64_t)t*M+m]=rounded;
        }
    }
    __syncthreads();
    } // stream
    if constexpr(HC)for(unsigned i=tid;i<4096;i+=256) {
        const unsigned m=m0+i%64,t=t0+i/64;
        if(m<M&&t<T)((B *)out)[(uint64_t)t*M+m]=__float2bfloat16_rn(__fdiv_rn(mixed[i/256],4.f));
    }
#endif
}

}
#endif
