// SPDX-License-Identifier: MIT AND Apache-2.0
// Derived from qsa_score_matrix_carrier.cu at31d5ffb6, SHA256
// 6f7a9c9c7e36f3853d4ad930e431fd038ec62867ad4672e6b31b5de0f733a753.
// Balanced Q32/K128 reuse tile; original packing/MMA channel order/epilogue.
// C17 prepares per-function dynamic-shared admission before graph capture.
// Lossless power-of-two BF16 -> F16 carrier matrix diagnostic. Layout/staging
// is first-party; canonical head/div helpers retain qsa_score.cu TensorFold /
// MiaAI pins, Triton lowering provenance and third-party licenses/NOTICE.
// This is NOT a replacement for the public canonical score operator: MMA
// changes dot reduction order. Raw outputs remain untrusted diagnostics.
// F16 products have the documented at-least-F32 multiplication contract.
// Every finite carrier must round-trip exactly; unsafe vectors use canonical fallback.
#include "lie/cuda_qsa_score.h"
#include "triton_f32.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include "../../src/cuda_qsa_carrier_tile32x128.h"
namespace {
#include "qsa_score_query_helpers.cuh"
constexpr unsigned Q=LIE_QSA_TILE32X128_Q,K=LIE_QSA_TILE32X128_K,
    LD=LIE_QSA_TILE32X128_LD,LD_OUT=LIE_QSA_TILE32X128_LD_OUT,
    NT=LIE_QSA_TILE32X128_THREADS,HEADS=LIE_QSA_TILE32X128_HEADS,
    SHARED=LIE_QSA_TILE32X128_SHARED;
static_assert(HEADS==K&&SHARED==92800,"Balanced carrier shared extent");
__device__ bool outside_envelope(unsigned short bits) {
    unsigned magnitude=bits&0x7fffu;
    // Zero or normal finite2^-48..2^32. This is an eligibility flag, not
    // canonical numeric status. A later exact fallback must handle other data.
    return magnitude&&(magnitude<0x2780u||magnitude>0x4f80u);
}
__global__ void matrix_carrier_tile32x128(lie_cuda_qsa_score_args a,unsigned stride,
    const unsigned *upstream,float *absolute_sums,unsigned *unsafe) {
    const unsigned t=threadIdx.x,q0=blockIdx.x*Q,p0=*(const unsigned*)a.position.data;
    if(upstream&&*upstream) {
        if(!blockIdx.y&&t<Q&&q0+t<a.rows)
            atomicOr((unsigned*)a.row_status.data+q0+t,LIE_QSA_POOL_UPSTREAM);
        return;
    }
    if(*(const unsigned*)a.pool_status.data)return;
    if(p0>a.context||a.rows>a.context-p0) {
        if(!blockIdx.y&&t<Q&&q0+t<a.rows)
            atomicOr((unsigned*)a.row_status.data+q0+t,LIE_QSA_POOL_POSITION);
        return;
    }
    unsigned last=min(q0+Q,a.rows),complete_max=(p0+last)/4;
    if(complete_max<=a.budget/4||blockIdx.y*K>=complete_max)return;
    // No FP16 subnormal or rounded carrier is admitted. Each half-warp owns
    // one complete128-channel vector and derives its own exact power-of-two
    // scale. The original BF16 sources are read-only and remain canonical.
    extern __shared__ __align__(32) unsigned char arena[];
    __half *queries=(__half*)(arena+LIE_QSA_TILE32X128_QUERY);
    __half *keys=(__half*)(arena+LIE_QSA_TILE32X128_KEY);
    float *dot=(float*)(arena+LIE_QSA_TILE32X128_DOT);
    float *abs_dot=(float*)(arena+LIE_QSA_TILE32X128_ABS);
    int *query_scale=(int*)(arena+LIE_QSA_TILE32X128_QS);
    int *key_scale=(int*)(arena+LIE_QSA_TILE32X128_KS);
    unsigned *query_unsafe=(unsigned*)(arena+LIE_QSA_TILE32X128_QU);
    unsigned *key_unsafe=(unsigned*)(arena+LIE_QSA_TILE32X128_KU);
    if(t<Q)query_unsafe[t]=0;
    if(t<K)key_unsafe[t]=0;
    __syncthreads();
    for(unsigned flat=t*8;flat<HEADS*128;flat+=NT*8) {
        const unsigned index=flat/128,channel=flat%128;
        const unsigned row=q0+index/4,key_index=blockIdx.y*K+index;
        const bool live_query=row<a.rows&&(p0+row+1)/4>a.budget/4;
        const uint4 q=live_query?load8((const bf16*)a.queries.data+
            ((size_t)q0*4+index)*128+channel):make_uint4(0,0,0,0);
        const uint4 k=key_index<complete_max?load8((const bf16*)a.pooled.data+
            (size_t)key_index*128+channel):make_uint4(0,0,0,0);
        int qlo=128,qhi=-128,klo=128,khi=-128;unsigned qb=0,kb=0;
#pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned short x=component_bits(q,i),y=component_bits(k,i);
            const unsigned xm=x&0x7fffu,ym=y&0x7fffu;
            qb|=outside_envelope(x);kb|=outside_envelope(y);
            const int xe=(int)(xm>>7)-127,ye=(int)(ym>>7)-127;
            if(xm){qlo=min(qlo,xe);qhi=max(qhi,xe);}
            if(ym){klo=min(klo,ye);khi=max(khi,ye);}
        }
#pragma unroll
        for(unsigned step=8;step;step/=2) {
            qlo=min(qlo,__shfl_xor_sync(0xffffffffu,qlo,step,16));
            qhi=max(qhi,__shfl_xor_sync(0xffffffffu,qhi,step,16));
            klo=min(klo,__shfl_xor_sync(0xffffffffu,klo,step,16));
            khi=max(khi,__shfl_xor_sync(0xffffffffu,khi,step,16));
            qb|=__shfl_xor_sync(0xffffffffu,qb,step,16);
            kb|=__shfl_xor_sync(0xffffffffu,kb,step,16);
        }
        qb|=qhi-qlo>29;kb|=khi-klo>29;
        const int qs=qb||qhi==-128?0:15-qhi,ks=kb||khi==-128?0:15-khi;
        if(!(t%16)) {
            query_scale[index]=qs;key_scale[index]=ks;
            if(qb)atomicOr(query_unsafe+index/4,1u);
            if(kb)key_unsafe[index]=1u;
        }
        unsigned packed_q[4]={0},packed_k[4]={0};
#pragma unroll
        for(unsigned i=0;i<8;++i) {
            const unsigned short x=component_bits(q,i),y=component_bits(k,i);
            const unsigned xm=x&0x7fffu,ym=y&0x7fffu;
            const int xe=(int)(xm>>7)-127+qs+15,ye=(int)(ym>>7)-127+ks+15;
            const unsigned short xh=qb||!xm?(x&0x8000u):
                (unsigned short)((x&0x8000u)|((unsigned)xe<<10)|((x&127u)<<3));
            const unsigned short yh=kb||!ym?(y&0x8000u):
                (unsigned short)((y&0x8000u)|((unsigned)ye<<10)|((y&127u)<<3));
            packed_q[i/2]|=(unsigned)xh<<((i&1u)*16u);
            packed_k[i/2]|=(unsigned)yh<<((i&1u)*16u);
        }
        *(uint4*)(queries+index*LD+channel)=make_uint4(packed_q[0],packed_q[1],packed_q[2],packed_q[3]);
        *(uint4*)(keys+index*LD+channel)=make_uint4(packed_k[0],packed_k[1],packed_k[2],packed_k[3]);
    }
    __syncthreads();
    namespace wmma=nvcuda::wmma;
    const unsigned column=lie_qsa_tile32x128_key_panel(t/32);
    for(unsigned m=0;m<HEADS/16;++m) {
        wmma::fragment<wmma::accumulator,16,16,16,float> sum,abs_sum;
        wmma::fill_fragment(sum,0.f);wmma::fill_fragment(abs_sum,0.f);
        for(unsigned channel=0;channel<128;channel+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::col_major> kb;
            wmma::load_matrix_sync(qa,queries+lie_qsa_tile32x128_query_panel(m)*LD+channel,LD);
            wmma::load_matrix_sync(kb,keys+column*LD+channel,LD);
            wmma::mma_sync(sum,qa,kb,sum);
#pragma unroll
            for(unsigned i=0;i<qa.num_elements;++i)
                qa.x[i]=__ushort_as_half(__half_as_ushort(qa.x[i])&0x7fffu);
#pragma unroll
            for(unsigned i=0;i<kb.num_elements;++i)
                kb.x[i]=__ushort_as_half(__half_as_ushort(kb.x[i])&0x7fffu);
            wmma::mma_sync(abs_sum,qa,kb,abs_sum);
        }
        wmma::store_matrix_sync(dot+column,sum,LD_OUT,wmma::mem_row_major);
        wmma::store_matrix_sync(abs_dot+column,abs_sum,LD_OUT,wmma::mem_row_major);
        __syncthreads();
        for(unsigned flat=t;flat<4*K;flat+=NT) {
            const unsigned local_row=flat/K,key_local=flat%K;
            const unsigned q=m*4+local_row,row=q0+q,key_index=blockIdx.y*K+key_local;
            if(row>=a.rows)continue;
            const unsigned complete=(p0+row+1)/4;
            if(complete<=a.budget/4||key_index>=complete)continue;
            float total=0,absolute=0;bool bad=query_unsafe[q]||key_unsafe[key_local];
#pragma unroll
            for(unsigned h=0;h<4;++h) {
                const int exponent=127-query_scale[q*4+h]-key_scale[key_local];
                const float inverse=__int_as_float(exponent<<23);
                const float value=__fmul_rn(dot[(local_row*4+h)*LD_OUT+key_local],inverse);
                const float magnitude=__fmul_rn(abs_dot[(local_row*4+h)*LD_OUT+key_local],inverse);
                bad|=!isfinite(value)||!isfinite(magnitude)||magnitude<0;
                total=__fadd_rn(total,fmaxf(value,0.f));
                absolute=__fadd_ru(absolute,magnitude);
            }
            const float value=full_div(total,11.31370830535888671875f);
            bad|=!isfinite(value)||!isfinite(absolute);
            if(bad)atomicOr(unsafe+row,1u);
            ((float*)a.scores.data)[(size_t)row*stride+key_index]=value;
            absolute_sums[(size_t)row*stride+key_index]=absolute;
        }
        // No warp may overwrite the temporary tile before every consumer
        // completes; inputs and eligibility flags remain immutable throughout.
        __syncthreads();
    }
}
}
// Private diagnostic entry. C17 callers validate/disjoin every borrowed span,
// clear row_status + unsafe, poison outputs, and retain all loans until drain.
// unsafe is separate eligibility state; it is NOT a canonical failure status.
extern "C" cudaError_t lie_cuda_qsa_matrix_carrier_tile32x128_launch(
    const lie_cuda_qsa_score_args *a,unsigned stride,const unsigned *upstream,
    float *absolute_sums,unsigned *unsafe) {
    if(!a||!a->rows||a->rows>256||a->context<131073||a->context>262144||
       a->budget!=2048||!stride||!absolute_sums||!unsafe)return cudaErrorInvalidValue;
    matrix_carrier_tile32x128<<<dim3((a->rows+Q-1)/Q,((a->context+3)/4+K-1)/K),NT,SHARED,
        static_cast<cudaStream_t>(a->stream)>>>(*a,stride,upstream,absolute_sums,unsafe);
    return cudaGetLastError();
}
extern "C" cudaError_t lie_cuda_qsa_matrix_carrier_tile32x128_attributes(cudaFuncAttributes *a) {
    if(!a)return cudaErrorInvalidValue;
    return cudaFuncGetAttributes(a,matrix_carrier_tile32x128);
}
extern "C" cudaError_t lie_cuda_qsa_matrix_carrier_tile32x128_occupancy(int *blocks) {
    if(!blocks)return cudaErrorInvalidValue;
    cudaFuncAttributes a{};cudaError_t rc=cudaFuncGetAttributes(&a,matrix_carrier_tile32x128);
    if(rc!=cudaSuccess)return rc;
    if(a.maxDynamicSharedSizeBytes<(int)SHARED){*blocks=0;return cudaSuccess;}
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks,matrix_carrier_tile32x128,NT,SHARED);
}

extern "C" const void *lie_cuda_qsa_matrix_carrier_tile32x128_kernel(void) {
    return reinterpret_cast<const void *>(matrix_carrier_tile32x128);
}
