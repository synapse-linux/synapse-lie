// SPDX-License-Identifier: MIT AND Apache-2.0
// CUDA translation of the routing/combination arithmetic in TensorFold cuda/moe.py
// initial MIT basis 191188075bca56a7c71074a79375eb4c1cb22e1c; selected constant
// top-k/parallel weights, combine and router geometry from frozen v0.6.1
// 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Copyright (c) 2026 TensorFold
// contributors; retain TensorFold-LICENSE and tensorfold-v061-path/{LICENSE,NOTICE}.
// Router MMAv2 staging/warp/swizzle/operand rules are also derived from MIT Triton
// f797708c0626e5f9840ca5b0a98790e2c7cb09ad; retain the pinned compiler
// reference LICENSE/provenance under third_party/triton-f797708c-pipeline.
// CUDA layout/launches and
// finite/fault handling: Copyright (c) 2026 Synapse contributors.
#include "cuda_moe_internal.h"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <climits>
#include <cstdio>
namespace {
__device__ void copy16(void *to,const void *from,bool valid) {
    unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(address),"l"(from),"r"(valid?16:0) : "memory");
}
__device__ void commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<unsigned GROUPS> __device__ void wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(GROUPS) : "memory");
}
// Compiler-inferred BF16 dot uses kWidth2: vec8/perPhase1/maxPhase8. Each
// 16-byte sector stays contiguous; phase permutes sectors within 64 values.
template<unsigned BK> __device__ __forceinline__ unsigned shared_index(unsigned row,unsigned col) {
    static_assert(BK>=64 && BK%64==0);
    return row*BK+(col^((row&7u)*8u));
}
__device__ __forceinline__ void matrix4(unsigned (&r)[4],const __nv_bfloat16 *p) {
    unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]) : "r"(address) : "memory");
}
__device__ void mma(float (&c)[4],unsigned a0,unsigned a1,unsigned a2,unsigned a3,unsigned b0,unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
// Direct MMAv2 operand loads have compiler latency STAGES-1. Reverse-stage
// cluster order consumes the current register tile before the cyclic shared
// slot is reused. One commit per operand preserves the compiler's A/B groups.
template<int BM,int BN,int BK,int WM,int WN,int STAGES,bool GUARDED=false,unsigned D=0,unsigned NE=0>
__global__ __launch_bounds__(128) void router(const __nv_bfloat16 *x,const __nv_bfloat16 *w,float *out,
                                            unsigned rows,unsigned expert_count,unsigned dimensions,unsigned stride,const unsigned *guard) {
    if constexpr (GUARDED) { if (*guard) return; }
    const unsigned n=NE?NE:expert_count,k=D?D:dimensions;
    constexpr unsigned BUFFERS=STAGES-1,RM=BM/(16*WM),RN=BN/(8*WN),RK=BK/16;
    static_assert(WM*WN==4 && BM%(16*WM)==0 && BN%(8*WN)==0 && BK%32==0);
    static_assert(BUFFERS>=2 && BUFFERS<=3);
    extern __shared__ __align__(16) __nv_bfloat16 tiles[];
    const unsigned tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4;
    // MMAv2 warp order is row-major, so N varies fastest.
    const unsigned warp_m=warp/WN,warp_n=warp%WN;
    const unsigned row0=blockIdx.x*BM,col0=blockIdx.y*BN;
    auto stage=[&](unsigned block) {
        __nv_bfloat16 *s=tiles+(block%BUFFERS)*(BM+BN)*BK;unsigned k0=block*BK;
        for (unsigned i=tid*8;i<BM*BK;i+=128*8) {
            unsigned rr=i/BK,cc=i%BK,r=row0+rr,c=k0+cc;bool valid=r<rows && c<k;
            copy16(s+shared_index<BK>(rr,cc),valid?x+static_cast<size_t>(r)*stride+c:x,valid);
        }
        commit();
        for (unsigned i=tid*8;i<BN*BK;i+=128*8) {
            unsigned rr=i/BK,cc=i%BK,r=col0+rr,c=k0+cc;bool valid=r<n && c<k;
            copy16(s+BM*BK+shared_index<BK>(rr,cc),valid?w+static_cast<size_t>(r)*k+c:w,valid);
        }
        commit();
    };
    float acc[RM][RN][4]={};
    #pragma unroll
    for(unsigned ahead=0;ahead<BUFFERS;++ahead)stage(ahead);
    for (unsigned block=0;block<(k+BK-1)/BK;++block) {
        wait<2*(BUFFERS-1)>();__syncthreads();
        const __nv_bfloat16 *a=tiles+(block%BUFFERS)*(BM+BN)*BK,*b=a+BM*BK;
        unsigned af[RK][RM][4],bf[RK][RN][2];
        // Original dot operand register order is outer tile, then K. A's
        // x4 matrices are [M0K0,M8K0,M0K8,M8K8]. B's x4 spans two K16
        // tiles of one N8 tile: [N0K0,N0K8,N0K16,N0K24]. All lanes
        // execute each matrix load after the existing publishing barrier.
        #pragma unroll
        for (unsigned m=0;m<RM;++m) {
            #pragma unroll
            for (unsigned kk=0;kk<RK;++kk) {
                unsigned r=16*(m*WM+warp_m)+(lane&15),c=16*kk+(lane/16)*8;
                matrix4(af[kk][m],a+shared_index<BK>(r,c));
            }
        }
        #pragma unroll
        for (unsigned nt=0;nt<RN;++nt) {
            #pragma unroll
            for (unsigned kk=0;kk<RK;kk+=2) {
                unsigned r=8*(nt*WN+warp_n)+(lane&7),c=16*kk+(lane/8)*8,values[4];
                matrix4(values,b+shared_index<BK>(r,c));
                bf[kk][nt][0]=values[0];bf[kk][nt][1]=values[1];
                bf[kk+1][nt][0]=values[2];bf[kk+1][nt][1]=values[3];
            }
        }
        #pragma unroll
        for(unsigned kk=0;kk<RK;++kk) {
            #pragma unroll
            for(unsigned m=0;m<RM;++m) {
                #pragma unroll
                for(unsigned nt=0;nt<RN;++nt)
                    mma(acc[m][nt],af[kk][m][0],af[kk][m][1],af[kk][m][2],af[kk][m][3],bf[kk][nt][0],bf[kk][nt][1]);
            }
        }
        // Other warps may still consume the shared tile. Speculative tail
        // copies zero-fill and keep two groups per iteration for wait counts.
        __syncthreads();
        stage(block+BUFFERS);
    }
    wait<0>();
    #pragma unroll
    for (unsigned m=0;m<RM;++m) {
        #pragma unroll
        for (unsigned nt=0;nt<RN;++nt) {
            unsigned r=row0+16*(m*WM+warp_m)+g,c=col0+8*(nt*WN+warp_n)+2*t;
            #pragma unroll
            for (unsigned h=0;h<2;++h) {
                if (r+8*h<rows && c<n) out[static_cast<size_t>(r+8*h)*n+c]=acc[m][nt][2*h];
                if (r+8*h<rows && c+1<n) out[static_cast<size_t>(r+8*h)*n+c+1]=acc[m][nt][2*h+1];
            }
        }
    }
}
__device__ float bf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
// Preserve the current original _topk_rows PTX, including its division
// rounding before the BF16 weight store. Ordinary CUDA division crosses
// a BF16 midpoint on the retained actual layer35 row900 logits.
__device__ float router_exp(float x) {
    float y=x*0x1.715476p+0f,z;
    asm("ex2.approx.f32 %0,%1;":"=f"(z):"f"(y));return z;
}
__device__ float router_divide(float x,float y) {
    float z;asm("div.full.f32 %0,%1,%2;":"=f"(z):"f"(x),"f"(y));return z;
}
__device__ void warp_max(float &v,int &id) {
    #pragma unroll
    for (unsigned delta=16;delta;delta>>=1) {
        float other=__shfl_down_sync(0xffffffffu,v,delta);int oi=__shfl_down_sync(0xffffffffu,id,delta);
        if (other>v || (other==v && oi<id)) { v=other;id=oi; }
    }
}
template<unsigned NE=0,unsigned TOPK=0,bool GUARDED=false>
__global__ __launch_bounds__(128) void select(const float *logits,int *picks,float *weights,unsigned experts,unsigned slot_count,const unsigned *guard) {
    const unsigned slots=TOPK?TOPK+1:slot_count,routed=slots-1;
    if constexpr (GUARDED) { if (*guard) { if (threadIdx.x<slots) { picks[(size_t)blockIdx.x*slots+threadIdx.x]=-1;weights[(size_t)blockIdx.x*slots+threadIdx.x]=0; }return; } }
    __shared__ float values[4],selected[TOPK?TOPK:32],best,denominator;__shared__ int indices[4],chosen;
    unsigned row=blockIdx.x,tid=threadIdx.x,ne=NE?NE:experts-1;
    float candidates[8];bool invalid=false;
    #pragma unroll
    for (unsigned i=0;i<8;++i) { unsigned at=tid+128*i;float v=at<ne?logits[static_cast<size_t>(row)*experts+at]:-CUDART_INF_F;
        candidates[i]=v;invalid|=at<ne && !isfinite(v); }
    float shared=logits[static_cast<size_t>(row)*experts+ne];invalid|=!isfinite(shared);
    if (__syncthreads_or(invalid)) {
        if (tid<slots) { picks[static_cast<size_t>(row)*slots+tid]=-1;weights[static_cast<size_t>(row)*slots+tid]=0; }
        return;
    }
    float total=0,top=0;
    #pragma unroll
    for (unsigned j=0;j<routed;++j) {
        float value=-CUDART_INF_F;int id=INT_MAX;
        #pragma unroll
        for (unsigned i=0;i<8;++i) { int at=static_cast<int>(tid+128*i);float v=candidates[i];
            if (v>value || (v==value && at<id)) { value=v;id=at; } }
        warp_max(value,id);
        if (tid%32==0) { values[tid/32]=value;indices[tid/32]=id; }
        __syncthreads();
        if (tid<32) {
            float v=tid<4?values[tid]:-CUDART_INF_F;int i=tid<4?indices[tid]:INT_MAX;warp_max(v,i);
            if (!tid) { best=v;chosen=i; }
        }
        __syncthreads();
        if (!tid) {
            if (!j) top=best;
            float ex=router_exp(best-top);selected[j]=ex;total+=ex;
            picks[static_cast<size_t>(row)*slots+j]=chosen;
            if(j+1==routed)denominator=total;
        }
        #pragma unroll
        for (unsigned i=0;i<8;++i) if (static_cast<int>(tid+128*i)==chosen) candidates[i]=-CUDART_INF_F;
        __syncthreads();
    }
    // The final slot barrier publishes all selected exponentials and the
    // ordered denominator before independent lanes normalize their weights.
    if(tid<routed)weights[static_cast<size_t>(row)*slots+tid]=bf(router_divide(selected[tid],denominator));
    if(tid==routed) {
        picks[static_cast<size_t>(row)*slots+slots-1]=ne;
        weights[static_cast<size_t>(row)*slots+slots-1]=bf(router_divide(1.f,1.f+router_exp(-bf(shared))));
    }
}
template<unsigned SLOTS,bool BF>
__global__ void combine(const void *y,const float *weights,const int *counts,__nv_bfloat16 *out,unsigned dims,unsigned slots) {
    if (__ldg(counts+2)) return;
    const unsigned count=SLOTS?SLOTS:slots,d=blockIdx.y*512+threadIdx.x*4;
    size_t first=static_cast<size_t>(blockIdx.x)*count;float sum[4]={};
    #pragma unroll
    for(unsigned s=0;s<count;++s) {
        float weight=weights[first+s];
        #pragma unroll
        for(unsigned j=0;j<4;++j)if(d+j<dims) {
            size_t at=(first+s)*dims+d+j;
            float value=BF?__bfloat162float(static_cast<const __nv_bfloat16*>(y)[at]):static_cast<const float*>(y)[at];
            sum[j]=__fmaf_rn(weight,value,sum[j]);
        }
    }
    #pragma unroll
    for(unsigned j=0;j<4;++j)if(d+j<dims)out[static_cast<size_t>(blockIdx.x)*dims+d+j]=__float2bfloat16_rn(sum[j]);
}
lie_status result(cudaError_t r,lie_error *e) {
    if (r==cudaSuccess) return LIE_OK;
    if (e) std::snprintf(e->message,sizeof(e->message),"CUDA MoE failed: %s; drain stream",cudaGetErrorString(r));
    return LIE_BACKEND_FAILED;
}
lie_status configure_shared(void *,const void *kernel,uint32_t property,uint64_t value,lie_error *e) {
    if(property!=LIE_KERNEL_SETUP_SHARED_LIMIT || !value || value>INT_MAX) {
        if(e)std::snprintf(e->message,sizeof(e->message),"Invalid MoE shared-memory limit");
        return LIE_INVALID;
    }
    return result(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,static_cast<int>(value)),e);
}
template<int BM,int BN,int BK,int WM,int WN,int STAGES,bool GUARDED=false,unsigned D=0,unsigned NE=0>
lie_status launch_router(const lie_cuda_moe_args &a,const unsigned *guard,lie_error *e) {
    constexpr unsigned shared=(STAGES-1)*(BM+BN)*BK*sizeof(__nv_bfloat16);
    if constexpr(shared>48*1024) {
        const void *kernel=reinterpret_cast<const void*>(router<BM,BN,BK,WM,WN,STAGES,GUARDED,D,NE>);
        lie_status st=a.kernel_setup?lie_kernel_setup_require(a.kernel_setup,kernel,LIE_KERNEL_SETUP_SHARED_LIMIT,
            shared,configure_shared,nullptr,e):configure_shared(nullptr,kernel,LIE_KERNEL_SETUP_SHARED_LIMIT,shared,e);
        if(st!=LIE_OK)return st;
    }
    dim3 grid((a.plan.rows+BM-1)/BM,(a.plan.experts+BN-1)/BN);
    router<BM,BN,BK,WM,WN,STAGES,GUARDED,D,NE><<<grid,128,shared,static_cast<cudaStream_t>(a.plan.stream)>>>(
        static_cast<const __nv_bfloat16*>(a.x.data),static_cast<const __nv_bfloat16*>(a.router.data),
        static_cast<float*>(a.logits.data),a.plan.rows,a.plan.experts,a.dims,a.input_stride,guard);
    return result(cudaGetLastError(),e);
}
template<bool GUARDED,unsigned D,unsigned NE>
lie_status dispatch_router_shape(const lie_cuda_moe_args *a,const unsigned *guard,lie_error *e) {
    if(a->plan.rows<=16)return launch_router<16,32,256,1,4,4,GUARDED,D,NE>(*a,guard,e);
    if(a->plan.rows<=32)return launch_router<32,64,64,1,4,3,GUARDED,D,NE>(*a,guard,e);
    if(a->plan.rows<=64)return launch_router<64,64,64,2,2,3,GUARDED,D,NE>(*a,guard,e);
    return launch_router<128,64,64,2,2,3,GUARDED,D,NE>(*a,guard,e);
}
template<bool GUARDED> lie_status dispatch_router(const lie_cuda_moe_args *a,const unsigned *guard,lie_error *e) {
    if(a->dims==2560 && a->plan.experts==513)return dispatch_router_shape<GUARDED,2560,513>(a,guard,e);
    return dispatch_router_shape<GUARDED,0,0>(a,guard,e);
}
template<bool GUARDED> lie_status launch_select(const lie_cuda_moe_args *a,const unsigned *guard,lie_error *e) {
    auto stream=static_cast<cudaStream_t>(a->plan.stream);
    if(a->plan.experts==513 && a->plan.slots==11)
        select<512,10,GUARDED><<<a->plan.rows,128,0,stream>>>(static_cast<const float*>(a->logits.data),
            static_cast<int*>(a->plan.picks.data),static_cast<float*>(a->weights.data),a->plan.experts,a->plan.slots,guard);
    else
        select<0,0,GUARDED><<<a->plan.rows,128,0,stream>>>(static_cast<const float*>(a->logits.data),
            static_cast<int*>(a->plan.picks.data),static_cast<float*>(a->weights.data),a->plan.experts,a->plan.slots,guard);
    return result(cudaGetLastError(),e);
}
template<unsigned SLOTS> lie_status launch_combine(const lie_cuda_moe_args *a,lie_error *e) {
    dim3 grid(a->plan.rows,(a->dims+511)/512);cudaStream_t stream=static_cast<cudaStream_t>(a->plan.stream);
    if(a->plan.prefill)combine<SLOTS,true><<<grid,128,0,stream>>>(a->pair_output.data,static_cast<const float*>(a->weights.data),
        static_cast<const int*>(a->plan.counts.data),static_cast<__nv_bfloat16*>(a->output.data),a->dims,a->plan.slots);
    else combine<SLOTS,false><<<grid,128,0,stream>>>(a->pair_output.data,static_cast<const float*>(a->weights.data),
        static_cast<const int*>(a->plan.counts.data),static_cast<__nv_bfloat16*>(a->output.data),a->dims,a->plan.slots);
    return result(cudaGetLastError(),e);
}
}
extern "C" lie_status lie_cuda_moe_router(const lie_cuda_moe_args *a,lie_error *e) {
    int device=-1;cudaError_t r=cudaGetDevice(&device);if (r!=cudaSuccess) return result(r,e);
    if (device!=a->launch.device) { if (e) std::snprintf(e->message,sizeof(e->message),"MoE belongs to another CUDA device");return LIE_WRONG_OWNER; }
    return dispatch_router<false>(a,nullptr,e);
}
extern "C" lie_status lie_cuda_moe_select(const lie_cuda_moe_args *a,lie_error *e) {
    return launch_select<false>(a,nullptr,e);
}
extern "C" lie_status lie_cuda_moe_combine(const lie_cuda_moe_args *a,lie_error *e) {
    return a->plan.slots==11?launch_combine<11>(a,e):launch_combine<0>(a,e);
}

extern "C" lie_status lie_cuda_moe_router_guard(const lie_cuda_moe_args *a,lie_cuda_span guard,lie_error *e) {
    int device=-1;cudaError_t r=cudaGetDevice(&device);if (r!=cudaSuccess) return result(r,e);
    if (device!=a->launch.device) { if (e) std::snprintf(e->message,sizeof(e->message),"MoE belongs to another CUDA device");return LIE_WRONG_OWNER; }
    return dispatch_router<true>(a,(const unsigned*)guard.data,e);
}

extern "C" lie_status lie_cuda_moe_select_guard(const lie_cuda_moe_args *a,lie_cuda_span guard,lie_error *e) {
    return launch_select<true>(a,(const unsigned*)guard.data,e);
}
