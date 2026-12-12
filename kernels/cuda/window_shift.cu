// SPDX-License-Identifier: MIT AND Apache-2.0
// Complete _shift_windows copy/select/block-barrier/store translation from
// TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788:
// src/tensorfold/families/qwen4_exp/cuda/forward.py. License/NOTICE retained in
// third_party/tensorfold-v061-path/{LICENSE,NOTICE}. C ABI wrappers are MIT.
// Original BLOCK=256, num_warps=4, TP=next_power_of_2(T); no numerical rounding.
#include "lie/cuda_window_shift.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
namespace lie_original_window_shift {
template<unsigned TP,bool GUARDED,bool PAIRED>
__global__ void __launch_bounds__(128) shift(const uint16_t *new_rows,const uint64_t *table,
    const int32_t *counts,const int32_t *starts,unsigned layers,unsigned streams,unsigned channels,
    unsigned taps,unsigned row_stride,uint64_t layer_stride,const unsigned *guard,const uint64_t *destination) {
    if constexpr(GUARDED){if(*guard)return;}
    const unsigned li=blockIdx.x,cb=blockIdx.y,si=blockIdx.z,t=threadIdx.x;
    (void)layers;
    const uint64_t slot=(uint64_t)li*streams+si;
    const auto *old=reinterpret_cast<const uint16_t *>(table[slot]);
    auto *next=reinterpret_cast<uint16_t *>(PAIRED?destination[slot]:table[slot]);
    const int32_t keep=counts[si],at=starts[si];
    uint16_t values[2][TP]={{0}};
#pragma unroll
    for(unsigned part=0;part<2;++part) {
        const unsigned ch=cb*256u+t+part*128u;
#pragma unroll
        for(unsigned j=0;j<TP;++j)if(j<taps) {
            const int32_t src=keep+(int32_t)j;
            values[part][j]=src<(int32_t)taps?old[(uint64_t)src*channels+ch]:
                new_rows[(uint64_t)li*layer_stride+((uint64_t)at+src-taps)*row_stride+ch];
        }
    }
    // Original tl.debug_barrier(): every old/new load finishes before any
    // in-place write. Parallel stores before other rows load can corrupt taps.
    if constexpr(!PAIRED)__syncthreads();
#pragma unroll
    for(unsigned part=0;part<2;++part) {
        const unsigned ch=cb*256u+t+part*128u;
#pragma unroll
        for(unsigned j=0;j<TP;++j)if(j<taps)next[(uint64_t)j*channels+ch]=values[part][j];
    }
}
static lie_status error(lie_error *e,lie_status s,const char *m) {
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",m);return s;
}
template<unsigned TP,bool GUARDED,bool PAIRED>
static void launch(const lie_cuda_window_shift_args *a,lie_cuda_span guard,lie_cuda_span destination,dim3 grid) {
    shift<TP,GUARDED,PAIRED><<<grid,128,0,(cudaStream_t)a->stream>>>(
        (const uint16_t *)a->buffers[LIE_WINDOW_SHIFT_NEW].data,(const uint64_t *)a->buffers[LIE_WINDOW_SHIFT_TABLE].data,
        (const int32_t *)a->buffers[LIE_WINDOW_SHIFT_COUNTS].data,(const int32_t *)a->buffers[LIE_WINDOW_SHIFT_STARTS].data,
        a->layers,a->streams,a->channels,a->taps,a->row_stride,a->layer_stride,
        (const unsigned *)guard.data,(const uint64_t *)destination.data);
}
/* The serial reference passes keep and the original contiguous strides by
 * value. Preserve the same complete load/barrier/store algorithm in one
 * all-layer launch, without introducing MultiDecoder pointer/count tables. */
template<unsigned TP,bool GUARDED>
__global__ void __launch_bounds__(128) serial_shift(uint16_t *old,const uint16_t *new_rows,
    unsigned keep,unsigned channels,unsigned taps,unsigned row_stride,uint64_t layer_stride,const unsigned *guard) {
    if constexpr(GUARDED){if(*guard)return;}
    const unsigned li=blockIdx.x,cb=blockIdx.y,t=threadIdx.x;
    old+=(uint64_t)li*taps*channels;
    uint16_t values[2][TP]={{0}};
#pragma unroll
    for(unsigned part=0;part<2;++part) {
        const unsigned ch=cb*256u+t+part*128u;
#pragma unroll
        for(unsigned j=0;j<TP;++j)if(j<taps) {
            const unsigned src=keep+j;
            values[part][j]=src<taps?old[(uint64_t)src*channels+ch]:
                new_rows[(uint64_t)li*layer_stride+(uint64_t)(src-taps)*row_stride+ch];
        }
    }
    __syncthreads();
#pragma unroll
    for(unsigned part=0;part<2;++part) {
        const unsigned ch=cb*256u+t+part*128u;
#pragma unroll
        for(unsigned j=0;j<TP;++j)if(j<taps)old[(uint64_t)j*channels+ch]=values[part][j];
    }
}
template<unsigned TP,bool GUARDED>
static void serial_launch(const lie_cuda_window_shift_serial_args *a,lie_cuda_span guard,dim3 grid) {
    serial_shift<TP,GUARDED><<<grid,128,0,(cudaStream_t)a->stream>>>((uint16_t *)a->old.data,
        (const uint16_t *)a->new_rows.data,a->keep,a->channels,a->taps,a->row_stride,a->layer_stride,(const unsigned *)guard.data);
}
template<bool GUARDED>
static lie_status serial_enqueue(const lie_cuda_window_shift_serial_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_window_shift_sizes s;lie_status r=lie_cuda_window_shift_serial_validate(a,&s,e);if(r!=LIE_OK)return r;
    if constexpr(GUARDED){r=lie_cuda_window_shift_serial_guard_validate(a,guard,e);if(r!=LIE_OK)return r;}
    int device;cudaError_t code=cudaGetDevice(&device);
    if(code!=cudaSuccess)return error(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(device!=a->launch.device)return error(e,LIE_WRONG_OWNER,"Serial window-shift launch belongs to another device");
    dim3 grid(s.grid_x,s.grid_y,1);
    switch(s.padded_taps) {
    case 1:serial_launch<1,GUARDED>(a,guard,grid);break;
    case 2:serial_launch<2,GUARDED>(a,guard,grid);break;
    case 4:serial_launch<4,GUARDED>(a,guard,grid);break;
    case 8:serial_launch<8,GUARDED>(a,guard,grid);break;
    case 16:serial_launch<16,GUARDED>(a,guard,grid);break;
    case 32:serial_launch<32,GUARDED>(a,guard,grid);break;
    default:return error(e,LIE_INVALID,"Invalid original serial padded window tap count");
    }
    code=cudaGetLastError();return code==cudaSuccess?LIE_OK:error(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
template<bool GUARDED,bool PAIRED=false>
static lie_status enqueue(const lie_cuda_window_shift_args *a,lie_cuda_span guard,lie_error *e,
    lie_cuda_span destination={},lie_cuda_span windows={}) {
    lie_cuda_window_shift_sizes s;
    lie_status r=PAIRED?lie_cuda_window_shift_paired_validate(a,destination,windows,&s,e):
        lie_cuda_window_shift_validate(a,&s,e);
    if(r!=LIE_OK)return r;
    if constexpr(GUARDED){r=lie_cuda_window_shift_guard_validate(a,guard,e);if(r!=LIE_OK)return r;}
    int device;cudaError_t code=cudaGetDevice(&device);
    if(code!=cudaSuccess)return error(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(device!=a->launch.device)return error(e,LIE_WRONG_OWNER,"Window-shift launch belongs to another device");
    dim3 grid(s.grid_x,s.grid_y,s.grid_z);
    switch(s.padded_taps) {
    case 1:launch<1,GUARDED,PAIRED>(a,guard,destination,grid);break;
    case 2:launch<2,GUARDED,PAIRED>(a,guard,destination,grid);break;
    case 4:launch<4,GUARDED,PAIRED>(a,guard,destination,grid);break;
    case 8:launch<8,GUARDED,PAIRED>(a,guard,destination,grid);break;
    case 16:launch<16,GUARDED,PAIRED>(a,guard,destination,grid);break;
    case 32:launch<32,GUARDED,PAIRED>(a,guard,destination,grid);break;
    default:return error(e,LIE_INVALID,"Invalid original padded window tap count");
    }
    code=cudaGetLastError();return code==cudaSuccess?LIE_OK:error(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
}
extern "C" lie_status lie_cuda_window_shift_paired_enqueue(const lie_cuda_window_shift_args *a,
    lie_cuda_span destination_table,lie_cuda_span destination_loans,lie_error *e) {
    return lie_original_window_shift::enqueue<false,true>(a,{},e,destination_table,destination_loans);
}
extern "C" lie_status lie_cuda_window_shift_prepare(lie_cuda_window_shift_launch *out,lie_error *e) {
    using namespace lie_original_window_shift;
    if(!out)return error(e,LIE_INVALID,"Missing prepared window-shift launch");
    int device;cudaError_t code=cudaGetDevice(&device);if(code!=cudaSuccess)return error(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    cudaDeviceProp p{};code=cudaGetDeviceProperties(&p,device);if(code!=cudaSuccess)return error(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
    if(p.maxThreadsPerBlock<128)return error(e,LIE_UNSUPPORTED,"Window-shift device has fewer than four warps per block");
    *out={1,sizeof(*out),device,(uint32_t)p.maxGridSize[0],(uint32_t)p.maxGridSize[1],(uint32_t)p.maxGridSize[2],(uint32_t)p.maxThreadsPerBlock};
    return LIE_OK;
}
extern "C" lie_status lie_cuda_window_shift_enqueue(const lie_cuda_window_shift_args *a,lie_error *e) {
    return lie_original_window_shift::enqueue<false>(a,{},e);
}
extern "C" lie_status lie_cuda_window_shift_guard_enqueue(const lie_cuda_window_shift_args *a,lie_cuda_span guard,lie_error *e) {
    return lie_original_window_shift::enqueue<true>(a,guard,e);
}
extern "C" lie_status lie_cuda_window_shift_serial_enqueue(const lie_cuda_window_shift_serial_args *a,lie_error *e) {
    return lie_original_window_shift::serial_enqueue<false>(a,{},e);
}
extern "C" lie_status lie_cuda_window_shift_serial_guard_enqueue(const lie_cuda_window_shift_serial_args *a,lie_cuda_span guard,lie_error *e) {
    return lie_original_window_shift::serial_enqueue<true>(a,guard,e);
}
