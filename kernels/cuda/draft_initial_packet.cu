/* SPDX-License-Identifier: MIT */
/* Exact typed packet concatenation for TensorFold17c73e18
 * Engine.sample_draft (world1). Reductions/top-k remain attributed operators. */
#include "cuda_draft_packet_internal.h"
#include <cuda_runtime.h>
#include <cstdio>
namespace {
struct Packet {uint32_t k,greedy;const uint32_t *values,*indices,*maximum,*column,*lse,*guard;uint32_t *out;};
__global__ void concat(Packet a) {
    if(*a.guard)return;
    uint64_t j=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x,n=a.greedy?3u:2*(uint64_t)a.k+1;
    if(j<n)a.out[j]=a.greedy?(j==0?a.maximum[0]:j==1?a.lse[0]:a.column[0]):
        j<a.k?a.values[j]:j==a.k?a.lse[0]:a.indices[j-a.k-1];
}
}
extern "C" lie_status lie_cuda_draft_initial_packet_launch(const lie_cuda_draft_packet_launch_args *a,lie_error *e) {
    const auto &z=a->layout;auto *base=(unsigned char *)a->arena.data;
    Packet packet={z.k,a->serial_greedy,(const uint32_t *)(base+z.values_offset),(const uint32_t *)(base+z.index_f32_offset),
        (const uint32_t *)(base+z.maximum_offset),(const uint32_t *)(base+z.column_f32_offset),(const uint32_t *)(base+z.lse_offset),
        (const uint32_t *)a->guard.data,(uint32_t *)(base+z.packet_offset)};
    concat<<<(unsigned)((z.packet_bytes/4+255)/256),256,0,(cudaStream_t)a->stream>>>(packet);
    cudaError_t r=cudaGetLastError();if(r==cudaSuccess)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(r));return LIE_BACKEND_FAILED;
}
