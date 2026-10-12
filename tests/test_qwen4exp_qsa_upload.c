/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_state.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <stdint.h>
#include <string.h>

static uint8_t host_i[64],host_p[128],host_c[16];
static uint8_t dev_i[64],dev_p[128],dev_c[16];
static uint32_t calls,fail_call;
static struct {void *dst;const void *src;size_t bytes;cudaStream_t stream;} copies[3];

cudaError_t cudaPointerGetAttributes(struct cudaPointerAttributes *a,const void *p) {
    memset(a,0,sizeof(*a));
    uintptr_t x=(uintptr_t)p;
#if CUDART_VERSION >= 10000
    if((x>=(uintptr_t)host_i&&x<(uintptr_t)host_i+sizeof(host_i))||
       (x>=(uintptr_t)host_p&&x<(uintptr_t)host_p+sizeof(host_p))||
       (x>=(uintptr_t)host_c&&x<(uintptr_t)host_c+sizeof(host_c)))a->type=cudaMemoryTypeHost;
    else if((x>=(uintptr_t)dev_i&&x<(uintptr_t)dev_i+sizeof(dev_i))||
       (x>=(uintptr_t)dev_p&&x<(uintptr_t)dev_p+sizeof(dev_p))||
       (x>=(uintptr_t)dev_c&&x<(uintptr_t)dev_c+sizeof(dev_c)))a->type=cudaMemoryTypeDevice;
    else return cudaErrorInvalidValue;
#else
    if((x>=(uintptr_t)host_i&&x<(uintptr_t)host_i+sizeof(host_i))||
       (x>=(uintptr_t)host_p&&x<(uintptr_t)host_p+sizeof(host_p))||
       (x>=(uintptr_t)host_c&&x<(uintptr_t)host_c+sizeof(host_c)))a->memoryType=cudaMemoryTypeHost;
    else if((x>=(uintptr_t)dev_i&&x<(uintptr_t)dev_i+sizeof(dev_i))||
       (x>=(uintptr_t)dev_p&&x<(uintptr_t)dev_p+sizeof(dev_p))||
       (x>=(uintptr_t)dev_c&&x<(uintptr_t)dev_c+sizeof(dev_c)))a->memoryType=cudaMemoryTypeDevice;
    else return cudaErrorInvalidValue;
#endif
    return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *dst,const void *src,size_t bytes,
    enum cudaMemcpyKind kind,cudaStream_t stream) {
    assert(kind==cudaMemcpyHostToDevice&&calls<3u);
    copies[calls].dst=dst;copies[calls].src=src;
    copies[calls].bytes=bytes;copies[calls].stream=stream;
    ++calls;
    return calls==fail_call?cudaErrorUnknown:cudaSuccess;
}
const char *cudaGetErrorString(cudaError_t e) { (void)e;return "mock CUDA error"; }

int main(void) {
    lie_row_tables_info info={.streams=2,.layers=3,.pointer_fields=6,
        .i32_bytes=32,.i64_bytes=96};
    lie_row_tables_span hi={host_i,sizeof(host_i)},hp={host_p,sizeof(host_p)},
        hc={host_c,sizeof(host_c)};
    lie_cuda_span di={dev_i,sizeof(dev_i)},dp={dev_p,sizeof(dev_p)},
        dc={dev_c,sizeof(dev_c)};
    lie_error e={0};
    assert(lie_cuda_qwen4exp_qsa_cohort_upload(hi,hp,hc,di,dp,dc,&info,
        (void *)1,&e)==LIE_OK);
    assert(calls==3u);
    assert(copies[0].dst==dev_i&&copies[0].src==host_i&&copies[0].bytes==32u);
    assert(copies[1].dst==dev_p&&copies[1].src==host_p&&copies[1].bytes==96u);
    assert(copies[2].dst==dev_c&&copies[2].src==host_c&&copies[2].bytes==8u);
    assert(copies[0].stream==(cudaStream_t)1&&copies[2].stream==(cudaStream_t)1);
    calls=0;info.i64_bytes=sizeof(host_p)+1u;
    assert(lie_cuda_qwen4exp_qsa_cohort_upload(hi,hp,hc,di,dp,dc,&info,
        (void *)1,&e)==LIE_BUFFER_SMALL&&calls==0u);
    info.i64_bytes=96;
    fail_call=2;calls=0;
    assert(lie_cuda_qwen4exp_qsa_cohort_upload(hi,hp,hc,di,dp,dc,&info,
        (void *)1,&e)==LIE_BACKEND_FAILED&&calls==2u);
    fail_call=0;calls=0;
    lie_cuda_span aliased={host_i,sizeof(dev_i)};
    assert(lie_cuda_qwen4exp_qsa_cohort_upload(hi,hp,hc,aliased,dp,dc,&info,
        (void *)1,&e)==LIE_INVALID&&calls==0u);
    return 0;
}
