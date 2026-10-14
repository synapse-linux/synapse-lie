/* SPDX-License-Identifier: MIT */
/* Real C owner/probe, deterministic fake runtime/system bytes; no model. */
#include "lie/cuda_memory_live.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define GIB UINT64_C(1073741824)
static char trace[256];static size_t used;
static unsigned streams,allocations,drains,events,fail_mem,fail_property,fail_host;
static int device,integrated;static uint32_t host_known;
static uint64_t free_bytes,total_bytes,host_total,host_available;
static void call(char c) { assert(used<sizeof(trace)-1);trace[used++]=c;trace[used]=0; }
static void reset_trace(void) { used=0;trace[0]=0; }
cudaError_t cudaGetDevice(int *out) { call('D');*out=device;return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t code) { (void)code;return "Injected memory query failure"; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) { (void)mode;return cudaSuccess; }
cudaError_t cudaEventSynchronize(cudaEvent_t event) { (void)event;return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) { assert(out && flags==cudaEventDisableTiming);*out=(cudaEvent_t)(uintptr_t)0x2000;++events;return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) { assert(event==(cudaEvent_t)(uintptr_t)0x2000 && stream==(cudaStream_t)(uintptr_t)0x1000);return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t event) { assert(event==(cudaEvent_t)(uintptr_t)0x2000);return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t event) { assert(event==(cudaEvent_t)(uintptr_t)0x2000 && events);--events;return cudaSuccess; }
cudaError_t cudaMemGetInfo(size_t *free_out,size_t *total) { call('M');if(fail_mem)return cudaErrorUnknown;*free_out=(size_t)free_bytes;*total=(size_t)total_bytes;return cudaSuccess; }
cudaError_t cudaDeviceGetAttribute(int *out,int attr,int index) { call('I');assert(attr==cudaDevAttrIntegrated && index==0);if(fail_property)return cudaErrorUnknown;*out=integrated;return cudaSuccess; }
lie_status __wrap_lie_memory_live_read_host(uint64_t *total,uint64_t *available,uint32_t *known,lie_error *e) {
    (void)e;call('H');if(fail_host)return LIE_RESOURCE_LIMIT;*total=host_total;*available=host_available;*known=host_known;return LIE_OK;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *out,unsigned flags) { assert(flags==cudaStreamNonBlocking);*out=(cudaStream_t)(uintptr_t)0x1000;++streams;return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t stream) { assert(stream==(cudaStream_t)(uintptr_t)0x1000);++drains;return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t stream) { assert(stream==(cudaStream_t)(uintptr_t)0x1000 && streams==1);--streams;return cudaSuccess; }
cudaError_t cudaMalloc(void **out,size_t bytes) { *out=aligned_alloc(256,(bytes+255)&~(size_t)255);assert(*out);++allocations;return cudaSuccess; }
cudaError_t cudaFree(void *p) { assert(p && allocations);free(p);--allocations;return cudaSuccess; }
static lie_memory_live_options options;
static void *other(void *p) {
    lie_memory_live_result r={17,19,23,29,31},saved=r;assert(lie_cuda_memory_live_snapshot(p,&options,&r,NULL)==LIE_WRONG_OWNER && !memcmp(&r,&saved,sizeof(r)));return NULL;
}
int main(void) {
    lie_error error;assert(lie_memory_live_options_parse(NULL,&options,&error)==LIE_OK);
    free_bytes=GIB;total_bytes=128*GIB;host_known=integrated=1;host_total=128*GIB;host_available=100*GIB;
    lie_cuda_memory_options o={1,sizeof(o),{1,sizeof(lie_cache_pool_options),16,16,32*GIB},UINT64_MAX};uint64_t metadata;
    assert(lie_cuda_memory_plan(&o,&metadata,&error)==LIE_OK);o.metadata_budget_bytes=metadata;lie_cuda_memory *m=NULL;
    assert(lie_cuda_memory_create(&o,&m,&error)==LIE_OK);void *loan=NULL;
    assert(lie_cuda_memory_allocate(m,4096,&loan,&error)==LIE_OK);
    lie_cuda_memory_status before,after;assert(lie_cuda_memory_snapshot(m,&before,&error)==LIE_OK);
    reset_trace();lie_memory_live_result r={0};assert(lie_cuda_memory_live_snapshot(m,&options,&r,&error)==LIE_OK && !strcmp(trace,"DMHI"));
    assert(r.uses_host && r.available_bytes==host_available-host_total/10 && r.live_bytes==r.available_bytes+before.pool.reserved_bytes-before.pool.allocated_bytes);
    assert(!drains && !events);assert(lie_cuda_memory_snapshot(m,&after,&error)==LIE_OK && !memcmp(&before,&after,sizeof(before)));
    assert(lie_cuda_memory_retire(m,(lie_cache_buffer){loan,4096},&error)==LIE_OK);
    reset_trace();lie_memory_live_result idle;assert(lie_cuda_memory_live_snapshot(m,&options,&idle,&error)==LIE_OK && idle.live_bytes==r.live_bytes+4096 && !strcmp(trace,"DMHI"));
    lie_memory_live_result saved=idle;fail_mem=1;reset_trace();assert(lie_cuda_memory_live_snapshot(m,&options,&idle,&error)==LIE_BACKEND_FAILED && !strcmp(trace,"DM") && !memcmp(&idle,&saved,sizeof(idle)));fail_mem=0;
    fail_host=1;reset_trace();assert(lie_cuda_memory_live_snapshot(m,&options,&idle,&error)==LIE_RESOURCE_LIMIT && !strcmp(trace,"DMH") && !memcmp(&idle,&saved,sizeof(idle)));fail_host=0;
    fail_property=1;reset_trace();assert(lie_cuda_memory_live_snapshot(m,&options,&idle,&error)==LIE_OK && !idle.uses_host && !idle.available_bytes && !strcmp(trace,"DMHI"));fail_property=0;
    host_known=0;reset_trace();assert(lie_cuda_memory_live_snapshot(m,&options,&idle,&error)==LIE_OK && !strcmp(trace,"DMH") && !idle.uses_host);
    host_known=1;integrated=0;reset_trace();assert(lie_cuda_memory_available(&options,&idle,&error)==LIE_OK && !strcmp(trace,"MHI") && !idle.live_bytes);
    assert(lie_memory_live_options_parse("129",&options,&error)==LIE_OK);saved=idle;reset_trace();
    assert(lie_cuda_memory_live_snapshot(m,&options,&idle,&error)==LIE_INVALID && !strcmp(trace,"DM") && !memcmp(&idle,&saved,sizeof(idle)));
    assert(lie_memory_live_options_parse(NULL,&options,&error)==LIE_OK);pthread_t thread;reset_trace();
    assert(!pthread_create(&thread,NULL,other,m) && !pthread_join(thread,NULL) && !used);
    device=1;reset_trace();assert(lie_cuda_memory_live_snapshot(m,&options,&idle,&error)==LIE_WRONG_OWNER && !strcmp(trace,"D") && !memcmp(&idle,&saved,sizeof(idle)));device=0;
    assert(lie_cuda_memory_snapshot(m,&after,&error)==LIE_OK && !after.failed && !after.pool.allocated_bytes && !after.pins);
    assert(lie_cuda_memory_close(&m,&error)==LIE_OK && !m && !streams && !allocations && drains==1 && !events);
    puts("CUDA live observation original query order, owned rounded/idle global pool bytes, integrated/fallback, faults without poison/waits, thread/device refusal PASS (HOST STUB ONLY)");return 0;
}
