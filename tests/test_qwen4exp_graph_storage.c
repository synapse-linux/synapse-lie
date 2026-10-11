/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_graph_storage.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void *arena_alloc(uint64_t bytes) {
    size_t size=(size_t)((bytes+255u)&~UINT64_C(255));
    if(!size)size=256u;
    void *p=aligned_alloc(256u,size);assert(p);memset(p,0,size);return p;
}
int main(void) {
    const lie_cuda_qwen4exp_graph_init_sizes graph={
        .h_bytes=1000,.pss_bytes=100,.logits_bytes=500,
        .ple_words_host_bytes=300,.inverse_frequency_bytes=128,
        .tile_control_bytes=8,.status_words_bytes=404};
    lie_cuda_qwen4exp_graph_storage_layout layout={0};lie_error error={0};
    assert(lie_cuda_qwen4exp_graph_storage_layout_make(&graph,3000,300,
        &layout,&error)==LIE_OK);
    assert(layout.device_bytes==2708&&layout.pinned_bytes==300);
    const uint64_t offsets[]={0,1024,1280,1792,2048,2304};
    for(uint32_t i=0;i<LIE_QWEN4EXP_GRAPH_DEVICE_SPAN_COUNT;++i)
        assert(layout.device_offset[i]==offsets[i]);
    lie_cuda_qwen4exp_graph_storage_layout unchanged=layout;
    assert(lie_cuda_qwen4exp_graph_storage_layout_make(&graph,2707,300,
        &layout,&error)==LIE_RESOURCE_LIMIT);
    assert(memcmp(&layout,&unchanged,sizeof(layout))==0);

    void *device=arena_alloc(layout.device_bytes);void *host=malloc(512);assert(host);
    int stream=1;
    lie_cuda_qwen4exp_graph_init_options options={
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI,
        .struct_bytes=sizeof(options),.rows=8,.head_rows=1,.stream=&stream};
    assert(lie_cuda_qwen4exp_graph_storage_layout_bind(&layout,
        (lie_cuda_span){device,layout.device_bytes},
        (lie_cuda_span){host,512},&options,&error)==LIE_OK);
    assert(options.h.data==device&&options.h.bytes==1000);
    assert(options.pss.data==(uint8_t *)device+1024&&options.pss.bytes==100);
    assert(options.logits.data==(uint8_t *)device+1280&&options.logits.bytes==500);
    assert(options.inverse_frequency.data==(uint8_t *)device+1792&&
        options.inverse_frequency.bytes==128);
    assert(options.tile_control.data==(uint8_t *)device+2048&&
        options.tile_control.bytes==8);
    assert(options.status_words.data==(uint8_t *)device+2304&&
        options.status_words.bytes==404);
    assert(options.ple_words_host.data==host&&options.ple_words_host.bytes==300);

    lie_cuda_qwen4exp_graph_storage_layout corrupt=layout;
    corrupt.device_offset[LIE_QWEN4EXP_GRAPH_PSS]=512;
    lie_cuda_qwen4exp_graph_init_options empty={
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI,
        .struct_bytes=sizeof(empty),.rows=8,.head_rows=1,.stream=&stream};
    lie_cuda_qwen4exp_graph_init_options empty_before=empty;
    assert(lie_cuda_qwen4exp_graph_storage_layout_bind(&corrupt,
        (lie_cuda_span){device,layout.device_bytes},
        (lie_cuda_span){host,512},&empty,&error)==LIE_INVALID);
    assert(memcmp(&empty,&empty_before,sizeof(empty))==0);
    assert(lie_cuda_qwen4exp_graph_storage_layout_bind(&layout,
        (lie_cuda_span){device,layout.device_bytes},
        (lie_cuda_span){device,512},&empty,&error)==LIE_INVALID);
    assert(memcmp(&empty,&empty_before,sizeof(empty))==0);

    lie_cuda_qwen4exp_graph_init_sizes no_tile=graph;no_tile.tile_control_bytes=0;
    assert(lie_cuda_qwen4exp_graph_storage_layout_make(&no_tile,3000,300,
        &layout,&error)==LIE_OK);
    free(device);device=arena_alloc(layout.device_bytes);
    options=(lie_cuda_qwen4exp_graph_init_options){
        .abi_version=LIE_CUDA_QWEN4EXP_GRAPH_INIT_ABI,
        .struct_bytes=sizeof(options),.rows=8,.head_rows=1,.stream=&stream};
    assert(lie_cuda_qwen4exp_graph_storage_layout_bind(&layout,
        (lie_cuda_span){device,layout.device_bytes},
        (lie_cuda_span){host,512},&options,&error)==LIE_OK);
    assert(!options.tile_control.data&&!options.tile_control.bytes);
    free(device);free(host);return 0;
}
