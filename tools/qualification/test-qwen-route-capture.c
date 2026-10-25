/* SPDX-License-Identifier: MIT */
#include "qwen-route-capture.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint32_t counts[512];
    int32_t map[6819];
    char data[LIE_ROUTE_CAPTURE_BYTES], small[16];
    lie_qwen_route_state state = {0};
    size_t tiles = 0;
    for (size_t i = 0; i < 512; ++i) counts[i] = 40;
    assert(lie_qwen_route_prepare(counts,512,2048,10,true,map,6819,&state,&tiles));
    assert(tiles == 1024 && state.pair_tiles == 0 && state.tail_tiles == 512);
    size_t bytes = lie_route_capture_format(data,sizeof(data),1,counts,map,tiles,&state);
    assert(bytes && bytes < sizeof(data) && data[bytes-1] == '\n');
    assert(strstr(data,"\"performance_valid\":false") && strstr(data,"\"sequence\":1"));
    assert(!lie_route_capture_format(NULL,sizeof(data),1,counts,map,tiles,&state));
    assert(!lie_route_capture_format(data,0,1,counts,map,tiles,&state));
    assert(!lie_route_capture_format(small,sizeof(small),1,counts,map,tiles,&state));
    assert(!lie_route_capture_format(data,sizeof(data),0,counts,map,tiles,&state));
    assert(!lie_route_capture_format(data,sizeof(data),49,counts,map,tiles,&state));
    assert(!lie_route_capture_format(data,sizeof(data),1,NULL,map,tiles,&state));
    assert(!lie_route_capture_format(data,sizeof(data),1,counts,NULL,tiles,&state));
    assert(!lie_route_capture_format(data,sizeof(data),1,counts,map,tiles,NULL));
    assert(!lie_route_capture_format(data,sizeof(data),1,counts,map,6820,&state));
    state.mixed=false;
    assert(!lie_route_capture_format(data,sizeof(data),1,counts,map,tiles,&state));
    state.mixed=true; counts[0]=2049;
    assert(!lie_route_capture_format(data,sizeof(data),1,counts,map,tiles,&state));
    counts[0]=39;
    assert(!lie_route_capture_format(data,sizeof(data),1,counts,map,tiles,&state));
    /* Mixed wide spans and tails with expert-local offsets, including empty
     * experts. Exercise the same bounded serializer with the real encoder. */
    memset(counts,0,sizeof(counts));
    for (size_t i = 0; i < 160; ++i) counts[i]=128;
    assert(lie_qwen_route_prepare(counts,512,2048,10,true,map,6819,&state,&tiles));
    assert(state.pair_tiles == 160 && !state.tail_tiles);
    assert(lie_route_capture_format(data,sizeof(data),48,counts,map,tiles,&state));
    puts("C17 route capture bounds and original encoder: PASS");
    return 0;
}
