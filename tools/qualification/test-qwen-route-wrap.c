/* SPDX-License-Identifier: MIT */
#include "qwen-route-capture.h"
#include <assert.h>
#include <string.h>

bool __real_lie_qwen_route_prepare(const uint32_t *, uint32_t, uint32_t,
    uint32_t, bool, int32_t *, size_t, lie_qwen_route_state *, size_t *);

int main(int argc, char **argv) {
    (void)argv;
    uint32_t counts[512];
    int32_t original[6819], captured[6819];
    lie_qwen_route_state a={0}, b={0};
    size_t na=0,nb=0;
    for (size_t i=0;i<512;++i) counts[i]=40;
    /* Original refusal must remain a refusal, without emitting an event. */
    counts[0]=2049;
    assert(!lie_qwen_route_prepare(counts,512,2048,10,true,captured,6819,&b,&nb));
    counts[0]=40;
    /* Decode/nonmatching calls remain observationally unwrapped. */
    uint32_t single=1;
    assert(lie_qwen_route_prepare(&single,1,1,1,false,captured,6819,&b,&nb));
    assert(__real_lie_qwen_route_prepare(counts,512,2048,10,true,original,6819,&a,&na));
    for (size_t i=0;i<48;++i) {
        assert(lie_qwen_route_prepare(counts,512,2048,10,true,captured,6819,&b,&nb));
        assert(na==nb && !memcmp(original,captured,na*sizeof(*original)));
        assert(a.max_rows==b.max_rows && a.down_tiles==b.down_tiles &&
            a.tiles64==b.tiles64 && a.pair_offset==b.pair_offset &&
            a.pair_tiles==b.pair_tiles && a.pair_rows==b.pair_rows &&
            a.tail_tiles==b.tail_tiles && a.tile_rows==b.tile_rows &&
            a.tile_cols==b.tile_cols && a.mixed==b.mixed);
    }
    if (argc>1)
        assert(!lie_qwen_route_prepare(counts,512,2048,10,true,captured,6819,&b,&nb));
    return 0;
}
