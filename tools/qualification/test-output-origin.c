/* SPDX-License-Identifier: MIT */
#include "output-origin.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    unsigned accepted=0, refused=0;
    const size_t element[] = {1, 2, 4, 34};
    const size_t spans[] = {1024, 4096, 16712238, 25165856, 20971648};
    for (unsigned phase=0; phase<256; ++phase)
        for (unsigned t=0; t<4; ++t)
            for (unsigned n=0; n<5; ++n) {
                const uintptr_t base=0x1000000u+phase;
                const size_t prefix=16*element[t], span=spans[n];
                lie_output_origin view;
                assert(lie_output_origin_plan(base,span,prefix,&view));
                assert(view.bias<256 && view.start==base+view.bias);
                assert(view.payload==view.start+prefix && !(view.payload&255));
                assert(view.end==view.start+span && view.end<=base+view.allocation_bytes);
                assert(view.allocation_bytes==span+255 && view.start>=base);
                assert(view.start-prefix+prefix==view.start);
                ++accepted;
            }
    lie_output_origin view={1,2,3,4,5}, saved=view;
    const size_t bad[][3]={{0,1,0},{1,0,0},{1,1,2},{1,SIZE_MAX,0},
        {UINTPTR_MAX,1,0},{UINTPTR_MAX-254,1,0},{1,SIZE_MAX-255,0}};
    for (unsigned n=0;n<sizeof(bad)/sizeof(bad[0]);++n) {
        assert(!lie_output_origin_plan(bad[n][0],bad[n][1],bad[n][2],&view));
        assert(!memcmp(&view,&saved,sizeof(view)));++refused;
    }
    assert(!lie_output_origin_plan(4096,1024,16,NULL));++refused;
    /* Actual three timed storage types, including byte-backed Q8 storage. */
    for(unsigned t=1;t<4;++t) {
        assert(lie_output_origin_plan(4096,1u<<26,16*element[t],&view));
        assert(view.payload%256==0 && view.bias==(256-16*element[t]%256)%256);
    }
    printf("Allocation view PASS: %u valid, %u sticky refusals; CPU only\n",accepted,refused);
}
