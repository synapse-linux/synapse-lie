/* SPDX-License-Identifier: MIT */
#include "iq2-real-route-fixture.h"
#include "iq2-real-route-data.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    lie_iq2_real_fixture f,saved;
    for (uint32_t ordinal=1;ordinal<=48;++ordinal) {
        for (uint32_t mode=0;mode<=1;++mode) {
            assert(lie_iq2_real_fixture_make(lie_real_counts[ordinal-1],ordinal,mode,&f));
            assert(f.map_tiles==lie_real_maps[ordinal-1].size &&
                !memcmp(f.map,lie_real_maps[ordinal-1].data,f.map_tiles*sizeof(*f.map)));
            uint32_t inputs[2048]={0},outputs[20480]={0};
            for (uint32_t e=0;e<512;++e) {
                bool seen[2048]={0};
                uint32_t live=0;
                for (int32_t row=f.bounds[e];row<f.bounds[e+1];++row) {
                    int32_t src=f.rows_in[row],dst=f.rows_out[row];
                    if (dst<0) { assert(src==-1);continue; }
                    assert(src>=0 && src<2048 && dst<20480 && !seen[src]);
                    seen[src]=true;++live;++inputs[src];++outputs[dst];
                    assert(f.expert_for_slot[dst]==e && f.input_for_slot[dst]==src);
                }
                assert(live==lie_real_counts[ordinal-1][e]);
            }
            for (size_t i=0;i<2048;++i) assert(inputs[i]==10);
            for (size_t i=0;i<20480;++i) assert(outputs[i]==1);
        }
    }
    saved=f;
    assert(!lie_iq2_real_fixture_make(NULL,1,0,&f));
    assert(!lie_iq2_real_fixture_make(lie_real_counts[0],0,0,&f));
    assert(!lie_iq2_real_fixture_make(lie_real_counts[0],49,0,&f));
    assert(!lie_iq2_real_fixture_make(lie_real_counts[0],1,2,&f));
    assert(!lie_iq2_real_fixture_make(lie_real_counts[0],1,0,NULL));
    uint32_t invalid[512]={0};
    assert(!lie_iq2_real_fixture_make(invalid,1,0,&f));
    memcpy(invalid,lie_real_counts[0],sizeof(invalid));invalid[0]=2049;
    assert(!lie_iq2_real_fixture_make(invalid,1,0,&f));
    assert(!memcmp(&saved,&f,sizeof(f)));
    puts("48real maps/two synthetic valid gather modes/original C17 encoder: PASS");
    return 0;
}
