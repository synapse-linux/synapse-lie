/* SPDX-License-Identifier: MIT */
#include "lie/qwen_routed.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    const uint32_t rows[] = {0,1,2,16,48,128,2047,2048,2049,4096,8192,UINT32_MAX};
    lie_qwen_routed_request good = {LIE_QWEN_ROUTED_Q2_SCALED_HALF,10,48,513,2560,640,false};
    assert(!lie_qwen_routed_fixed_surface_eligible(NULL,2048,true));
    size_t checks=0;
    for (unsigned j=0;j<sizeof(rows)/sizeof(rows[0]);++j) {
        for (unsigned phase=0;phase<2;++phase) {
            assert(lie_qwen_routed_fixed_surface_eligible(&good,rows[j],phase)!=0 ==
                   (phase!=0 && rows[j]==2048));
            for(unsigned defect=0;defect<9;++defect) {
                lie_qwen_routed_request bad=good;
                switch(defect) {
                case 0: bad.m=2559;break;
                case 1: bad.k=768;break;
                case 2: bad.tile_rows=16;break;
                case 3: bad.tile_rows=64;break;
                case 4: bad.tiles=0;break;
                case 5: bad.packed=true;break;
                case 6: bad.storage_type=8;break;
                case 7: bad.operation=LIE_QWEN_ROUTED_Q2;break;
                default: bad.operation=LIE_QWEN_ROUTED_Q2_SCALED;break;
                }
                assert(!lie_qwen_routed_fixed_surface_eligible(&bad,rows[j],phase));
                ++checks;
            }
        }
    }
    printf("Fixed Q2 ordinary2048-row selector: %zu shape/phase refusals; CPU only\n",checks);
    return 0;
}
