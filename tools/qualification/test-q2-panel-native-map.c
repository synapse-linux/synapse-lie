/* SPDX-License-Identifier: MIT */
/* Synthetic encoded bytes only; no CPU forward, model or device access. */
#include "q2-panel-native-map.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t word(const unsigned char *p) {
    uint32_t value;memcpy(&value,p,sizeof value);return value;
}
static size_t reference_byte(size_t source) {
    const size_t row=source/252, sb=(source%252)/84, part=source%84;
    const size_t base=(row/128)*32256+sb*10752;
    if(part<16)return base+8192+(row%128)*16+part;
    if(part>=80)return base+10240+(row%128)*4+part-80;
    return base+((part-16)/16)*2048+(row%128)*16+(part-16)%16;
}
int main(void) {
    const size_t bytes=2*LIE_Q2_PANEL_EXPERT_BYTES;
    uint32_t *source=malloc(bytes),*panel=malloc(bytes);
    assert(source&&panel);
    size_t coordinates=0,field_reads=0;
    for(unsigned bank=0;bank<3;++bank) {
        for(size_t i=0;i<bytes/4;++i)source[i]=(uint32_t)i*UINT32_C(0x9e3779b9)^
            (bank*UINT32_C(0xdeadbeef));
        for(size_t i=0;i<bytes/4;++i)panel[lie_q2_weight_panel_word(i)]=source[i];
        const unsigned char *old=(const unsigned char *)source,*packed=(const unsigned char *)panel;
        for(unsigned expert=0;expert<2;++expert)for(unsigned row=0;row<2560;++row)
            for(unsigned sb=0;sb<3;++sb)for(unsigned iqs=0;iqs<16;++iqs) {
                lie_q2_panel_native_offsets at;
                assert(lie_q2_panel_native_offsets_make(2,expert,row,sb,iqs,&at));
                const size_t native=((size_t)expert*2560+row)*252+sb*84;
                const unsigned scale=iqs-iqs%8+(iqs%8)/4;
                assert(word(packed+at.code)==word(old+native+16+4*iqs));
                assert(word(packed+at.dm)==word(old+native+80));
                for(unsigned i=0;i<4;++i)
                    assert(packed[at.scales+scale+2*i]==old[native+scale+2*i]);
                ++coordinates;field_reads+=6;
            }
        /* Wrong source words and swapped affine fields must be observable. */
        lie_q2_panel_native_offsets at;
        assert(lie_q2_panel_native_offsets_make(2,1,128,2,15,&at));
        const size_t native=((size_t)2560+128)*252+2*84;
        assert(word(packed+at.code+16)!=word(old+native+16+4*15));
        assert(word(packed+at.scales)!=word(old+native+80));
    }
    const unsigned rows[]={0,1,126,127,128,129,2558,2559};
    size_t boundaries=0;
    for(unsigned expert=0;expert<512;++expert)
        for(unsigned r=0;r<sizeof rows/sizeof *rows;++r)
            for(unsigned sb=0;sb<3;++sb)for(unsigned iqs=0;iqs<16;++iqs) {
                lie_q2_panel_native_offsets at;
                assert(lie_q2_panel_native_offsets_make(512,expert,rows[r],sb,iqs,&at));
                const size_t native=((size_t)expert*2560+rows[r])*252+sb*84;
                assert(at.code==reference_byte(native+16+4*iqs));
                assert(at.scales==reference_byte(native));
                assert(at.dm==reference_byte(native+80));++boundaries;
            }
    lie_q2_panel_native_offsets out={123,456,789},saved=out;
#define REFUSE(e,x,r,s,q) do {assert(!lie_q2_panel_native_offsets_make(e,x,r,s,q,&out)); \
    assert(!memcmp(&out,&saved,sizeof out));}while(0)
    REFUSE(0,0,0,0,0);REFUSE(513,0,0,0,0);REFUSE(1,1,0,0,0);
    REFUSE(512,512,0,0,0);REFUSE(512,0,2560,0,0);REFUSE(512,0,0,3,0);
    REFUSE(512,0,0,0,16);REFUSE(UINT_MAX,UINT_MAX,UINT_MAX,UINT_MAX,UINT_MAX);
    assert(!lie_q2_panel_native_offsets_make(1,0,0,0,0,NULL));
#undef REFUSE
    free(source);free(panel);
    printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"model_inference\":false,"
        "\"synthetic_banks\":3,\"native_coordinates\":%zu,\"original_field_reads\":%zu,"
        "\"all_512_expert_boundary_coordinates\":%zu,\"all_three_physical_K_blocks\":true,"
        "\"numeric_reduction_tested\":false}\n",coordinates,field_reads,boundaries);
}
