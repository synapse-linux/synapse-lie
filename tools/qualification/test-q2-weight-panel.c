/* SPDX-License-Identifier: MIT */
#include "q2-weight-panel-map.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Independent byte-coordinate transpose, not the implementation's word map. */
static size_t reference(size_t byte) {
    size_t row=byte/252, sb=(byte%252)/84, part=byte%84;
    size_t base=(row/128)*32256+sb*10752;
    if(part<16)return base+8192+(row%128)*16+part;
    if(part>=80)return base+10240+(row%128)*4+part-80;
    part-=16;
    return base+(part/16)*2048+(row%128)*16+part%16;
}
int main(void) {
    const size_t bytes=2*LIE_Q2_PANEL_EXPERT_BYTES,words=bytes/4;
    uint32_t *src=malloc(bytes),*panel=malloc(bytes);
    unsigned char *seen=calloc(bytes,1);
    assert(src&&panel&&seen);
    size_t checks=0,fetches=0;
    for(size_t i=0;i<words;++i) {
        size_t out=lie_q2_weight_panel_word(i);assert(out<words);
        for(unsigned j=0;j<4;++j) {
            size_t ref=reference(4*i+j);assert(ref==out*4+j&&!seen[ref]);
            seen[ref]=1;++checks;
        }
    }
    for(size_t i=0;i<bytes;++i)assert(seen[i]);
    for(unsigned bank=0;bank<3;++bank) {
        for(size_t i=0;i<words;++i)src[i]=((uint32_t)i*0x9e3779b9u)^(bank*0xdeadbeefu);
        memset(panel,0xa5,bytes);
        for(size_t i=0;i<words;++i)panel[lie_q2_weight_panel_word(i)]=src[i];
        for(size_t i=0;i<bytes;++i)
            assert(((unsigned char*)panel)[reference(i)]==((unsigned char*)src)[i]);
        for(unsigned row=0;row<2*2560;++row)for(unsigned kb=0;kb<20;++kb) {
            size_t native=(size_t)row*252+(kb/8)*84;
            for(unsigned half=0;half<2;++half) {
                size_t old=native+16+((kb%8)/4)*32+half*16;
                size_t at=lie_q2_weight_panel_code(row,kb,half);
                assert(at+16<=bytes&&!memcmp((char*)panel+at,(char*)src+old,16));++fetches;
            }
            size_t at=lie_q2_weight_panel_scale(row,kb);
            assert(!memcmp((char*)panel+at,(char*)src+native+2*(kb%8),2));++fetches;
            at=lie_q2_weight_panel_dm(row,kb);
            assert(!memcmp((char*)panel+at,(char*)src+native+80,4));++fetches;
        }
    }
    size_t extent=0;assert(lie_q2_weight_panel_extent(512,&extent)&&extent==330301440);
    assert(!lie_q2_weight_panel_extent(0,&extent)&&!lie_q2_weight_panel_extent(513,&extent));
    assert(!lie_q2_weight_panel_extent(1,NULL));
    assert(lie_q2_weight_panel_pack_valid(src,bytes,panel,bytes,2));
    assert(!lie_q2_weight_panel_pack_valid(src,bytes,src,bytes,2));
    assert(!lie_q2_weight_panel_pack_valid(src,bytes,(char*)src+4,bytes,2));
    assert(!lie_q2_weight_panel_pack_valid(src,bytes-1,panel,bytes,2));
    assert(!lie_q2_weight_panel_pack_valid(src,bytes,panel,bytes-1,2));
    assert(!lie_q2_weight_panel_pack_valid(NULL,bytes,panel,bytes,2));
    assert(!lie_q2_weight_panel_pack_valid(src,bytes,(char*)panel+1,bytes,2));
    assert(!lie_q2_weight_panel_pack_valid((void*)(UINTPTR_MAX-3),bytes,panel,bytes,2));
    for(unsigned expert=0;expert<512;++expert) {
        size_t at=(size_t)expert*645120/4;
        assert(lie_q2_weight_panel_word(at)==at+2048);
        assert(lie_q2_weight_panel_word(at+161279)<at+161280);
    }
    free(src);free(panel);free(seen);
    printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"bijective_bytes\":%zu,\"independent_fetch_checks\":%zu,\"synthetic_banks\":3,\"all512expert_boundaries\":true}\n",checks,fetches);
}
