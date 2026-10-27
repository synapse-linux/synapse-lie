/* SPDX-License-Identifier: MIT */
/* Coordinate/bit-layout proof only, not floating-point GPU qualification. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "../kernels/hip/qwen_flash/q2_palette_stage_map.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static void values(unsigned row,unsigned group,unsigned basis,uint16_t p[4]) {
    for(unsigned code=0;code<4;++code)
        p[code]=(uint16_t)((row*197u+group*8191u+code*2179u)^(1u<<basis));
}

static bool check(unsigned mutant,uint64_t *comparisons) {
    for(unsigned basis=0;basis<16;++basis) {
        uint32_t slots[512][2];unsigned writers[512]={0},readers[512]={0};
        for(unsigned tid=0;tid<256;++tid)for(unsigned part=0;part<2;++part) {
            unsigned slot=lie_q2_palette_producer_slot(tid,part);
            if(mutant==1)slot^=1u;
            assert(slot<512);++writers[slot];
            uint16_t p[4];values(tid/2,2*(tid%2)+part,basis,p);
            slots[slot][0]=p[0]|((uint32_t)p[1]<<16);
            slots[slot][1]=p[2]|((uint32_t)p[3]<<16);
        }
        for(unsigned i=0;i<512;++i)assert(writers[i]==1);
        for(unsigned wave=0;wave<8;++wave)for(unsigned lane=0;lane<32;++lane)
        for(unsigned kb=0;kb<2;++kb)for(unsigned part=0;part<2;++part) {
            unsigned slot=lie_q2_palette_consumer_slot(wave,lane,kb,part);
            if(mutant==2)slot^=128u;
            assert(slot<512);++readers[slot];
            /* Independent original affine byte offset: two F32 coefficients
             * for each of four K16 groups and each of128 output rows. */
            unsigned row=16*wave+lane%16,group=2*kb+part;
            assert(lie_q2_palette_consumer_slot(wave,lane,kb,part)*8==
                   (group*128+row)*2*sizeof(float));
            uint16_t expected[4];values(row,group,basis,expected);
            for(unsigned pattern=0;pattern<256;++pattern)for(unsigned i=0;i<4;++i) {
                unsigned code=(pattern>>(2*i))&3u;
                unsigned word=code/2;if(mutant==3)word^=1;
                uint16_t got=(uint16_t)(slots[slot][word]>>(16*(code%2)));
                if(got!=expected[code])return false;
                ++*comparisons;
            }
        }
        for(unsigned i=0;i<512;++i)assert(readers[i]==2);
    }
    return true;
}

int main(void) {
    uint64_t comparisons=0;assert(check(0,&comparisons));
    assert(comparisons==UINT64_C(16777216));
    for(unsigned mutant=1;mutant<=3;++mutant) {
        uint64_t ignored=0;assert(!check(mutant,&ignored));
    }
    printf("Q2 palette stage: %llu coordinate/selector checks,512unique writers/1024reads per basis,3mutants rejected; CPU only\n",(unsigned long long)comparisons);
    return 0;
}
