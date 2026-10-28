/* SPDX-License-Identifier: MIT */
#include "q2-compact-code-stage-map.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
enum { ROWS=128,KB=20,ROW_BYTES=3*84,LDS_BYTES=4096 };
static uint32_t next(uint32_t* state) {
    *state=*state*UINT32_C(1664525)+UINT32_C(1013904223);return *state;
}
static unsigned reference(const unsigned char* row,unsigned k) {
    /* Independent original Q2_K byte layout,not the stage address formula. */
    unsigned block=k/256u,within=k%256u;
    unsigned qbyte=within%32u,group=within/128u,plane=(within%128u)/32u;
    return (row[block*84u+16u+group*32u+qbyte]>>(2u*plane))&3u;
}
int main(void) {
    unsigned char encoded[ROWS][ROW_BYTES],base[ROWS][ROW_BYTES],guarded[LDS_BYTES+32],seen[LDS_BYTES];
    unsigned char* lds=guarded+16;uint64_t comparisons=0,mutations=0;
    uint32_t random=UINT32_C(0x237d9e51);
    for(unsigned row=0;row<ROWS;++row)
        for(unsigned j=0;j<ROW_BYTES;++j)base[row][j]=(unsigned char)(next(&random)>>24);
    for(unsigned pattern=0;pattern<256;++pattern) {
        memcpy(encoded,base,sizeof encoded);
        /* Each encoded payload position sees all256 byte values. Independent
         * asymmetric base bytes avoid equal-row/equal-word transport fixtures. */
        for(unsigned row=0;row<ROWS;++row)
            for(unsigned block=0;block<3;++block)
                for(unsigned byte=0;byte<64;++byte)
                    encoded[row][block*84+16+byte]=(unsigned char)(base[row][block*84+16+byte]^pattern);
        for(unsigned stage=0;stage<KB;stage+=2) {
            memset(guarded,0xa5,sizeof guarded);memset(seen,0,sizeof seen);
            for(unsigned tid=0;tid<256;++tid) {
                unsigned row=tid/2u,chunk=tid&1u;
                unsigned source=(stage/8u)*84u+16u+((stage%8u)/4u)*32u+chunk*16u;
                unsigned destination=lie_q2_compact_code_slot(row,chunk)*16u;
                assert(source+16u<=ROW_BYTES&&destination+16u<=LDS_BYTES);
                for(unsigned j=0;j<16;++j){assert(!seen[destination+j]);seen[destination+j]=1;}
                memcpy(lds+destination,encoded[row]+source,16);
            }
            for(unsigned j=0;j<LDS_BYTES;++j)assert(seen[j]==1);
            for(unsigned row=0;row<ROWS;++row)
                for(unsigned kb=0;kb<2;++kb)
                    for(unsigned element=0;element<32;++element) {
                        unsigned index=lie_q2_compact_code_slot(row,element/16u)*16u+(element%16u&~3u);
                        uint32_t raw;memcpy(&raw,lds+index,sizeof raw);
                        uint32_t expanded=lie_q2_compact_code_word(raw,stage,kb);
                        unsigned actual=(expanded>>(8u*(element&3u)))&255u;
                        unsigned expected=reference(encoded[row],(stage+kb)*32u+element);
                        assert(actual==expected);++comparisons;
                        if(element==0&&pattern%17u==0) {
                            unsigned wrong=(lie_q2_compact_code_word(raw^(UINT32_C(1)<<(2u*((stage+kb)&3u))),stage,kb)&255u);
                            assert(wrong!=expected);++mutations;
                        }
                    }
            for(unsigned j=0;j<16;++j)assert(guarded[j]==0xa5&&guarded[LDS_BYTES+16+j]==0xa5);
        }
    }
    assert(comparisons==UINT64_C(20971520)&&mutations>0);
    printf("{\"passed\":true,\"integer_code_comparisons\":%llu,\"changed_bits_rejected\":%llu,\"native_code_LDS_bytes\":8192,\"candidate_code_LDS_bytes\":4096,\"GPU_used\":false,\"model_inference\":false}\n",
        (unsigned long long)comparisons,(unsigned long long)mutations);
    return 0;
}
