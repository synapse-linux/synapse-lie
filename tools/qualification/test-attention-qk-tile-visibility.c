/* SPDX-License-Identifier: MIT */
/* CPU integer/mask proof only; no attention arithmetic or GPU timing. */
#include "attention_qk_tile_visibility.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
static uint64_t checks;
static uint32_t random_word(uint32_t *s) {
    *s^=*s<<13;*s^=*s>>17;*s^=*s<<5;return *s;
}
/* Independent oracle enumerates physical keys, not selection-block activity. */
static bool oracle(const uint32_t *blocks,uint32_t count,uint32_t query,
        const uint32_t *words,uint32_t pitch) {
    if(!blocks||!words||count>4||query==UINT32_MAX)return false;
    for(uint32_t i=0;i<count;++i)for(uint32_t within=0;within<4;++within) {
        const uint64_t key=(uint64_t)blocks[i]*4+within;
        if(key>query)continue;
        const uint64_t tail=((uint64_t)query+1)/4*4;
        if(key>=tail)return true;
        const uint64_t block=key/4;
        if(block/32<pitch && (words[block/32]&(1u<<(block%32))))return true;
    }
    return false;
}
static void compare(const uint32_t *b,uint32_t count,uint32_t q,
        const uint32_t *w,uint32_t pitch) {
    const bool expected=oracle(b,count,q,w,pitch);
    assert(lie_attn_qk_query_tile_live(b,count,q,w,pitch)==expected);++checks;
}
int main(void) {
    uint32_t words[2050],blocks[4],seed=0xc770037u;
    for(uint32_t q=0;q<264;++q)for(uint32_t pattern=0;pattern<32;++pattern) {
        for(uint32_t i=0;i<2050;++i)words[i]=pattern==0?0:pattern==1?UINT32_MAX:random_word(&seed);
        for(uint32_t count=0;count<=4;++count)for(uint32_t base=0;base<66;++base) {
            for(uint32_t i=0;i<4;++i)blocks[i]=base+i*(1+(pattern%7));
            compare(blocks,count,q,words,3);
        }
    }
    const uint32_t queries[]={511,8191,8192,32767,65535,65536,131071,262143};
    for(unsigned n=0;n<sizeof queries/sizeof queries[0];++n)
        for(unsigned pattern=0;pattern<64;++pattern) {
            const uint32_t q=queries[n];
            for(unsigned i=0;i<2050;++i)words[i]=random_word(&seed);
            for(unsigned style=0;style<6;++style)for(unsigned count=0;count<=4;++count) {
                for(unsigned i=0;i<4;++i)blocks[i]=style==0?i:style==1?q/4+i:
                    style==2?UINT32_MAX-i:style==3?(random_word(&seed)%(q/4+1)):
                    style==4?(q/4>4?q/4-4:0)+i:(random_word(&seed)&0x3fffffff);
                compare(blocks,count,q,words,2050);
            }
        }
    memset(words,0,sizeof words);blocks[0]=0;blocks[1]=1;blocks[2]=2;blocks[3]=3;
    /* No historical model histogram is inferred. This explicit sparse witness
     * distinguishes two fully masked row tiles from one live row tile. */
    unsigned skipped=0;
    for(unsigned live_rows=1;live_rows<=4;++live_rows) {
        bool live[4]={false};
        for(unsigned row=0;row<live_rows;++row) {
            words[0]=row==0?15u:0u;
            live[row]=lie_attn_qk_query_tile_live(blocks,4,4096+row,words,2050);
            compare(blocks,4,4096+row,words,2050);
        }
        for(unsigned rb=0;rb<3;++rb) {
            const bool active=live[(rb*16)/12]||live[(rb*16+15)/12];
            bool physical=false;
            for(unsigned r=0;r<16;++r) {
                const unsigned row=(rb*16+r)/12;
                if(row<live_rows){words[0]=row==0?15u:0u;physical|=oracle(blocks,4,4096+row,words,2050);}
            }
            assert(active==physical);++checks;skipped+=!active;
        }
    }
    assert(skipped==8);
    compare(NULL,4,0,words,2050);compare(blocks,5,0,words,2050);
    compare(blocks,4,UINT32_MAX,words,2050);compare(blocks,4,0,NULL,2050);
    compare(blocks,0,0,words,0);compare(blocks,4,0,words,0);
    /* Causal/tail/future-bit discriminators: future and padding bits cannot
     * make a masked tile live; the incomplete tail needs no selection bit. */
    memset(words,0,sizeof words);blocks[0]=31;
    assert(!lie_attn_qk_query_tile_live(blocks,1,255,words,2050));
    words[0]=1u<<31;assert(lie_attn_qk_query_tile_live(blocks,1,255,words,2050));
    words[0]=0;blocks[0]=64;assert(lie_attn_qk_query_tile_live(blocks,1,256,words,2050));
    words[2]=UINT32_MAX;blocks[0]=65;assert(!lie_attn_qk_query_tile_live(blocks,1,256,words,2050));
    printf("{\"passed\":true,\"GPU_used\":false,\"integer_mask_only\":true,\"independent_key_checks\":%"PRIu64",\"partial_query_row_tiles_checked\":12,\"masked_row_tile_witnesses\":%u,\"new_precision\":false}\n",checks,skipped);
}
