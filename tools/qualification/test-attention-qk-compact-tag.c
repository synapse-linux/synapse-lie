/* SPDX-License-Identifier: MIT */
/* Independent physical-key and ordered-list proof; no GPU/model arithmetic. */
#include "attention_qk_compact_tag.h"
#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
static uint64_t word_checks,list_checks,tile_checks;
static uint32_t seed=0x1834b31u;
static uint32_t rnd(void){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;return seed;}
/* Enumerate four physical keys, separately from the word/shift implementation. */
static bool block_live(uint32_t b,uint32_t q,const uint32_t *words){
    for(uint32_t k=0;k<4;++k){
        const uint64_t key=(uint64_t)b*4+k;
        if(key<=q && (key>=((uint64_t)q+1)/4*4 || (words[b/32]&(1u<<(b%32)))))return true;
    }
    return false;
}
static uint32_t word_oracle(uint32_t raw,uint32_t word,uint32_t q){
    uint32_t out=0;
    for(uint32_t bit=0;bit<32;++bit)for(uint32_t within=0;within<4;++within){
        const uint64_t key=((uint64_t)word*32+bit)*4+within;
        if(key<=q && (key>=((uint64_t)q+1)/4*4 || (raw&(1u<<bit))))out|=1u<<bit;
    }
    return out;
}
static void word_check(uint32_t q,uint32_t w,uint32_t raw){
    assert(lie_attn_qk_visible_word(raw,w,q)==word_oracle(raw,w,q));++word_checks;
}
static void lists(uint32_t depth,uint32_t rows,uint32_t style){
    static uint32_t masks[4][2050],native[65536],tags[65536];
    const uint32_t first=depth-rows,n_blocks=(depth+3)/4,tail=(first+1)/4,nwords=(n_blocks+31)/32;
    memset(masks,0,sizeof masks);
    for(uint32_t row=0;row<rows;++row)for(uint32_t word=0;word<2050;++word){
        uint32_t bits=0;
        for(uint32_t bit=0;bit<32;++bit)if((rnd()&255)<(style==4?8u:1u))bits|=1u<<bit;
        masks[row][word]=style==0?0:style==1?UINT32_MAX:style==2?(word%17==0?1u<<31:0):bits;
        if(style==5 && row)masks[row][word]=masks[0][word];
    }
    uint32_t n=0;
    /* Native union order, independent from prefix emission. */
    for(uint32_t b=0;b<n_blocks;++b){
        bool have=b>=tail;
        for(uint32_t row=0;row<rows;++row)have|=(masks[row][b/32]>>(b%32))&1u;
        if(have)native[n++]=b;
    }
    uint32_t count=0;
    for(uint32_t word=0;word<nwords;++word){
        uint32_t bits=0,visible[4]={0};
        for(uint32_t row=0;row<rows;++row){
            bits|=masks[row][word];
            visible[row]=lie_attn_qk_visible_word(masks[row][word],word,first+row);
        }
        if(word*32>=tail)bits=UINT32_MAX;
        else if((word+1)*32>tail)bits|=UINT32_MAX<<(tail%32);
        if((word+1)*32>n_blocks)bits&=(1u<<(n_blocks%32))-1u;
        while(bits){
            const uint32_t bit=(uint32_t)__builtin_ctz(bits),b=word*32+bit;
            tags[count++]=lie_attn_qk_tag_block(b,bit,visible[0],visible[1],visible[2],visible[3]);
            bits&=bits-1;
        }
    }
    assert(n==count);
    for(uint32_t i=0;i<n;++i){
        assert(lie_attn_qk_tag_id(tags[i])==native[i]);
        uint32_t flags=0;
        for(uint32_t row=0;row<rows;++row)flags|=(uint32_t)block_live(native[i],first+row,masks[row])<<row;
        assert(lie_attn_qk_tag_flags(tags[i])==flags);++list_checks;
    }
    /* Exactly the production four-block gather, including partial last tiles.
     * Wider-list fallback deliberately runs native QK with all flags set. */
    for(uint32_t cursor=0;cursor<count;cursor+=4){
        uint32_t flags=count<=2052?0:15;
        for(uint32_t i=0;i<4;++i)if(cursor+i<count && count<=2052)flags|=lie_attn_qk_tag_flags(tags[cursor+i]);
        for(uint32_t rb=0;rb<3;++rb){
            bool actual=false;
            for(uint32_t r=0;r<16;++r){
                uint32_t row=(rb*16+r)/12;
                if(row<rows)for(uint32_t i=0;i<4 && cursor+i<count;++i)actual|=block_live(native[cursor+i],first+row,masks[row]);
            }
            const bool enabled=(flags&((1u<<((rb*16)/12))|(1u<<((rb*16+15)/12))))!=0;
            assert(count<=2052?enabled==actual:enabled);++tile_checks;
        }
    }
}
int main(void){
    for(uint32_t q=0;q<768;++q)for(uint32_t w=0;w<9;++w)for(uint32_t p=0;p<32;++p)
        word_check(q,w,p==0?0:p==1?UINT32_MAX:rnd());
    const uint32_t depths[]={1,3,4,31,127,128,129,512,8192,32768,65536,131072,262144};
    for(uint32_t d=0;d<sizeof depths/sizeof depths[0];++d){
        const uint32_t depth=depths[d];
        for(uint32_t row=1;row<=4 && row<=depth;++row)for(uint32_t style=0;style<6;++style)lists(depth,row,style);
        const uint32_t q=depth-1;
        for(uint32_t w=0;w<2050;++w)for(uint32_t p=0;p<8;++p)word_check(q,w,p==0?0:p==1?UINT32_MAX:rnd());
    }
    /* Exhaustively preserve all16 possible flags at every 16-bit block ID. */
    for(uint32_t b=0;b<65536;++b)for(uint32_t f=0;f<16;++f){
        const uint32_t bit=b%32;
        const uint32_t tag=lie_attn_qk_tag_block(b,bit,(f&1)?1u<<bit:0,(f&2)?1u<<bit:0,(f&4)?1u<<bit:0,(f&8)?1u<<bit:0);
        assert(lie_attn_qk_tag_id(tag)==b && lie_attn_qk_tag_flags(tag)==f);++list_checks;
    }
    printf("{\"passed\":true,\"GPU_used\":false,\"physical_word_checks\":%"PRIu64",\"ordered_list_and_tag_checks\":%"PRIu64",\"row_tile_checks\":%"PRIu64",\"partial_and_empty_query_rows\":true,\"wide_mask_native_fallback\":true,\"new_precision\":false}\n",word_checks,list_checks,tile_checks);
}
