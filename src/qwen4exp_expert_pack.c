/* SPDX-License-Identifier: MIT */
/* Tile order adapted from feature/dgx-spark@89eb38d9 expert4.c and
 * kernels/cuda/experts.cuh::Geo. The original affine4/group32 payload is
 * replaced by exact GGUF IQ2_XXS/Q2_K code and scale fields. */
#include "lie/qwen4exp_expert_pack.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>

static lie_status invalid(lie_error *e,const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return LIE_INVALID;
}
lie_status lie_expert_pack_plan(uint32_t kind,uint32_t n,uint32_t k,
    uint32_t logical_k,lie_expert_pack_layout *out,lie_error *e) {
    if(!out || (kind!=LIE_EXPERT_PACK_IQ2_PAIR && kind!=LIE_EXPERT_PACK_Q2_DOWN) ||
       !n || n%32u || !k || k%256u || !logical_k || logical_k>k ||
       (kind==LIE_EXPERT_PACK_IQ2_PAIR && logical_k!=k))
        return invalid(e,"Invalid expert packed tile geometry");
    const uint64_t blocks=(uint64_t)n*(k/256u);
    const uint64_t bytes_per_block=kind==LIE_EXPERT_PACK_IQ2_PAIR?132u:84u;
    if(blocks>UINT64_MAX/bytes_per_block ||
       blocks>SIZE_MAX/bytes_per_block)
        return invalid(e,"Expert packed tile bytes overflow");
    const uint64_t bytes=blocks*bytes_per_block;
    /* One expert source plus one expert result; pair needs both originals. */
    if(bytes>UINT64_MAX/2u)
        return invalid(e,"Expert packing host staging bytes overflow");
    *out=(lie_expert_pack_layout){kind,n,k,logical_k,k/256u,n/32u,
        kind==LIE_EXPERT_PACK_IQ2_PAIR?bytes/2u:bytes,bytes,bytes*2u};
    return LIE_OK;
}
static int valid(const lie_expert_pack_layout *p) {
    lie_expert_pack_layout check;
    return p && lie_expert_pack_plan(p->kind,p->n,p->k,p->logical_k,&check,NULL)==LIE_OK &&
        p->blocks_k==check.blocks_k && p->tiles_n==check.tiles_n &&
        p->source_bytes==check.source_bytes && p->packed_bytes==check.packed_bytes &&
        p->host_staging_bytes==check.host_staging_bytes;
}
static int disjoint(const void *a,size_t na,const void *b,size_t nb) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return a && b && na<=UINTPTR_MAX-x && nb<=UINTPTR_MAX-y &&
        (x+na<=y || y+nb<=x);
}
static lie_status transfer(const lie_expert_pack_layout *p,const void *s0,
    const void *s1,void *d0,void *d1,size_t packed_bytes,int unpack,lie_error *e) {
    const size_t input_bytes=unpack?(size_t)p->packed_bytes:(size_t)p->source_bytes;
    const size_t output_bytes=unpack?(size_t)p->source_bytes:(size_t)p->packed_bytes;
    if(!valid(p) || packed_bytes<p->packed_bytes ||
       !disjoint(s0,input_bytes,d0,output_bytes) ||
       (p->kind==LIE_EXPERT_PACK_IQ2_PAIR &&
        (unpack?(!d1 || !disjoint(s0,input_bytes,d1,output_bytes)):
         (!s1 || !disjoint(s1,input_bytes,d0,output_bytes)))))
        return invalid(e,"Invalid or overlapping expert packed buffers");
    const size_t bk=p->blocks_k;
    if(p->kind==LIE_EXPERT_PACK_IQ2_PAIR) {
        const size_t tile_bytes=bk*4224u;
        const uint8_t *raw[2];uint8_t *packed;
        if(unpack) {raw[0]=d0;raw[1]=d1;packed=(uint8_t *)s0;}
        else {raw[0]=s0;raw[1]=s1;packed=d0;}
        for(uint32_t tile=0;tile<p->tiles_n;++tile)for(uint32_t block=0;block<p->blocks_k;++block) {
            uint8_t *base=packed+(size_t)tile*tile_bytes+(size_t)block*4224u;
            for(uint32_t mat=0;mat<2u;++mat)for(uint32_t lane=0;lane<32u;++lane) {
                const uint32_t row=tile*32u+lane;
                uint8_t *field=(uint8_t *)raw[mat]+((size_t)row*bk+block)*66u;
                uint8_t *scale=base+(mat*32u+lane)*2u;
                if(unpack)memcpy(field,scale,2u);else memcpy(scale,field,2u);
                for(uint32_t group=0;group<8u;++group) {
                    uint8_t *payload=base+128u+((group*2u+mat)*32u+lane)*8u;
                    if(unpack)memcpy(field+2u+group*8u,payload,8u);
                    else memcpy(payload,field+2u+group*8u,8u);
                }
            }
        }
    } else {
        const size_t tile_bytes=bk*2688u;
        const uint8_t *raw=unpack?d0:s0;
        uint8_t *packed=unpack?(uint8_t *)s0:d0;
        for(uint32_t tile=0;tile<p->tiles_n;++tile)for(uint32_t block=0;block<p->blocks_k;++block) {
            uint8_t *base=packed+(size_t)tile*tile_bytes+(size_t)block*2688u;
            for(uint32_t lane=0;lane<32u;++lane) {
                const uint32_t row=tile*32u+lane;
                uint8_t *field=(uint8_t *)raw+((size_t)row*bk+block)*84u;
                uint8_t *half=base+lane*4u;
                if(unpack)memcpy(field+80u,half,4u);else memcpy(half,field+80u,4u);
                for(uint32_t group=0;group<16u;++group) {
                    uint8_t *plane=base+128u+group*160u;
                    uint8_t *scale=plane+lane;
                    uint8_t *codes=plane+32u+lane*4u;
                    if(unpack) {
                        field[group]=*scale;
                        /* GGUF Q2_K codes are ordered by K128 chunk and
                         * 2-bit plane, not by group16. */
                        const uint32_t chunk=group/8u,side=group&1u,shift=(group%8u)/2u*2u;
                        for(uint32_t i=0;i<16u;++i) {
                            uint8_t *q=field+16u+chunk*32u+side*16u+i;
                            *q=(uint8_t)((*q&~(3u<<shift))|
                                (((codes[i/4u]>>((i%4u)*2u))&3u)<<shift));
                        }
                    } else {
                        *scale=field[group];memset(codes,0,4u);
                        const uint32_t chunk=group/8u,side=group&1u,shift=(group%8u)/2u*2u;
                        for(uint32_t i=0;i<16u;++i) {
                            const uint8_t q=field[16u+chunk*32u+side*16u+i];
                            codes[i/4u]|=(uint8_t)(((q>>shift)&3u)<<((i%4u)*2u));
                        }
                    }
                }
            }
        }
    }
    return LIE_OK;
}
lie_status lie_expert_pack(const lie_expert_pack_layout *p,const void *s0,
    const void *s1,void *packed,size_t bytes,lie_error *e) {
    return transfer(p,s0,s1,packed,NULL,bytes,0,e);
}
lie_status lie_expert_unpack(const lie_expert_pack_layout *p,const void *packed,
    size_t bytes,void *d0,void *d1,lie_error *e) {
    if(!valid(p) || bytes<p->packed_bytes ||
       !disjoint(packed,(size_t)p->packed_bytes,d0,(size_t)p->source_bytes) ||
       (p->kind==LIE_EXPERT_PACK_IQ2_PAIR &&
        !disjoint(packed,(size_t)p->packed_bytes,d1,(size_t)p->source_bytes)))
        return invalid(e,"Invalid expert unpack destination");
    if(p->kind==LIE_EXPERT_PACK_Q2_DOWN)memset(d0,0,(size_t)p->source_bytes);
    return transfer(p,packed,NULL,d0,d1,bytes,1,e);
}
