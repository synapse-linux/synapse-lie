/* SPDX-License-Identifier: MIT */
/* Tile order adapted from feature/dgx-spark@89eb38d9 expert4.c and
 * kernels/cuda/experts.cuh::Geo. The original affine4/group32 payload is
 * replaced by exact GGUF IQ2_XXS/Q2_K code and scale fields. */
#include "lie/qwen4exp_expert_pack.h"
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "../kernels/cuda/qwen4exp_iq2xxs_grid.cuh"

static lie_status invalid(lie_error *e,const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return LIE_INVALID;
}
lie_status lie_expert_pack_plan(uint32_t kind,uint32_t n,uint32_t k,
    uint32_t logical_k,lie_expert_pack_layout *out,lie_error *e) {
    const int pair=kind==LIE_EXPERT_PACK_IQ2_PAIR || kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    if(!out || (!pair && kind!=LIE_EXPERT_PACK_Q2_DOWN) ||
       !n || n%32u || !k || k%256u || !logical_k || logical_k>k ||
       (pair && logical_k!=k))
        return invalid(e,"Invalid expert packed tile geometry");
    const uint64_t blocks=(uint64_t)n*(k/256u);
    const uint64_t source_per_block=pair?66u:84u;
    const uint64_t packed_per_block=kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED?
        LIE_EXPERT_IQ2_EXPANDED_TILE_BYTES/32u:pair?132u:84u;
    if(blocks>UINT64_MAX/packed_per_block || blocks>SIZE_MAX/packed_per_block)
        return invalid(e,"Expert packed tile bytes overflow");
    const uint64_t bytes=blocks*packed_per_block,source=blocks*source_per_block;
    const uint64_t source_total=source*(pair?2u:1u);
    if(source_total>UINT64_MAX-bytes || source_total>SIZE_MAX-bytes)
        return invalid(e,"Expert packing host staging bytes overflow");
    *out=(lie_expert_pack_layout){kind,n,k,logical_k,k/256u,n/32u,
        source,bytes,source_total+bytes};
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
    if(!valid(p))return invalid(e,"Invalid expert packed layout");
    const int pair=p->kind==LIE_EXPERT_PACK_IQ2_PAIR || p->kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED;
    const size_t input_bytes=unpack?(size_t)p->packed_bytes:(size_t)p->source_bytes;
    const size_t output_bytes=unpack?(size_t)p->source_bytes:(size_t)p->packed_bytes;
    if(packed_bytes<p->packed_bytes ||
       !disjoint(s0,input_bytes,d0,output_bytes) ||
       (pair &&
        (unpack?(!d1 || !disjoint(s0,input_bytes,d1,output_bytes)):
         (!s1 || !disjoint(s1,input_bytes,d0,output_bytes)))))
        return invalid(e,"Invalid or overlapping expert packed buffers");
    const size_t bk=p->blocks_k;
    if(pair) {
        const size_t stride=p->kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED?
            LIE_EXPERT_IQ2_EXPANDED_TILE_BYTES:LIE_EXPERT_IQ2_TILE_BYTES;
        const size_t tile_bytes=bk*stride;
        /* Build small invocation-local tables once, not per coefficient. No
         * mutable global initialization and no model arithmetic on the CPU. */
        uint32_t magnitudes[256],sign_codes[128];
        if(!unpack && p->kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED) {
            for(uint32_t index=0;index<256u;++index) {
                uint32_t code=0u;
                for(uint32_t c=0;c<8u;++c) {
                    const uint32_t magnitude=(uint32_t)(lie_qwen4exp_iq2xxs_grid[index]>>(8u*c))&255u;
                    if(magnitude!=8u&&magnitude!=25u&&magnitude!=43u)
                        return invalid(e,"Unsupported IQ2 magnitude in pinned codebook");
                    code|=(magnitude==8u?0u:magnitude==25u?1u:2u)<<(4u*c);
                }
                magnitudes[index]=code;
            }
            for(uint32_t sign7=0;sign7<128u;++sign7) {
                uint32_t parity=sign7,code=0u;
                parity^=parity>>4u;parity^=parity>>2u;parity^=parity>>1u;
                const uint32_t signs=sign7|((parity&1u)<<7u);
                for(uint32_t c=0;c<8u;++c)code|=((signs>>c)&1u)<<(4u*c+2u);
                sign_codes[sign7]=code;
            }
        }
        const uint8_t *raw[2];uint8_t *packed;
        if(unpack) {raw[0]=d0;raw[1]=d1;packed=(uint8_t *)s0;}
        else {raw[0]=s0;raw[1]=s1;packed=d0;}
        for(uint32_t tile=0;tile<p->tiles_n;++tile)for(uint32_t block=0;block<p->blocks_k;++block) {
            uint8_t *base=packed+(size_t)tile*tile_bytes+(size_t)block*stride;
            for(uint32_t mat=0;mat<2u;++mat)for(uint32_t lane=0;lane<32u;++lane) {
                const uint32_t row=tile*32u+lane;
                uint8_t *field=(uint8_t *)raw[mat]+((size_t)row*bk+block)*66u;
                uint8_t *scale=base+(mat*32u+lane)*2u;
                if(unpack)memcpy(field,scale,2u);else memcpy(scale,field,2u);
                for(uint32_t group=0;group<8u;++group) {
                    uint8_t *payload=base+128u+((group*2u+mat)*32u+lane)*8u;
                    if(unpack)memcpy(field+2u+group*8u,payload,8u);
                    else memcpy(payload,field+2u+group*8u,8u);
                    if(!unpack && p->kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED) {
                        const uint8_t *src=field+2u+group*8u;
                        const uint32_t aux=(uint32_t)src[4]|((uint32_t)src[5]<<8u)|
                            ((uint32_t)src[6]<<16u)|((uint32_t)src[7]<<24u);
                        uint8_t *codes=base+LIE_EXPERT_IQ2_TILE_BYTES+
                            ((group*2u+mat)*32u+lane)*16u;
                        for(uint32_t part=0;part<4u;++part) {
                            uint32_t code=magnitudes[src[part]]|sign_codes[(aux>>(7u*part))&127u];
                            if(!part)for(uint32_t c=0;c<4u;++c)
                                code|=((aux>>(28u+c))&1u)<<(4u*c+3u);
                            for(uint32_t byte=0;byte<4u;++byte)
                                codes[part*4u+byte]=(uint8_t)(code>>(8u*byte));
                        }
                    }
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
       ((p->kind==LIE_EXPERT_PACK_IQ2_PAIR || p->kind==LIE_EXPERT_PACK_IQ2_PAIR_EXPANDED) &&
        !disjoint(packed,(size_t)p->packed_bytes,d1,(size_t)p->source_bytes)))
        return invalid(e,"Invalid expert unpack destination");
    if(p->kind==LIE_EXPERT_PACK_Q2_DOWN)memset(d0,0,(size_t)p->source_bytes);
    return transfer(p,packed,NULL,d0,d1,bytes,1,e);
}
