/* SPDX-License-Identifier: MIT */
/* Exhaustive reached packet coordinates and raw bits; no FP/model forward. */
#include "hc-down-buffer-layout.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t pattern(unsigned role,uint64_t element){
    return (uint16_t)((element*UINT64_C(40503))^(element>>16)^(role?0x5ac3u:0x3097u));
}
static bool packet_matches(const uint16_t *base,uint32_t offset,unsigned role,uint64_t first){
    uint16_t packet[8];
    memcpy(packet,(const unsigned char *)base+offset,sizeof packet);
    for(unsigned i=0;i<8;++i)if(packet[i]!=pattern(role,first+i))return false;
    return true;
}
int main(void){
    uint64_t coordinates=0, wrong_packets_rejected=0;
    unsigned refused=0;
    for(unsigned role=0;role<2;++role){
        const uint32_t rows=role?2048u:320u, bytes=role?LIE_HCD_BUFFER_X_BYTES:LIE_HCD_BUFFER_W_BYTES;
        const uint32_t packet_count=bytes/16;
        uint16_t *data=malloc(bytes);
        unsigned char *seen=calloc(packet_count,1);
        assert(data&&seen&&bytes<INT32_MAX);
        for(uint64_t e=0;e<bytes/2;++e)data[e]=pattern(role,e);
        for(uint32_t bx=0;bx<5;++bx)for(uint32_t by=0;by<64;++by)
        for(uint32_t tid=0;tid<256;++tid)for(uint32_t ks=0;ks<40;++ks)
        for(uint32_t i=0;i<(role?4u:8u);++i){
            const uint32_t c=tid+i*256;
            const uint32_t tile_start=role?by*32:bx*64;
            const uint32_t unclamped=tile_start+c/32;
            const uint32_t row=unclamped<rows?unclamped:rows-1;
            const uint32_t column=(c%32)*8;
            const uint64_t original_element=(uint64_t)row*10240+column+(uint64_t)ks*256;
            const uint64_t original_bytes=original_element*2;
            const uint32_t actual=lie_hcd_buffer_stage_offset(lie_hcd_buffer_row_offset(row,column),ks*256);
            uint32_t checked=123;
            assert(lie_hcd_buffer_offset(role,row,column+ks*256,&checked));
            assert(actual==original_bytes&&actual==checked&&actual%16==0&&actual<=bytes-16);
            assert(packet_matches(data,actual,role,original_element));
            ++seen[actual/16];++coordinates;
            if(tid==0&&i==0&&ks==0){
                assert(!packet_matches(data,actual^16u,role,original_element));
                assert(!packet_matches(data,actual,role^1u,original_element));
                wrong_packets_rejected+=2;
            }
        }
        for(uint32_t p=0;p<packet_count;++p)assert(seen[p]==(role?5:64));
        for(unsigned slot=0;slot<4;++slot){
            uint32_t out=123;
            bool ok=slot==0?lie_hcd_buffer_offset(2,0,0,&out):
                slot==1?lie_hcd_buffer_offset(role,rows,0,&out):
                slot==2?lie_hcd_buffer_offset(role,0,10240,&out):
                        lie_hcd_buffer_offset(role,0,1,&out);
            assert(!ok&&out==123);++refused;
        }
        for(uint32_t bad=10233;bad<10240;++bad){
            uint32_t out=123;assert(!lie_hcd_buffer_offset(role,0,bad,&out)&&out==123);++refused;
        }
        assert(!lie_hcd_buffer_offset(role,0,0,NULL));++refused;
        free(seen);free(data);
    }
    /* Includes signed zeros, infinities, NaNs and every subnormal without
     * interpreting any 16-bit payload as a host floating-point value. */
    for(uint32_t first=0;first<65536;first+=8){
        uint16_t src[8],dst[8];uint32_t vector[4];
        for(unsigned i=0;i<8;++i)src[i]=(uint16_t)(first+i);
        memcpy(vector,src,16);memcpy(dst,vector,16);
        for(unsigned i=0;i<8;++i)assert(dst[i]==first+i);
    }
    assert(coordinates==UINT64_C(39321600)&&wrong_packets_rejected==1280&&refused==24);
    printf("{\"GPU_used\":false,\"full_original_16byte_packets\":%" PRIu64 ",\"raw_half_patterns\":65536,\"refusals\":%u,\"wrong_packet_or_role_rejected\":%" PRIu64 ",\"precision_conversion\":false}\n",coordinates,refused,wrong_packets_rejected);
}
