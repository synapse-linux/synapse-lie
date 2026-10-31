/* SPDX-License-Identifier: MIT */
/* CPU integer/layout proof only: no attention forward or GPU speed evidence. */
#include "attention_k_wave_layout.h"
#include <stdbool.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t checks;
#define CHECK(x) do { ++checks; if(!(x)) { \
    fprintf(stderr,"Layout check failed at line %d: %s\n",__LINE__,#x);exit(1); \
} } while(0)
enum { PACKETS=512, SLOTS=528, LDS_HALVES=6144 };

/* Enumerate actual PV fragment addresses, independently of the packet formula. */
static void readers(int owner[LDS_HALVES]) {
    for(unsigned i=0;i<LDS_HALVES;++i)owner[i]=-1;
    for(unsigned wave=0;wave<8;++wave)for(unsigned t=0;t<2;++t)
        for(unsigned sub=0;sub<16;++sub)for(unsigned key=0;key<16;++key) {
            const unsigned address=((wave+t*8u)*16u+sub)*24u+key;
            CHECK(owner[address]==-1||owner[address]==(int)wave);
            owner[address]=(int)wave;
        }
}
static bool valid(const uint32_t map[PACKETS],const int owner[LDS_HALVES],bool ownership) {
    bool seen[SLOTS]={false};
    for(unsigned i=0;i<PACKETS;++i) {
        const uint32_t slot=map[i];
        if(slot>=SLOTS||slot%33u==32u||seen[slot])return false;
        seen[slot]=true;
        const unsigned wave=(i%256u)/32u;
        if(ownership)for(unsigned h=0;h<8;++h) {
            const int reader=owner[slot*8u+h];
            if(reader>=0&&reader!=(int)wave)return false;
        }
    }
    for(unsigned row=0;row<16;++row)for(unsigned p=0;p<32;++p)
        if(!seen[row*33u+p])return false;
    return true;
}
static unsigned conflicts(const uint32_t map[PACKETS],const int owner[LDS_HALVES]) {
    unsigned count=0;
    for(unsigned i=0;i<PACKETS;++i) {
        bool conflict=false;
        for(unsigned h=0;h<8;++h) {
            const int reader=owner[map[i]*8u+h];
            if(reader>=0&&reader!=(int)((i%256u)/32u))conflict=true;
        }
        count+=conflict?1u:0u;
    }
    return count;
}
static uint16_t value(unsigned key,unsigned dim,unsigned head,unsigned end) {
    if(key>=end)return 0;
    return (uint16_t)((key*37u)^(dim*109u)^(head*7919u)^(key>>5)^0xa5a5u);
}
static unsigned key_position(unsigned row,const unsigned blocks[4],unsigned count,unsigned end) {
    return row/4u<count?blocks[row/4u]*4u+row%4u:end;
}
static void image(const uint32_t map[PACKETS],uint16_t out[LDS_HALVES],
        const unsigned blocks[4],unsigned count,unsigned end,unsigned head) {
    for(unsigned i=0;i<LDS_HALVES;++i)out[i]=0x7bffu;
    for(unsigned i=0;i<PACKETS;++i) {
        const unsigned slot=map[i],row=slot/33u,dim=(slot%33u)*8u;
        for(unsigned h=0;h<8;++h)
            out[slot*8u+h]=value(key_position(row,blocks,count,end),dim+h,head,end);
    }
}
static void tensor_cases(const uint32_t native[PACKETS],const uint32_t candidate[PACKETS]) {
    const unsigned ends[]={1,3,4,5,16,17,8192,32768,131072,262144};
    for(unsigned head=0;head<2;++head)for(unsigned e=0;e<sizeof(ends)/sizeof(ends[0]);++e)
        for(unsigned style=0;style<3;++style) {
            const unsigned end=ends[e],nblocks=(end+3u)/4u;
            unsigned blocks[4]={0},count=0;
            for(unsigned i=0;i<4;++i) {
                const unsigned b=style==0?i:style==1?i*(nblocks-1u)/3u:
                    (nblocks>4u?nblocks-4u:0u)+i;
                if(b<nblocks&&(!count||blocks[count-1]!=b))blocks[count++]=b;
            }
            uint16_t before[LDS_HALVES],after[LDS_HALVES],expected[LDS_HALVES];
            image(native,before,blocks,count,end,head);image(candidate,after,blocks,count,end,head);
            for(unsigned i=0;i<LDS_HALVES;++i)expected[i]=0x7bffu;
            for(unsigned row=0;row<16;++row)for(unsigned dim=0;dim<256;++dim)
                expected[row*264u+dim]=value(key_position(row,blocks,count,end),dim,head,end);
            for(unsigned i=0;i<LDS_HALVES;++i) {
                CHECK(before[i]==expected[i]);CHECK(after[i]==expected[i]);
            }
        }
}
int main(int argc,char **argv) {
    const bool dump=argc==2&&!strcmp(argv[1],"--dump-layout");
    if(argc!=1&&!dump)return 64;
    CHECK(LIE_ATTN_K_STAGE_THREADS==256&&LIE_ATTN_K_STAGE_PACKETS_PER_THREAD==2);
    CHECK(LIE_ATTN_K_STAGE_K_STRIDE==264&&LIE_ATTN_K_STAGE_V_STRIDE==24);
    int owner[LDS_HALVES];readers(owner);
    uint32_t native[PACKETS],candidate[PACKETS],bad[PACKETS];
    for(unsigned i=0;i<PACKETS;++i) {
        native[i]=(i/32u)*33u+i%32u;
        candidate[i]=lie_attn_k_wave_packet(i%256u,i/256u);
    }
    CHECK(valid(native,owner,false));CHECK(!valid(native,owner,true));
    CHECK(valid(candidate,owner,true));CHECK(conflicts(native,owner)==316);
    CHECK(conflicts(candidate,owner)==0);
    CHECK(lie_attn_k_wave_packet(256,0)==UINT32_MAX);
    CHECK(lie_attn_k_wave_packet(0,2)==UINT32_MAX);
    CHECK(lie_attn_k_wave_packet(UINT32_MAX,UINT32_MAX)==UINT32_MAX);
    memcpy(bad,candidate,sizeof(bad));bad[0]=bad[1];CHECK(!valid(bad,owner,true));
    memcpy(bad,candidate,sizeof(bad));bad[0]=32;CHECK(!valid(bad,owner,true));
    memcpy(bad,candidate,sizeof(bad));bad[0]=SLOTS;CHECK(!valid(bad,owner,true));
    memcpy(bad,candidate,sizeof(bad));bad[0]=candidate[32];bad[32]=candidate[0];
    CHECK(!valid(bad,owner,true));
    memcpy(bad,candidate,sizeof(bad));bad[0]=candidate[1];bad[1]=candidate[0];
    CHECK(valid(bad,owner,true));tensor_cases(native,bad);
    memcpy(bad,candidate,sizeof(bad));bad[256+96]=candidate[256+128];
    bad[256+128]=candidate[256+96];CHECK(valid(bad,owner,true));tensor_cases(native,bad);
    tensor_cases(native,candidate);
    printf("{\"passed\":true,\"GPU_used\":false,\"integer_layout_only\":true,\"checks\":%"PRIu64
           ",\"native_conflicting_packets\":316,\"candidate_conflicting_packets\":0,"
           "\"K_packets\":512,\"packets_per_thread\":2,\"logical_K_packet_delta\":0,"
           "\"device_traffic_measured\":false",checks);
    if(dump) {
        printf(",\"slots\":[");for(unsigned i=0;i<PACKETS;++i)printf("%s%u",i?",":"",candidate[i]);printf("]");
    }
    puts("}");return 0;
}
