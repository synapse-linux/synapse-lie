/* SPDX-License-Identifier: MIT */
/* Integer ownership oracle only; GPU rounding and ordering need full arrays. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { ROWS=256, K32=2, VALUES=32, WEIGHT_HALF=ROWS*K32*VALUES,
       ACT_HALF=2*4*129*8, LDS_HALF=WEIGHT_HALF+ACT_HALF };

static unsigned cell(unsigned row,unsigned group,unsigned part,unsigned value,
                     unsigned fault) {
    unsigned chunk=4*group+part;
    if(fault==1) chunk=part; /* Aliases the two K32 groups. */
    if(fault==2) row%=128; /* Aliases gate/up. */
    unsigned swizzled=chunk^((row>>1)&7u);
    if(fault==3) swizzled=chunk^((row>>1)&3u);
    return (row*8+swizzled)*8+value;
}

static int check(unsigned fault) {
    uint32_t tag[LDS_HALF];
    unsigned hits[WEIGHT_HALF];
    memset(tag,0xff,sizeof tag);
    memset(hits,0,sizeof hits);
    for(unsigned tid=0;tid<256;++tid)
      for(unsigned projection=0;projection<2;++projection)
       for(unsigned part=0;part<4;++part)
        for(unsigned v=0;v<8;++v){
            unsigned row=tid/2+projection*128,group=tid%2;
            unsigned at=cell(row,group,part,v,fault);
            if(at>=WEIGHT_HALF || hits[at]++) return 0;
            tag[at]=((row*K32+group)*VALUES+part*8+v);
        }
    for(unsigned i=0;i<WEIGHT_HALF;++i) if(hits[i]!=1) return 0;
    for(unsigned i=WEIGHT_HALF;i<LDS_HALF;++i)
        if(tag[i]!=UINT32_MAX) return 0;
    /* An independent logical-coordinate reader, with replicated half-waves. */
    for(unsigned wave=0;wave<8;++wave)
     for(unsigned lane=0;lane<32;++lane)
      for(unsigned projection=0;projection<2;++projection)
       for(unsigned group=0;group<2;++group)
        for(unsigned k=0;k<32;++k){
            unsigned row=wave*16+lane%16+projection*128;
            unsigned quarter=k/8,bank_rotation=(row/2)%8;
            unsigned at=row*64+((4*group+quarter)^bank_rotation)*8+k%8;
            unsigned expected=(row*2+group)*32+k;
            if(fault==4) expected^=1;
            if(tag[at]!=expected) return 0;
        }
    return 1;
}

int main(void) {
    _Static_assert(WEIGHT_HALF*2==32768,"Rounded operands");
    _Static_assert(LDS_HALF*2==49280,"No extra persistent weight storage");
    assert(check(0));
    for(unsigned fault=1;fault<=4;++fault) assert(!check(fault));
    /* Unchanged activation layout: all four fetches of each thread. */
    unsigned seen[ACT_HALF/8];
    memset(seen,0,sizeof seen);
    for(unsigned tid=0;tid<256;++tid)
     for(unsigned i=0;i<4;++i){
        unsigned chunk=tid+i*256,t=chunk/8,quarter=chunk%8;
        unsigned at=quarter*129+t;
        assert(at<ACT_HALF/8 && !seen[at]++);
     }
    for(unsigned quarter=0;quarter<8;++quarter){
      for(unsigned t=0;t<128;++t) assert(seen[quarter*129+t]==1);
      assert(seen[quarter*129+128]==0);
    }
    puts("IQ2 half-stage: 16384 unique stores, 32768 replicated reads, "
         "1024 activation slots, 4 broken mappings rejected; CPU only.");
    return 0;
}
