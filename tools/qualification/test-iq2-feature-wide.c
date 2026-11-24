/* SPDX-License-Identifier: MIT */
#include "iq2-feature-wide-probe.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* Independent logical-domain checks, not WMMA or GPU numerical evidence. */
static void domains(unsigned bn) {
    unsigned native[2][640][2]={{{0}}},wide[2][640][2]={{{0}}};
    for(unsigned tile=0;tile<10;++tile)for(unsigned tid=0;tid<256;++tid)
        ++native[tid/128][tile*64+(tid/2)%64][tid%2];
    for(unsigned tile=0;tile<5;++tile)for(unsigned tid=0;tid<256;++tid)
        for(unsigned projection=0;projection<2;++projection)
            ++wide[projection][tile*128+tid/2][tid%2];
    assert(memcmp(native,wide,sizeof(native))==0);
    for(unsigned projection=0;projection<2;++projection)
        for(unsigned feature=0;feature<640;++feature)for(unsigned group=0;group<2;++group)
            assert(wide[projection][feature][group]==1);
    unsigned activation[1024]={0};
    for(unsigned tid=0;tid<256;++tid)for(unsigned i=0;i<bn*8/256;++i)
        ++activation[tid+i*256];
    for(unsigned i=0;i<1024;++i)assert(activation[i]==(unsigned)(i<bn*8));
    enum { Plane=16*18 };
    unsigned scratch[8*Plane];memset(scratch,0xff,sizeof(scratch));
    for(unsigned tid=0;tid<256;++tid)for(unsigned l=0;l<8;++l) {
        unsigned wave=tid/32,sub=tid%16,half=(tid%32)/16,feature=wave*16+2*l+half;
        scratch[wave*Plane+sub*18+2*l+half]=sub*128+feature;
    }
    for(unsigned remaining=0;remaining<=16;++remaining) {
        unsigned writes[2048]={0};
        for(unsigned tid=0;tid<256;++tid)for(unsigned round=0;round<4;++round) {
            unsigned flat=(round*256+tid)*2,t=flat/128,r=flat%128;
            unsigned idx=(r/16)*Plane+t*18+r%16;
            assert(idx%2==0 && scratch[idx]==flat && scratch[idx+1]==flat+1);
            if(t<remaining && t%7!=3){++writes[flat];++writes[flat+1];}
        }
        for(unsigned t=0;t<16;++t)for(unsigned r=0;r<128;++r)
            assert(writes[t*128+r]==(unsigned)(t<remaining && t%7!=3));
    }
}

int main(void) {
    int storage=0;
    lie_qwen_routed_request r={LIE_QWEN_ROUTED_IQ2_PAIR,16,64,512,640,2560,false};
    lie_qwen_routed_bindings b={&storage,&storage,&storage,NULL,NULL,
        &storage,&storage,&storage,&storage,&storage,NULL};
    lie_qwen_routed_plan p,before;memset(&before,0xa7,sizeof(before));
    for(unsigned bn=64;bn<=128;bn*=2) {
        r.tile_rows=bn;assert(lie_iq2_feature_wide_plan(&r,&b,&p));
        assert(p.fixed_iq2_bounds && p.grid.x==5 && p.grid.y==512 &&
            p.grid.z==1 && p.grid.threads==256 && p.tile_rows==bn);
        lie_qwen_routed_plan original;assert(lie_qwen_routed_plan_make(&r,&original));
        assert(original.grid.x==10 && original.grid.threads==256);
        domains(bn);
        for(unsigned mutation=0;mutation<17;++mutation) {
            lie_qwen_routed_request q=r;lie_qwen_routed_bindings bad=b;p=before;
            switch(mutation) {
            case 0:--q.m;break;case 1:q.m=768;break;case 2:q.k=2304;break;
            case 3:q.tile_rows=16;break;case 4:q.tile_rows=48;break;case 5:q.storage_type=10;break;
            case 6:q.packed=true;break;case 7:q.tiles=0;break;
            case 8:q.operation=LIE_QWEN_ROUTED_F16_PAIR;break;
            case 9:bad.weights=NULL;break;case 10:bad.up=NULL;break;
            case 11:bad.input=NULL;break;case 12:bad.output=NULL;break;
            case 13:bad.bounds=NULL;break;case 14:bad.rows_in=NULL;break;
            case 15:bad.rows_out=NULL;break;case 16:bad.tiles=NULL;break;
            }
            assert(!lie_iq2_feature_wide_plan(&q,&bad,&p));
            assert(memcmp(&p,&before,sizeof(p))==0);
        }
    }
    assert(!lie_iq2_feature_wide_plan(NULL,&b,&p));
    assert(!lie_iq2_feature_wide_plan(&r,NULL,&p));
    assert(!lie_iq2_feature_wide_plan(&r,&b,NULL));
    puts("IQ2 feature-wide logical domains and private capability passed; GPU qualification pending");
    return 0;
}
