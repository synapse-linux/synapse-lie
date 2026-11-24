/* SPDX-License-Identifier: MIT */
#include "iq2-paired-wave-probe.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>
#include <string.h>

/* Source-coordinate proofs only. Actual WMMA numerics and memory ordering
 * still require the independent GPU complete-array/FP64 oracle. */
static void weight_map(void) {
    unsigned original[128][4][2]={0},paired[128][4][2]={0};
    unsigned raw_original[128][2]={0},raw_paired[128][2]={0};
    for(unsigned tid=0;tid<256;++tid){
        raw_original[tid/2][tid%2]++;
        for(unsigned owner=0;owner<4;++owner){
            unsigned part=tid%4,peer=(tid&~3u)+owner;
            original[peer/2][2*(peer%2)+part/2][part%2]++;
        }
    }
    for(unsigned tid=0;tid<128;++tid)for(unsigned u=0;u<2;++u){
        raw_paired[tid/2+u*64][tid%2]++;
        for(unsigned owner=0;owner<4;++owner){
            unsigned part=tid%4,peer=(tid&~3u)+owner;
            paired[peer/2+u*64][2*(peer%2)+part/2][part%2]++;
        }
    }
    assert(memcmp(original,paired,sizeof(original))==0);
    assert(memcmp(raw_original,raw_paired,sizeof(raw_original))==0);
    for(unsigned r=0;r<128;++r){
        for(unsigned c=0;c<2;++c)assert(raw_paired[r][c]==1);
        for(unsigned c=0;c<4;++c)for(unsigned p=0;p<2;++p)
            assert(paired[r][c][p]==1);
    }
    /* Independent logical mapping to the two stored matrices. */
    for(unsigned u=0;u<2;++u)for(unsigned row=0;row<64;++row){
        unsigned combined=u*64+row;
        assert(combined/64==u && combined%64==row);
        for(unsigned x=0;x<10;++x)assert(x*64+row<640);
    }
}

static void activation_map(unsigned bn) {
    unsigned old[1024]={0},now[1024]={0};
    for(unsigned tid=0;tid<256;++tid)for(unsigned i=0;i<bn*8/256;++i)
        old[tid+i*256]++;
    for(unsigned tid=0;tid<128;++tid)for(unsigned i=0;i<bn*8/128;++i)
        now[tid+i*128]++;
    assert(memcmp(old,now,sizeof(old))==0);
    for(unsigned t=0;t<bn;++t)for(unsigned q=0;q<8;++q){
        assert(now[t*8+q]==1);
        unsigned slot=q*(bn+1)+t;
        assert(slot<8*(bn+1) && (slot%(bn+1))<bn);
        for(unsigned stage=0;stage<40;++stage)
            assert((stage*2)*32+q*8+7<2560);
    }
}

static void output_map(void) {
    enum { Plane=16*18 };
    const unsigned Poison=0xffffffffu;
    unsigned original[8*Plane],paired[4*Plane];
    for(unsigned i=0;i<8*Plane;++i)original[i]=Poison;
    for(unsigned i=0;i<4*Plane;++i)paired[i]=Poison;
    for(unsigned tid=0;tid<256;++tid)for(unsigned l=0;l<8;++l){
        unsigned w=tid/32,lane=tid%32,t=lane%16,row=2*l+lane/16;
        original[w*Plane+t*18+row]=(w/4)*1024+t*64+(w%4)*16+row;
    }
    for(unsigned tid=0;tid<128;++tid)for(unsigned l=0;l<8;++l){
        unsigned w=tid/32,lane=tid%32,t=lane%16,row=2*l+lane/16;
        unsigned coordinate=t*64+w*16+row;
        assert(original[w*Plane+t*18+row]==coordinate);
        assert(original[(w+4)*Plane+t*18+row]==1024+coordinate);
        paired[w*Plane+t*18+row]=coordinate;
    }
    for(unsigned remaining=0;remaining<=16;++remaining){
        unsigned expected[1024]={0},actual[1024]={0};
        for(unsigned tid=0;tid<256;++tid)for(unsigned unit=0;unit<2;++unit){
            unsigned flat=(unit*256+tid)*2,t=flat/64,r=flat%64;
            unsigned idx=(r/16)*Plane+t*18+r%16;
            if(t>=remaining || t%7==3)continue;
            for(unsigned v=0;v<2;++v){
                assert(original[idx+v]==flat+v);
                assert(original[idx+v+4*Plane]==1024+flat+v);
                expected[flat+v]++;
            }
        }
        for(unsigned tid=0;tid<128;++tid)for(unsigned round=0;round<4;++round){
            unsigned flat=(round*128+tid)*2,t=flat/64,r=flat%64;
            unsigned idx=(r/16)*Plane+t*18+r%16;
            if(t>=remaining || t%7==3)continue;
            assert((idx*sizeof(float))%8==0);
            for(unsigned v=0;v<2;++v){assert(paired[idx+v]==flat+v);actual[flat+v]++;}
        }
        assert(memcmp(expected,actual,sizeof(expected))==0);
        for(unsigned t=0;t<16;++t)for(unsigned row=0;row<64;++row)
            assert(actual[t*64+row]==(unsigned)(t<remaining && t%7!=3));
    }
}

int main(void) {
    int storage=0;
    lie_qwen_routed_request r={LIE_QWEN_ROUTED_IQ2_PAIR,16,64,512,640,2560,false};
    lie_qwen_routed_bindings b={&storage,&storage,&storage,NULL,NULL,
        &storage,&storage,&storage,&storage,&storage,NULL};
    lie_qwen_routed_plan p,before;memset(&before,0xa7,sizeof(before));
    for(unsigned bn=64;bn<=128;bn*=2){
        r.tile_rows=bn;assert(lie_iq2_paired_wave_plan(&r,&b,&p));
        assert(p.fixed_iq2_bounds && p.grid.x==10 && p.grid.y==512 &&
               p.grid.z==1 && p.grid.threads==128 && p.tile_rows==bn);
        lie_qwen_routed_plan normal;assert(lie_qwen_routed_plan_make(&r,&normal));
        assert(normal.grid.threads==256);
        activation_map(bn);
    }
    for(unsigned mutation=0;mutation<14;++mutation){
        lie_qwen_routed_request q=r;lie_qwen_routed_bindings missing=b;p=before;
        switch(mutation){
        case 0:q.m--;break;case 1:q.k=2304;break;case 2:q.tile_rows=16;break;
        case 3:q.tile_rows=48;break;case 4:q.storage_type=10;break;
        case 5:q.packed=true;break;case 6:q.tiles=0;break;
        case 7:q.operation=LIE_QWEN_ROUTED_F16_PAIR;break;
        case 8:missing.weights=NULL;break;case 9:missing.up=NULL;break;
        case 10:missing.input=NULL;break;case 11:missing.output=NULL;break;
        case 12:missing.bounds=NULL;break;case 13:missing.rows_in=NULL;break;
        }
        assert(!lie_iq2_paired_wave_plan(&q,&missing,&p));assert(memcmp(&p,&before,sizeof(p))==0);
    }
    assert(!lie_iq2_paired_wave_plan(NULL,&b,&p));
    assert(!lie_iq2_paired_wave_plan(&r,NULL,&p));
    assert(!lie_iq2_paired_wave_plan(&r,&b,NULL));
    weight_map();output_map();
    for(unsigned projection=0;projection<2;++projection){
        unsigned visit=0;
        for(unsigned stage=0;stage<40;++stage)for(unsigned kb=0;kb<2;++kb)
            for(unsigned half=0;half<2;++half)assert(visit++==stage*4+kb*2+half);
        assert(visit==160);
    }
    puts("IQ2 paired-wave logical fetch/commit/output domains and private bindings passed; no GPU work");
    return 0;
}
