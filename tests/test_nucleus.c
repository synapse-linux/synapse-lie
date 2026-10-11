/* SPDX-License-Identifier: MIT */
/* Explicit completed sampling packets only; no CPU model/GPU arithmetic. */
#include "lie/nucleus.h"
#include <assert.h>
#include <fenv.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int refuse_allocation;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t bytes) {return refuse_allocation?NULL:__real_calloc(n,bytes);}
static void oracle(int need_only) {
    if(need_only) {
        double p;uint64_t total,need;
        while(scanf("%lf %"SCNu64,&p,&total)==2) {assert(lie_nucleus_need(p,total,&need,NULL)==LIE_OK);printf("%"PRIu64"\n",need);}
        return;
    }
    lie_nucleus_options options={1,sizeof(options),16,4,2048,8192,SIZE_MAX};lie_nucleus *s=NULL;
    assert(lie_nucleus_create(&options,&s,NULL)==LIE_OK);
    uint32_t rows,world,count;uint64_t seed;double top_p,min_p;
    while(scanf("%u %u %u %"SCNu64" %lf %lf",&rows,&world,&count,&seed,&top_p,&min_p)==6) {
        assert(rows && rows<=16 && world && world<=4 && count && count<=2048);
        size_t words=(size_t)rows*world*(3*count+2),n=(size_t)rows*world*count;
        double *values=malloc(n*8);int64_t *packed=calloc(words,8);uint64_t positions[16];lie_nucleus_pick picks[16];assert(values && packed);
        for(uint32_t r=0;r<rows;++r)assert(scanf("%"SCNu64,positions+r)==1);
        for(uint32_t rank=0;rank<world;++rank)for(uint32_t row=0;row<rows;++row) {
            size_t base=((size_t)rank*rows+row)*(3*count+2),at=((size_t)rank*rows+row)*count;
            for(uint32_t c=0;c<count;++c)assert(scanf("%lf",values+at+c)==1);
            for(uint32_t c=0;c<count;++c)assert(scanf("%"SCNd64,packed+base+count+c)==1);
            for(uint32_t c=0;c<count;++c)assert(scanf("%"SCNd64,packed+base+2*count+c)==1);
            assert(scanf("%"SCNd64" %"SCNd64,packed+base+3*count,packed+base+3*count+1)==2);
        }
        lie_nucleus_args a={1,sizeof(a),rows,world,count,values,packed+count,packed+2*count,packed+3*count,packed+3*count+1,
            count,(uint64_t)rows*count,3*count+2,(uint64_t)rows*(3*count+2),positions,{seed,1,top_p,0},min_p};
        uint32_t ready=99;for(unsigned r=0;r<rows;++r)picks[r]=(lie_nucleus_pick){-2,-1};
        assert(lie_nucleus_draw(s,&a,picks,&ready,NULL)==LIE_OK);
        printf("{\"ready\":%u,\"picks\":[",ready);
        for(uint32_t r=0;r<rows;++r)printf("%s[%d,%.17g]",r?",":"",picks[r].token,picks[r].probability);
        puts("]}");free(values);free(packed);
    }
    lie_nucleus_close(&s);
}
int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--oracle")) {oracle(0);return 0;}
    if(argc==2 && !strcmp(argv[1],"--need")) {oracle(1);return 0;}
    assert(argc==1);lie_error error={0};size_t bytes=999;uint64_t need=99;
    static const struct {uint64_t seed,position,bits;uint32_t token;} keyed[]={
        {UINT64_C(0),UINT64_C(0),UINT64_C(4596485570460181182),0},
        {UINT64_C(1),UINT64_C(1),UINT64_C(4605042764021520386),7919},
        {UINT64_C(9223372036854775807),UINT64_C(31),UINT64_C(4596733557997324382),15838},
        {UINT64_C(9223372036854775808),UINT64_C(131072),UINT64_C(4605951032132644688),23757},
        {UINT64_MAX,UINT64_C(262144),UINT64_C(4604068488365939902),31676},
        {UINT64_C(1),UINT64_MAX,UINT64_C(4599908493835173137),47514}
    };
    for(size_t i=0;i<sizeof(keyed)/sizeof(*keyed);++i) {
        double value=lie_sampling_uniform_keyed(keyed[i].seed,keyed[i].position,keyed[i].token);
        uint64_t bits;memcpy(&bits,&value,sizeof(bits));assert(bits==keyed[i].bits);
    }
    assert(lie_nucleus_need(0.5,3,&need,&error)==LIE_OK && need==2);
    assert(lie_nucleus_need(nextafter(0.0,1.0),INT64_MAX,&need,&error)==LIE_OK && need==1);
    assert(lie_nucleus_need(nextafter(1.0,0.0),INT64_MAX,&need,&error)==LIE_OK && need==UINT64_C(9223372036854774784));
    need=99;assert(lie_nucleus_need(1,3,&need,&error)==LIE_INVALID && need==99);
    assert(lie_nucleus_need(0.5,0,&need,&error)==LIE_INVALID && need==99);
    lie_nucleus_options options={1,sizeof(options),2,1,4,16,SIZE_MAX};
    assert(lie_nucleus_plan(&options,&bytes,&error)==LIE_OK);
    lie_nucleus *s=NULL;options.metadata_budget_bytes=bytes-1;
    assert(lie_nucleus_create(&options,&s,&error)==LIE_RESOURCE_LIMIT && !s);
    options.metadata_budget_bytes=bytes;refuse_allocation=1;
    assert(lie_nucleus_create(&options,&s,&error)==LIE_RESOURCE_LIMIT && !s);refuse_allocation=0;
    assert(lie_nucleus_create(&options,&s,&error)==LIE_OK);
    double values[]={3,2,1,0,3,2,1,0};int64_t ids[]={3,2,1,0,3,2,1,0},mass[]={8,4,2,1,8,4,2,1};
    int64_t sums[]={15,15},widths[]={4,4};uint64_t positions[]={10,11};lie_nucleus_pick out[]={{99,-1},{99,-1}};uint32_t ready=99;
    lie_nucleus_args a={1,sizeof(a),2,1,4,values,ids,mass,sums,widths,4,8,4,8,positions,{1234,1,0.5,0},0};
    /* Scalar planes deliberately share row stride4; use backing storage
     * matching the original strided packed view for those fields too. */
    int64_t sum_plane[8]={15,0,0,0,15},width_plane[8]={4,0,0,0,4};a.sums=sum_plane;a.widths=width_plane;
    assert(lie_nucleus_draw(s,&a,out,&ready,&error)==LIE_OK && ready==1 && out[0].probability>0);
    lie_nucleus_pick retained[2];memcpy(retained,out,sizeof(out));
    width_plane[4]=5;sum_plane[4]=16; /* Later row cannot cover p1 without min_p. */
    a.sampling.top_p=1;ready=99;
    assert(lie_nucleus_draw(s,&a,out,&ready,&error)==LIE_OK && !ready && !memcmp(out,retained,sizeof(out)));
    width_plane[4]=4;sum_plane[4]=15;a.sampling.top_p=0.5;
    for(unsigned fault=0;fault<12;++fault) {
        lie_nucleus_args bad=a;ready=99;
        switch(fault) {
        case 0:bad.abi_version=0;break;case 1:bad.count=5;break;case 2:bad.integer_row_stride=3;break;
        case 3:bad.value_rank_stride=7;break;case 4:bad.mass=(int64_t *)((char *)mass+1);break;
        case 5:bad.positions=(uint64_t *)out;break;case 6:bad.values=(double *)(uintptr_t)(UINTPTR_MAX-7);break;
        case 7:bad.value_row_stride=UINT64_MAX;break;case 8:bad.sampling.top_k=1;break;
        case 9:mass[7]=-1;break;case 10:values[7]=NAN;break;default:sum_plane[4]=INT64_MAX;sum_plane[0]=INT64_MAX;break;
        }
        assert(lie_nucleus_draw(s,&bad,out,&ready,&error)!=LIE_OK && ready==99 && !memcmp(out,retained,sizeof(out)));
        mass[7]=1;values[7]=0;sum_plane[4]=sum_plane[0]=15;
    }
    a.min_p=2;ready=99;assert(lie_nucleus_draw(s,&a,out,&ready,&error)==LIE_BACKEND_FAILED && ready==99 && !memcmp(out,retained,sizeof(out)));
    a.min_p=0;assert(fesetround(FE_UPWARD)==0);assert(lie_nucleus_draw(s,&a,out,&ready,&error)==LIE_UNSUPPORTED && ready==99);assert(fesetround(FE_TONEAREST)==0);
    lie_nucleus_close(&s);assert(!s);lie_nucleus_close(&s);
    puts("Nucleus: exact rational cutoff, atomic all-row fallback, strided packets, budget/allocation/loan/payload refusals passed (HOST only)");return 0;
}
