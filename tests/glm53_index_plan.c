/* SPDX-License-Identifier: MIT */
/* Causal bounds/address/dispatch fixture only, no numerical model forward. */
#include "../src/models/glm53/index_plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "glm53_half_reference.h"
static size_t checks;
#define CHECK(x) do {++checks;if(!(x)){fprintf(stderr,"Index plan check failed at %d\n",__LINE__);exit(1);}}while(0)
/* Simulate original token-wise tail assignments. Compare actual kernel
 * address formulas only; this is not a CPU attention/model forward. */
static void pool_span(uint32_t cap,uint32_t pos,uint32_t n) {
    lie_glm53_index_plan p;
    CHECK(lie_glm53_index_plan_make(cap,pos,n,&p,NULL)==LIE_OK);
    int64_t initial[4]={-1,-1,-1,-77},tail[4];
    for(uint32_t absolute=pos>4?pos-4:0;absolute<pos;++absolute)
        if(absolute%4<3)initial[absolute%4]=absolute;
    memcpy(tail,initial,sizeof(tail));
    uint32_t completed=0;
    for(uint32_t token=0;token<n;++token) {
        uint32_t absolute=pos+token;
        if(absolute%4<3)tail[absolute%4]=absolute;
        else {
            uint32_t group=pos/4+completed;
            CHECK(group==absolute/4 && group<cap/4);
            for(uint32_t r=0;r<4;++r) {
                uint32_t at=group*4+r;
                int64_t batch=at<pos?initial[r]:(int64_t)at;
                int64_t scalar=r<3?tail[r]:(int64_t)absolute;
                CHECK(batch==scalar);
                CHECK(at<pos || at-pos<n);
                CHECK(at<pos+n);
            }
            ++completed;
        }
        uint32_t visible=absolute+1;
        CHECK(visible<=cap && visible/4<=p.score_stride);
    }
    CHECK(completed==(pos+n)/4-pos/4);
    uint32_t last=pos+n-1;
    for(uint32_t r=0;r<3;++r) {
        int64_t batch=initial[r];
        if(last>=r) {
            uint32_t at=last-(last-r)%4;
            if(at>=pos) {CHECK(at-pos<n);batch=at;}
        }
        CHECK(batch==tail[r]);
    }
    CHECK(tail[3]==initial[3]);
    for(uint32_t group=pos/4;group<(pos+n)/4;++group)
        for(uint32_t token=0;token<n;++token) {
            uint32_t visible=pos+token+1;
            /* Whole-suffix pool writes are harmless only when each query
             * excludes every group whose fourth token is still in the future. */
            CHECK((group<visible/4)==(group*4+3<visible));
        }
}
static void half_boundaries(void) {
    for(unsigned u=0;u<65536;++u) {
        if(((u>>10)&31)==31) {
            CHECK((u&1023)?isnan(half_decode((uint16_t)u)):
                isinf(half_decode((uint16_t)u)));
            continue;
        }
        CHECK(half_encode((float)half_decode((uint16_t)u))==u);
    }
    for(unsigned u=0;u<0x7bff;++u) {
        float midpoint=(float)((half_decode((uint16_t)u)+
            half_decode((uint16_t)(u+1)))/2);
        unsigned even=(u&1)?u+1:u;
        CHECK(half_encode(midpoint)==even);
        CHECK(half_encode(nextafterf(midpoint,-INFINITY))==u);
        CHECK(half_encode(nextafterf(midpoint,INFINITY))==u+1);
        CHECK(half_encode(-midpoint)==(0x8000|even));
        CHECK(half_encode(nextafterf(-midpoint,INFINITY))==(0x8000|u));
        CHECK(half_encode(nextafterf(-midpoint,-INFINITY))==(0x8000|(u+1)));
    }
    CHECK(half_encode(65520.0f)==0x7c00);
    CHECK(half_encode(nextafterf(65520.0f,-INFINITY))==0x7bff);
    CHECK(half_encode(NAN)&1023);
    CHECK(half_encode(-0.0f)==0x8000);
}
static void score_tiles(void) {
    const struct {uint32_t cap,pos,tokens;} cases[]={
        {131072,129024,2048},{262144,260096,2048},
        {524288,522240,2048},{1048576,1046528,2048},
        {131072,32760,1000},{1048576,65530,513},
        {1048576,131070,2048},{1048576,2040,513}};
    lie_error e={{0}};
    for(unsigned i=0;i<sizeof(cases)/sizeof(cases[0]);++i) {
        lie_glm53_index_plan full;
        CHECK(lie_glm53_index_plan_make(cases[i].cap,cases[i].pos,
            cases[i].tokens,&full,&e)==LIE_OK);
        uint32_t covered=0;
        const uint32_t tile_rows=LIE_GLM53_INDEX_SCORE_TILE_ROWS(cases[i].cap);
        for(uint32_t offset=0;offset<cases[i].tokens;offset+=tile_rows) {
            lie_glm53_index_score_tile tile;
            CHECK(lie_glm53_index_score_tile_make(cases[i].cap,cases[i].pos,
                cases[i].tokens,offset,tile_rows,&tile,&e)==LIE_OK);
            CHECK(tile.offset==offset && tile.position==cases[i].pos+offset);
            CHECK(tile.tokens==(cases[i].tokens-offset<tile_rows?cases[i].tokens-offset:tile_rows));
            CHECK(tile.score_stride==full.score_stride && tile.strategy==full.strategy);
            CHECK(tile.full_key_rows==full.last_pools);
            CHECK(tile.query_f32_offset==(size_t)offset*4096*4);
            CHECK(tile.weights_f32_offset==(size_t)offset*32*4);
            CHECK(tile.selected_offset==(size_t)offset*2051*4);
            CHECK(tile.packed_query_bytes==(size_t)tile.tokens*4096*4);
            CHECK(tile.score_bytes==(size_t)tile.tokens*full.score_stride*4);
            if(cases[i].cap==1048576 && cases[i].tokens==2048) {
                CHECK(full.score_bytes==UINT64_C(2147483648));
                if(tile.tokens==512)CHECK(tile.score_bytes==UINT64_C(536870912));
            }
            CHECK(tile.selected_bytes==(size_t)tile.tokens*2051*4);
            CHECK(tile.selected_offset+tile.selected_bytes<=full.selected_bytes);
            CHECK(tile.maximum_offset==(size_t)cases[i].tokens*4);
            covered+=tile.tokens;
        }
        CHECK(covered==cases[i].tokens);
    }
    lie_glm53_index_score_tile tile,old;
    const uint32_t bad_offsets[]={1,511,513,1024,UINT32_MAX};
    for(unsigned i=0;i<sizeof(bad_offsets)/sizeof(bad_offsets[0]);++i) {
        memset(&tile,0x5a,sizeof(tile));old=tile;
        CHECK(lie_glm53_index_score_tile_make(131072,129024,1024,
            bad_offsets[i],512,&tile,&e)==LIE_INVALID);
        CHECK(!memcmp(&tile,&old,sizeof(tile)));
    }
    memset(&tile,0x5a,sizeof(tile));old=tile;
    CHECK(lie_glm53_index_score_tile_make(131072,129024,2048,0,512,NULL,&e)==LIE_INVALID);
    CHECK(lie_glm53_index_score_tile_make(131072,131071,2048,0,512,&tile,&e)==LIE_INVALID);
    CHECK(!memcmp(&tile,&old,sizeof(tile)));
}
static void frozen_128k_geometry(void) {
    /* The original 131072-token prompt reserves 128 decode slots.  Its score
     * stride comes from capacity, while valid key rows come from visibility. */
    lie_glm53_index_plan p;
    lie_error e={{0}};
    CHECK(lie_glm53_index_plan_make(131200,131055,17,&p,&e)==LIE_OK);
    CHECK(p.score_stride==32800 && p.last_pools==32768);
    CHECK(p.score_bytes==UINT64_C(2230400));
    CHECK(p.strategy==GLM_INDEX_RADIX_32768 && p.threads==512);
    CHECK(lie_glm53_index_plan_make(131200,131071,1,&p,&e)==LIE_OK);
    CHECK(p.score_stride==32800 && p.last_pools==32768);
    CHECK(p.score_bytes==UINT64_C(131200));
    CHECK(p.strategy==GLM_INDEX_RADIX_32768);
}
static void frozen_256k_geometry(void) {
    /* The 262144-token prompt reserves 128 decode slots. The last prefill
     * query still sees only 65536 pools, with a 65568-row capacity stride. */
    lie_glm53_index_plan p;
    lie_error e={{0}};
    CHECK(lie_glm53_index_plan_make(262272,262127,17,&p,&e)==LIE_OK);
    CHECK(p.score_stride==65568 && p.last_pools==65536);
    CHECK(p.score_bytes==UINT64_C(4458624));
    CHECK(p.strategy==GLM_INDEX_RADIX_STREAM && p.threads==512);
    CHECK(lie_glm53_index_plan_make(262272,262143,1,&p,&e)==LIE_OK);
    CHECK(p.score_stride==65568 && p.last_pools==65536);
    CHECK(p.score_bytes==UINT64_C(262272));
    CHECK(p.strategy==GLM_INDEX_RADIX_STREAM);
}
static void resolved_selection(void) {
    lie_glm53_index_selection selection,old;
    lie_error e={{0}};
    CHECK(lie_glm53_index_selection_make(131072,32751,17,false,false,-1,
        &selection,&e)==LIE_OK);
    CHECK(selection.score_type==GLM_INDEX_VALUE_F32);
    CHECK(selection.output_type==GLM_INDEX_VALUE_I32);
    CHECK(selection.selected_strategy==GLM_INDEX_RADIX_8192);
    CHECK(selection.launch_threads==256);
    CHECK(selection.reason==GLM_INDEX_SELECTED_AUTO);
    CHECK(selection.requested_strategy==-1 && !selection.preview);
    CHECK(selection.geometry.last_pools==8192);

    /* A tiled caller may retain a larger full-batch strategy. */
    CHECK(lie_glm53_index_selection_make(131072,32751,17,false,true,
        GLM_INDEX_RADIX_32768,&selection,&e)==LIE_OK);
    CHECK(selection.selected_strategy==GLM_INDEX_RADIX_32768);
    CHECK(selection.launch_threads==512);
    CHECK(selection.reason==GLM_INDEX_SELECTED_OVERRIDE && selection.preview);
    CHECK(lie_glm53_index_selection_make(131072,32751,17,false,false,
        GLM_INDEX_RADIX_STREAM,&selection,&e)==LIE_OK);
    CHECK(selection.selected_strategy==GLM_INDEX_RADIX_STREAM);

    CHECK(lie_glm53_index_selection_make(131072,32751,17,true,false,-1,
        &selection,&e)==LIE_OK);
    CHECK(selection.selected_strategy==GLM_INDEX_DENSE);
    CHECK(selection.launch_threads==1);
    CHECK(selection.reason==GLM_INDEX_SELECTED_REFERENCE);
    /* The short scalar identity branch does not write scores. */
    CHECK(lie_glm53_index_selection_make(4096,2040,8,false,true,-1,
        &selection,&e)==LIE_OK);
    CHECK(selection.selected_strategy==GLM_INDEX_DENSE && selection.preview);

    const struct {uint32_t visible;int strategy;bool valid;} radix_edges[]={
        {32768,GLM_INDEX_RADIX_8192,true},
        {32772,GLM_INDEX_RADIX_8192,false},
        {65536,GLM_INDEX_RADIX_16384,true},
        {65540,GLM_INDEX_RADIX_16384,false},
        {131072,GLM_INDEX_RADIX_32768,true},
        {131076,GLM_INDEX_RADIX_32768,false},
        {1048576,GLM_INDEX_RADIX_STREAM,true}};
    for(unsigned i=0;i<sizeof(radix_edges)/sizeof(radix_edges[0]);++i) {
        memset(&selection,0x5a,sizeof(selection));old=selection;
        CHECK(lie_glm53_index_selection_make(1048576,radix_edges[i].visible-1,
            1,false,false,radix_edges[i].strategy,&selection,&e)==
            (radix_edges[i].valid?LIE_OK:LIE_INVALID));
        if(radix_edges[i].valid)
            CHECK(selection.selected_strategy==(uint32_t)radix_edges[i].strategy);
        else CHECK(!memcmp(&selection,&old,sizeof(selection)));
    }

    const struct {uint32_t pos,tokens;bool reference,preview;int override;} bad[]={
        {32751,17,false,false,-2},
        {32751,17,false,false,GLM_INDEX_RADIX_STREAM+1},
        {32751,17,false,true,GLM_INDEX_DENSE},
        {65535,17,false,false,GLM_INDEX_RADIX_8192},
        {32751,17,true,true,-1},
        {32751,17,true,false,GLM_INDEX_RADIX_8192}};
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);++i) {
        memset(&selection,0x5a,sizeof(selection));old=selection;
        CHECK(lie_glm53_index_selection_make(131072,bad[i].pos,bad[i].tokens,
            bad[i].reference,bad[i].preview,bad[i].override,&selection,&e)==LIE_INVALID);
        CHECK(!memcmp(&selection,&old,sizeof(selection)));
    }
    CHECK(lie_glm53_index_selection_make(131072,32751,17,false,false,-1,
        NULL,&e)==LIE_INVALID);
}
int main(void) {
    half_boundaries();
    score_tiles();
    frozen_128k_geometry();
    frozen_256k_geometry();
    resolved_selection();
    const uint32_t caps[]={1,3,4,2048,2049,2051,2052,32768,65536,131072,262144,262272,1048576};
    const uint32_t sizes[]={1,3,7,17,2048};
    lie_glm53_index_plan p,old;lie_error e={{0}};
    for(unsigned c=0;c<sizeof(caps)/sizeof(caps[0]);++c)
    for(unsigned t=0;t<sizeof(sizes)/sizeof(sizes[0]);++t)if(sizes[t]<=caps[c])
    for(unsigned end=0;end<2;++end) {
        const uint32_t pos=end?caps[c]-sizes[t]:0;
        CHECK(lie_glm53_index_plan_make(caps[c],pos,sizes[t],&p,&e)==LIE_OK);
        CHECK(p.context==caps[c] && p.position==pos && p.tokens==sizes[t]);
        CHECK(p.score_stride==(caps[c]/4?caps[c]/4:1));
        CHECK(p.score_bytes==(size_t)sizes[t]*p.score_stride*4);
        CHECK(p.selected_bytes==(size_t)sizes[t]*2051*4);
        CHECK(p.first_pools==(pos+1)/4 && p.last_pools==(pos+sizes[t])/4);
        CHECK(p.score_bytes<=UINT64_C(2147483648));
        for(uint32_t token=0;token<p.tokens;++token) {
            const uint32_t visible=pos+token+1,n=visible/4;
            CHECK(visible<=caps[c] && n<=p.score_stride);
            CHECK((size_t)token*p.score_stride*4+(size_t)n*4<=p.score_bytes);
            CHECK((size_t)(token+1)*2051*4<=p.selected_bytes);
        }
    }
    const struct {uint32_t visible,strategy,threads;} edges[]={
        {2048,GLM_INDEX_DENSE,256},{2049,GLM_INDEX_RADIX_8192,256},
        {32768,GLM_INDEX_RADIX_8192,256},{32771,GLM_INDEX_RADIX_8192,256},
        {32772,GLM_INDEX_RADIX_16384,256},{65539,GLM_INDEX_RADIX_16384,256},
        {65540,GLM_INDEX_RADIX_32768,512},{131075,GLM_INDEX_RADIX_32768,512},
        {131076,GLM_INDEX_RADIX_STREAM,512},{1048576,GLM_INDEX_RADIX_STREAM,512}};
    for(unsigned i=0;i<sizeof(edges)/sizeof(edges[0]);++i) {
        CHECK(lie_glm53_index_plan_make(1048576,edges[i].visible-1,1,&p,&e)==LIE_OK);
        CHECK(p.strategy==edges[i].strategy && p.threads==edges[i].threads);
    }
    CHECK(lie_glm53_index_plan_make(4096,0,4096,&p,&e)==LIE_OK && p.last_pools==1024);
    const uint32_t bad[][3]={{0,0,1},{1048577,0,1},{2048,2048,1},
        {2048,2047,2},{4096,0,0},{8192,0,4097},{1048576,UINT32_MAX,1}};
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);++i) {
        memset(&p,0x5a,sizeof(p));old=p;
        CHECK(lie_glm53_index_plan_make(bad[i][0],bad[i][1],bad[i][2],&p,&e)==LIE_INVALID);
        CHECK(!memcmp(&p,&old,sizeof(p)));
    }
    CHECK(lie_glm53_index_plan_make(2048,0,1,NULL,&e)==LIE_INVALID);
    for(uint32_t pos=0;pos<32;++pos)
        for(uint32_t n=1;n<=32-pos;++n)pool_span(32,pos,n);
    const uint32_t pool_caps[]={2048,2052,4096,65544,131084,1048576};
    const uint32_t pool_sizes[]={1,3,7,17,2048};
    for(unsigned c=0;c<6;++c)for(unsigned t=0;t<5;++t)
        for(uint32_t r=0;r<4;++r) {
            if(pool_sizes[t]+r>pool_caps[c])continue;
            uint32_t pos=pool_caps[c]-pool_sizes[t]-r;
            pool_span(pool_caps[c],pos,pool_sizes[t]);
            pool_span(pool_caps[c],r,pool_sizes[t]);
        }
    printf("CPU Flash causal selection fixture: %zu checks pass; no GPU or numerical forward\n",checks);
    return 0;
}
