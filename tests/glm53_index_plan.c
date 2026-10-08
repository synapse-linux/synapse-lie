/* SPDX-License-Identifier: MIT */
/* Causal bounds/address/dispatch fixture only, no numerical model forward. */
#include "../src/models/glm53/index_plan.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static size_t checks;
#define CHECK(x) do {++checks;if(!(x)){fprintf(stderr,"Index plan check failed at %d\n",__LINE__);exit(1);}}while(0)
int main(void) {
    const uint32_t caps[]={1,3,4,2048,2049,2051,2052,32768,65536,131072,262144,1048576};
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
    const uint32_t bad[][3]={{0,0,1},{1048577,0,1},{2048,2048,1},
        {2048,2047,2},{4096,0,0},{4096,0,2049},{1048576,UINT32_MAX,1}};
    for(unsigned i=0;i<sizeof(bad)/sizeof(bad[0]);++i) {
        memset(&p,0x5a,sizeof(p));old=p;
        CHECK(lie_glm53_index_plan_make(bad[i][0],bad[i][1],bad[i][2],&p,&e)==LIE_INVALID);
        CHECK(!memcmp(&p,&old,sizeof(p)));
    }
    CHECK(lie_glm53_index_plan_make(2048,0,1,NULL,&e)==LIE_INVALID);
    printf("CPU Flash causal selection fixture: %zu checks pass; no GPU or numerical forward\n",checks);
    return 0;
}
