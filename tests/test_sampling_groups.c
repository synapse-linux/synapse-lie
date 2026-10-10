/* SPDX-License-Identifier: MIT */
/* Original grouping metadata only; no GPU/CPU numerical producer. */
#include "lie/sampling_groups.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
static void numbers(const uint32_t *p,uint32_t n) {putchar('[');for(uint32_t i=0;i<n;++i)printf("%s%u",i?",":"",p[i]);putchar(']');}
int main(int argc,char **argv) {
    unsigned traces=argc==2 && !strcmp(argv[1],"--traces");assert(argc==1 || traces);
    for(unsigned kind=0;kind<24;++kind) {
        int32_t starts[9]={0};lie_draft_sampling sampling[8]={0};
        const uint32_t width=kind%3==0?1:kind%3==1?33:250000;
        for(unsigned i=0;i<8;++i) {
            starts[i+1]=starts[i]+(int32_t)(1+(i+kind)%3);
            unsigned type=(i+kind)%6;
            sampling[i].present=type!=0;sampling[i].options.temperature=type==1?-1:1;
            sampling[i].options.top_p=.95;sampling[i].options.top_k=type==2?0:type==3?10:type==4?20:UINT32_MAX;
        }
        lie_sampling_groups_args a={1,sizeof(a),8,(uint32_t)starts[8],width,starts,sampling};lie_sampling_groups out;
        assert(lie_sampling_groups_plan(&a,&out,NULL)==LIE_OK && out.streams==8);
        uint32_t seen=0;
        for(unsigned i=0;i<out.nucleus_count;++i) {unsigned s=out.nucleus[i];assert(s<8 && !sampling[s].options.top_k);seen|=1u<<s;}
        for(unsigned i=0;i<out.groups;++i) {
            lie_sampling_group *g=out.group+i;assert(g->count && !g->row_offsets[0] && g->row_offsets[g->count]==g->rows);
            for(unsigned j=0;j<g->count;++j) {unsigned s=g->members[j];assert(!(seen&(1u<<s)));seen|=1u<<s;assert(g->row_offsets[j+1]-g->row_offsets[j]==(uint32_t)(starts[s+1]-starts[s]));}
        }
        assert(seen==255);
        if(traces) {
            printf("{\"case\":%u,\"vocabulary\":%u,\"starts\":",kind,width);numbers(out.starts,9);
            printf(",\"nucleus\":");numbers(out.nucleus,out.nucleus_count);printf(",\"groups\":[");
            for(unsigned i=0;i<out.groups;++i) {lie_sampling_group *g=out.group+i;printf("%s{\"count\":%u,\"rows\":%u,\"members\":",i?",":"",g->candidates,g->rows);numbers(g->members,g->count);printf(",\"offsets\":");numbers(g->row_offsets,g->count+1);putchar('}');}
            puts("]}");
        }
        lie_sampling_groups retained=out;
        for(unsigned fault=0;fault<5;++fault) {
            lie_sampling_groups_args bad=a;lie_draft_sampling broken[8];memcpy(broken,sampling,sizeof(broken));
            switch(fault) {case 0:bad.streams=17;break;case 1:bad.source_rows--;break;case 2:bad.starts=(int32_t *)((char *)starts+1);break;
            case 3:bad.sampling=(lie_draft_sampling *)&out;break;default:broken[7].present=2;bad.sampling=broken;break;}
            assert(lie_sampling_groups_plan(&bad,&out,NULL)==LIE_INVALID && !memcmp(&out,&retained,sizeof(out)));
        }
        starts[1]=starts[0];assert(lie_sampling_groups_plan(&a,&out,NULL)==LIE_OK); /* Empty stream rows stay in the original group. */
    }
    if(!traces)puts("Sampling groups: 24 original branch/cohort geometries, empty slices and atomic refusals passed (HOST metadata only)");
    return 0;
}
