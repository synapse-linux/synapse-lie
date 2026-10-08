/* SPDX-License-Identifier: MIT */
/* C17 packing-family/map layout and ticket rejection. No numerical forward,
 * device access, original weights or HIP initialization. */
#include "../src/models/glm53/gpu_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static unsigned checks;
#define CHECK(x) do{++checks;if(!(x)){fprintf(stderr,"Prepared matrix check failed at %d: %s\n",__LINE__,#x);exit(1);}}while(0)
static void plan(lie_glm53_mmq_plan *p,uint32_t type,uint32_t k,uint32_t m,
    uint32_t t,uint32_t e,uint32_t u,uint32_t unique) {
    CHECK(lie_glm53_mmq_plan_make(type,k,m,t,e,u,unique,0,p,NULL)==LIE_OK);
}
static void refuse(const lie_glm53_mmq_plan *p,uint32_t n,lie_status expected) {
    lie_glm53_mmq_group g,old;memset(&g,0xa5,sizeof(g));old=g;
    CHECK(lie_glm53_mmq_group_make(p,n,&g,NULL)==expected);
    CHECK(!memcmp(&g,&old,sizeof(g)));
}
int main(void) {
    const uint32_t ts[]={1,3,8,9,32,33,255,256,257,2048};
    for(unsigned t=0;t<10;++t) {
        lie_glm53_mmq_routes r;CHECK(lie_glm53_mmq_routes_make(ts[t],288,8,&r,NULL)==LIE_OK);
        CHECK(r.assignments==ts[t]*8 && r.id_blocks==(ts[t]*8+255)/256);
        CHECK(r.ids_src_offset==0 && r.ids_dst_offset>=r.assignments*4u &&
            r.bounds_offset>=r.ids_dst_offset+r.assignments*4u &&
            r.ranks_offset>=r.bounds_offset+289*4u &&
            r.counts_offset>=r.ranks_offset+r.assignments*4u);
        CHECK(r.bytes>=r.counts_offset+(size_t)r.id_blocks*289*4 && r.bytes%256==0);
        for(unsigned i=0;i<4;++i) {
            const uint32_t types[]={8,10,12,16},k=i&1?2048:4096;
            lie_glm53_mmq_plan p;plan(&p,types[i],k,2048,ts[t],288,8,i&1);
            size_t base=(p.packed_bytes+255u)&~(size_t)255u;
            CHECK(p.ids_src_offset==base+r.ids_src_offset &&
                p.ids_dst_offset==base+r.ids_dst_offset &&
                p.bounds_offset==base+r.bounds_offset && p.ranks_offset==base+r.ranks_offset &&
                p.counts_offset==base+r.counts_offset && p.scratch_bytes==base+r.bytes);
        }
    }
    lie_glm53_mmq_plan p[17];const uint32_t type[]={8,12,10,16,8,12};
    for(unsigned i=0;i<6;++i)plan(&p[i],type[i],4096,9+i*64,33,1,1,0);
    lie_glm53_mmq_group g;
    CHECK(lie_glm53_mmq_group_make(p,6,&g,NULL)==LIE_OK && g.count==6 && g.families==3);
    const uint32_t order[]={0,3,4,1,5,2};
    for(unsigned i=0;i<6;++i)CHECK(g.order[i]==order[i]);
    CHECK(g.layout[0]==g.layout[3] && g.layout[0]==g.layout[4] &&
        g.layout[1]==g.layout[5] && g.layout[1]!=g.layout[0] && g.layout[2]!=g.layout[0]);
    CHECK(g.scratch_bytes>=p[0].packed_bytes && g.scratch_bytes%256==0);
    /* Canonical reconstruction ignores caller-provided offsets/extents. */
    p[0].packed_bytes=1;p[0].scratch_bytes=1;p[0].ids_dst_offset=SIZE_MAX;
    CHECK(lie_glm53_mmq_group_make(p,6,&g,NULL)==LIE_OK && g.scratch_bytes>1 &&
        g.plan[0].packed_bytes>1 && g.plan[0].ids_dst_offset==0);
    for(unsigned i=0;i<16;++i)plan(&p[i],i&1?16:8,4096,64,3,288,8,0);
    CHECK(lie_glm53_mmq_group_make(p,16,&g,NULL)==LIE_OK && g.families==1 && g.count==16);
    for(unsigned i=0;i<16;++i)CHECK(g.order[i]==i);
    refuse(p,0,LIE_INVALID);refuse(p,17,LIE_INVALID);refuse(NULL,1,LIE_INVALID);
    CHECK(lie_glm53_mmq_group_make(p,1,NULL,NULL)==LIE_INVALID);
    plan(&p[1],16,2048,64,3,288,8,0);refuse(p,2,LIE_INVALID);
    plan(&p[1],16,4096,64,4,288,8,0);refuse(p,2,LIE_INVALID);
    plan(&p[1],16,4096,64,3,287,8,0);refuse(p,2,LIE_INVALID);
    plan(&p[1],16,4096,64,3,288,7,0);refuse(p,2,LIE_INVALID);
    plan(&p[1],16,4096,64,3,288,8,1);refuse(p,2,LIE_INVALID);
    p[1]=p[0];p[1].type=13;refuse(p,2,LIE_UNSUPPORTED);
    p[1]=p[0];p[1].columns=128;refuse(p,2,LIE_INVALID);
    p[1]=p[0];p[1].tokens=2049;refuse(p,2,LIE_INVALID);
    lie_glm53_mmq_routes r,old;memset(&r,0xa5,sizeof(r));old=r;
    const uint32_t bad[][3]={{0,288,8},{2049,288,8},{1,1,1},{1,289,8},{1,288,0},{1,288,9},{1,2,3}};
    for(unsigned i=0;i<7;++i) {
        CHECK(lie_glm53_mmq_routes_make(bad[i][0],bad[i][1],bad[i][2],&r,NULL)==LIE_INVALID);
        CHECK(!memcmp(&r,&old,sizeof(r)));
    }
    CHECK(lie_glm53_mmq_routes_make(1,288,8,NULL,NULL)==LIE_INVALID);
    /* Production wrapper calls this same C17 guard. It does not confer GPU
     * admission or prove the actual wrapper has run on a device. */
    lie_glm53_gpu *a=malloc(1),*b=malloc(1);CHECK(a && b);
    lie_glm53_gpu_routes_ticket ticket={a,7};
    CHECK(lie_glm53_routes_ticket_valid(a,&ticket,7,1));
    CHECK(!lie_glm53_routes_ticket_valid(a,&ticket,7,0));
    CHECK(!lie_glm53_routes_ticket_valid(a,&ticket,8,1));
    CHECK(!lie_glm53_routes_ticket_valid(b,&ticket,7,1));
    CHECK(!lie_glm53_routes_ticket_valid(NULL,&ticket,7,1));
    CHECK(!lie_glm53_routes_ticket_valid(a,NULL,7,1));
    ticket.epoch=0;CHECK(!lie_glm53_routes_ticket_valid(a,&ticket,0,1));
    free(a);free(b);
    printf("CPU prepared matrix fixture: %u checks pass; no GPU or numerical forward\n",checks);
    return 0;
}
