/* SPDX-License-Identifier: MIT */
/* C17 packing-family/map layout and ticket rejection. No numerical forward,
 * device access, original weights or HIP initialization. */
#include "../src/models/glm53/gpu_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "glm53_mmq_reference.h"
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
    /* Hand-derived operator/reference cases, no HIP initialization. */
    CHECK(mmq_test_half_round(1.0+1.0/2048)==1.0);
    CHECK(mmq_test_half_round(1.0+3.0/2048)==1.0+2.0/1024);
    CHECK(mmq_test_half_round(ldexp(1.0,-25))==0);
    CHECK(mmq_test_half_round(3*ldexp(1.0,-25))==ldexp(1.0,-23));
    CHECK(mmq_test_half_round(65519)==65504 && isinf(mmq_test_half_round(65520)));
    CHECK(signbit(mmq_test_half_round(-ldexp(1.0,-25))));
    unsigned char affine_w[144]={0},packed[288]={0};
    for(unsigned block=0;block<2;++block) {
        unsigned char *a=packed+144*block;
        for(unsigned i=0;i<128;++i)a[16+i]=1;
        a[1]=a[3]=0x3c; /* two half d64 values:1 */
        for(unsigned i=2;i<8;++i)a[2*i+1]=0x48; /* original sums16:8 */
    }
    memset(affine_w,0x21,16);memset(affine_w+16,0xff,64);
    affine_w[81]=0x3c;affine_w[83]=0x38; /* weight d1,min0.5 */
    /* Each128: six(48-8) plus two(48-16), twice =608.
     * Naive dequantized-weight/quantized-x would incorrectly predict512. */
    CHECK(mmq_test_affine_dot(affine_w,10,256,packed,0,1)==608);
    memset(affine_w,0,sizeof(affine_w));affine_w[1]=0x3c;affine_w[3]=0x38;
    memset(affine_w+4,1,4);memset(affine_w+8,2,4);
    memset(affine_w+12,0x21,4);memset(affine_w+16,0x33,128);
    for(unsigned block=0;block<2;++block) {
        unsigned char *a=packed+144*block;
        memset(a,0,16);
        for(unsigned i=0;i<4;++i){a[4*i+1]=0x3c;a[4*i+3]=0x48;}
    }
    /* Eight(3*32 -1*8)=704, distinct from the naive512. */
    CHECK(mmq_test_affine_dot(affine_w,12,256,packed,0,1)==704);
    lie_glm53_mmq_routes manual;
    CHECK(lie_glm53_mmq_routes_make(4,3,2,&manual,NULL)==LIE_OK);
    unsigned char *manual_map=malloc(manual.bytes);CHECK(manual_map);
    const int32_t ids[]={2,0,-1,1,3,2,1,-5};
    const int32_t src[]={0,0,0,1,3,0,2,0},dst[]={0,0,1,3,6,0,5,0};
    const int32_t bounds[]={2,3,5,7},ranks[]={0,0,-1,0,-1,1,1,-1};
    int32_t inverse[8];const int32_t expected_inverse[]={5,2,-1,3,-1,6,4,-1};
    CHECK(mmq_test_routes(&manual,ids,0,manual_map,inverse));
    CHECK(!memcmp(manual_map+manual.ids_src_offset,src,sizeof(src)));
    CHECK(!memcmp(manual_map+manual.ids_dst_offset,dst,sizeof(dst)));
    CHECK(!memcmp(manual_map+manual.bounds_offset,bounds,sizeof(bounds)));
    CHECK(!memcmp(manual_map+manual.ranks_offset,ranks,sizeof(ranks)));
    CHECK(!memcmp(inverse,expected_inverse,sizeof(inverse)));
    CHECK(mmq_test_routes(&manual,ids,1,manual_map,NULL));
    CHECK(!memcmp(manual_map+manual.ids_src_offset,dst,sizeof(dst)));
    free(manual_map);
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
    CHECK(lie_glm53_mmq_routes_make(4096,288,8,&r,NULL)==LIE_OK && r.assignments==32768);
    memset(&r,0xa5,sizeof(r));old=r;
    const uint32_t bad[][3]={{0,288,8},{4097,288,8},{1,1,1},{1,289,8},{1,288,0},{1,288,9},{1,2,3}};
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
    printf("CPU prepared matrix fixture: %u checks pass; no GPU or model forward\n",checks);
    return 0;
}
