/* SPDX-License-Identifier: MIT */
#include "q2-reuse4-map.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint64_t coordinates;
static bool expected_reuse(const int32_t *tiles,uint32_t group,uint32_t live) {
    for(uint32_t a=0;a<live;++a)
        for(uint32_t b=a+1;b<live;++b)
            if(((uint32_t)tiles[group+a]&65535)==((uint32_t)tiles[group+b]&65535))
                return true;
    return false;
}
static void whole(const int32_t *tiles,uint32_t n) {
    unsigned char *seen=calloc((size_t)n*20,1);assert(seen);
    for(uint32_t y=0;y<n;++y)for(uint32_t x=0;x<20;++x){
        const uint32_t group=y/4*4,live=n-group<4?n-group:4;
        const bool reuse=expected_reuse(tiles,group,live);
        assert(lie_q2_reuse4_group(tiles,group,live)==reuse);
        lie_q2_grid4_coordinate c={UINT32_MAX,UINT32_MAX};
        assert(lie_q2_reuse4_checked(x,y,n,tiles,&c));
        assert(c.feature<20 && c.descriptor<n && c.descriptor/4==y/4);
        if(reuse){
            const uint32_t serial=x+20*(y-group);
            assert(c.feature==serial/live && c.descriptor==group+serial%live);
        }else assert(c.feature==x && c.descriptor==y);
        assert(!seen[(size_t)c.feature*n+c.descriptor]++);++coordinates;
    }
    for(size_t i=0;i<(size_t)n*20;++i)assert(seen[i]==1);
    free(seen);
}
int main(void) {
    /* Every equality partition, high token-offset bits varied independently. */
    for(uint32_t bits=0;bits<256;++bits)for(uint32_t n=1;n<=4;++n){
        int32_t *t=malloc(n*sizeof(*t));assert(t);
        for(uint32_t i=0;i<n;++i)t[i]=(int32_t)(((bits>>(i*2))&3)|((37+i*941)<<16));
        whole(t,n);free(t);
    }
    /* All tail lengths, non-adjacent reuse, mixed groups and arbitrary order. */
    for(uint32_t n=1;n<=1028;++n){
        int32_t *t=malloc(n*sizeof(*t));assert(t);
        for(uint32_t i=0;i<n;++i)t[i]=(int32_t)(((i*17+i/3)%23)|((i*19%32768)<<16));
        whole(t,n);
        for(uint32_t i=0;i<n;++i)t[i]=(int32_t)(((i/2)%17)|((i*53%32768)<<16));
        whole(t,n);free(t);
    }
    for(uint32_t n=4095;n<=4097;++n){
        int32_t *t=malloc(n*sizeof(*t));assert(t);
        for(uint32_t i=0;i<n;++i)t[i]=(int32_t)((i%65536)|((i*13%32768)<<16));
        whole(t,n);free(t);
    }
    const int32_t t[]={0,1,2,3};lie_q2_grid4_coordinate c={11,22},before=c;
    assert(!lie_q2_reuse4_checked(0,0,0,t,&c));
    assert(!lie_q2_reuse4_checked(20,0,4,t,&c));
    assert(!lie_q2_reuse4_checked(0,4,4,t,&c));
    assert(!lie_q2_reuse4_checked(0,0,4,NULL,&c));
    assert(!lie_q2_reuse4_checked(0,0,4,t,NULL));
    assert(!memcmp(&c,&before,sizeof c));
    printf("reuse4_coordinates=%llu; exhaustive_partitions_and_all_tails_pass\n",(unsigned long long)coordinates);
    return 0;
}
