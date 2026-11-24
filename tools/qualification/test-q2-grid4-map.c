/* SPDX-License-Identifier: MIT */
#include "q2-grid4-map.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>
static void whole(uint32_t count) {
    unsigned char *seen=calloc((size_t)count*20,1);
    assert(seen);
    for (uint32_t y=0;y<count;++y) {
        for (uint32_t x=0;x<20;++x) {
            lie_q2_grid4_coordinate c={UINT32_MAX,UINT32_MAX};
            assert(lie_q2_grid4_checked(x,y,count,&c));
            assert(c.feature<20 && c.descriptor<count);
            assert(c.descriptor/4==y/4);
            assert(!seen[(size_t)c.feature*count+c.descriptor]++);
            const uint32_t group=y/4*4,live=count-group<4?count-group:4;
            const uint32_t serial=c.feature*live+c.descriptor-group;
            assert(serial==x+20*(y-group));
        }
    }
    for (size_t i=0;i<(size_t)count*20;++i)assert(seen[i]==1);
    free(seen);
}
int main(void) {
    for (uint32_t n=1;n<=1028;++n)whole(n);
    whole(4095);whole(4096);whole(4097);
    for (uint32_t n=UINT32_MAX-7;n!=0;++n) {
        for (uint32_t offset=1;offset<=8;++offset) {
            const uint32_t y=n-offset;
            for (uint32_t x=0;x<20;++x) {
                lie_q2_grid4_coordinate c;
                assert(lie_q2_grid4_checked(x,y,n,&c));
                assert(c.feature<20 && c.descriptor<n && c.descriptor/4==y/4);
            }
        }
    }
    lie_q2_grid4_coordinate c={11,22},before=c;
    assert(!lie_q2_grid4_checked(0,0,0,&c));assert(!memcmp(&c,&before,sizeof c));
    assert(!lie_q2_grid4_checked(20,0,1,&c));assert(!memcmp(&c,&before,sizeof c));
    assert(!lie_q2_grid4_checked(0,1,1,&c));assert(!memcmp(&c,&before,sizeof c));
    assert(!lie_q2_grid4_checked(UINT32_MAX,0,1,&c));assert(!memcmp(&c,&before,sizeof c));
    assert(!lie_q2_grid4_checked(0,0,1,NULL));
    return 0;
}
