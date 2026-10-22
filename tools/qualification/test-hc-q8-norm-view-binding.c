/* SPDX-License-Identifier: MIT */
#include "hc-q8-norm-view-probe.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    lie_hqv_binding b = {.rows=2048};
    for (unsigned i=0; i<LIE_HQV_COUNT; ++i)
        b.span[i]=(lie_hqv_span){(void *)((uintptr_t)0x10000000*(i+1)),0x10000000};
    assert(lie_hqv_valid(&b));
    unsigned refused=0;
    for (unsigned i=0; i<LIE_HQV_COUNT; ++i) {
        lie_hqv_binding x=b; x.span[i].data=NULL; assert(!lie_hqv_valid(&x)); ++refused;
        x=b; x.span[i].bytes=1; assert(!lie_hqv_valid(&x)); ++refused;
        x=b; x.span[i].data=(char *)x.span[i].data+1; assert(!lie_hqv_valid(&x)); ++refused;
        x=b; x.span[i].data=(void *)(UINTPTR_MAX-15); assert(!lie_hqv_valid(&x)); ++refused;
        for (unsigned j=0; j<i; ++j) {
            x=b; x.span[i].data=x.span[j].data;
            if(i==LIE_HQV_NEXT && j==LIE_HQV_INJECT) {
                assert(lie_hqv_valid(&x));
                x.span[i].data=(char *)x.span[j].data+16;
            }
            assert(!lie_hqv_valid(&x)); ++refused;
        }
    }
    assert(!lie_hqv_valid(NULL));
    b.rows=95; assert(!lie_hqv_valid(&b)); b.rows=2050; assert(!lie_hqv_valid(&b));
    for (unsigned n=96; n<=2049; ++n) { b.rows=n; assert(lie_hqv_valid(&b)); }
    printf("HC Q8 norm view: %u malformed spans refused, all admitted row counts checked\n",refused);
}
