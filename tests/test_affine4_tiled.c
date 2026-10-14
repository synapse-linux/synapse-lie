/* SPDX-License-Identifier: MIT */
/* Byte-layout/bounds fixture only; no CPU numerical inference. */
#include "lie/weights.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    lie_error e={{0}};lie_affine4_layout raw,tiled;
    assert(lie_affine4_plan(65,64,0,&raw,&e)==LIE_OK && lie_affine4_tiled_plan(65,64,&tiled,&e)==LIE_OK);
    assert(raw.bytes==2600 && tiled.padded_rows==128 && tiled.words_bytes==4096 && tiled.bytes==4616);
    unsigned char *r=malloc(raw.bytes+2),*t=malloc(tiled.bytes+2),*src=r+1,*dst=t+1;assert(r&&t);
    memset(r,0x5a,raw.bytes+2);memset(t,0x5a,tiled.bytes+2);
    for(size_t i=0;i<raw.bytes;++i)src[i]=(unsigned char)(i*17+(i/11));
    unsigned char *saved=malloc(raw.bytes);assert(saved);memcpy(saved,src,raw.bytes);
    assert(lie_affine4_pack_tiled(65,64,src,raw.bytes,dst,tiled.bytes,&e)==LIE_OK);
    /* Fixed independent golden boundary offsets: first/second K group and
     * last/first row across the64-row tile, rather than a cloned pack loop. */
    const size_t from[]={0,16,32,48,2016,2032,2048,2064};
    const size_t to[]={0,1024,16,1040,1008,2032,2048,3072};
    for(unsigned i=0;i<8;++i)assert(!memcmp(dst+to[i],src+from[i],16));
    const size_t pfrom[]={0,2,4,6,252,254,256,258};
    const size_t pto[]={0,130,2,132,126,256,128,258};
    for(unsigned i=0;i<8;++i) {
        assert(!memcmp(dst+tiled.scales_offset+pto[i],src+raw.scales_offset+pfrom[i],2));
        assert(!memcmp(dst+tiled.biases_offset+pto[i],src+raw.biases_offset+pfrom[i],2));
    }
    for(size_t i=2064;i<3072;++i)assert(!dst[i]);
    for(size_t i=3088;i<4096;++i)assert(!dst[i]);
    assert(!memcmp(src,saved,raw.bytes) && r[0]==0x5a && r[raw.bytes+1]==0x5a && t[0]==0x5a && t[tiled.bytes+1]==0x5a);
    memset(dst,0xa5,tiled.bytes);
    assert(lie_affine4_pack_tiled(65,64,src,raw.bytes-1,dst,tiled.bytes,&e)==LIE_BUFFER_SMALL);
    assert(lie_affine4_pack_tiled(65,64,src,raw.bytes,dst,tiled.bytes-1,&e)==LIE_BUFFER_SMALL);
    assert(lie_affine4_pack_tiled(65,64,src,raw.bytes,src,raw.bytes,&e)==LIE_BUFFER_SMALL);
    assert(lie_affine4_pack_tiled(65,64,dst,tiled.bytes,dst,tiled.bytes,&e)==LIE_INVALID);
    assert(lie_affine4_pack_tiled(65,64,NULL,raw.bytes,dst,tiled.bytes,&e)==LIE_INVALID);
    for(size_t i=0;i<tiled.bytes;++i)assert(dst[i]==0xa5);
    lie_affine4_layout before=tiled;
    assert(lie_affine4_tiled_plan(UINT32_MAX,32,&tiled,&e)==LIE_INVALID);
    assert(lie_affine4_tiled_plan(0,32,&tiled,&e)==LIE_INVALID);
    assert(lie_affine4_tiled_plan(1,31,&tiled,&e)==LIE_INVALID);
    assert(!memcmp(&tiled,&before,sizeof(tiled)));
    assert(lie_affine4_tiled_plan(1,32,&tiled,&e)==LIE_OK && tiled.padded_rows==64 && tiled.bytes==1028);
    assert(lie_affine4_tiled_plan(1,32,NULL,&e)==LIE_INVALID);
    free(saved);free(r);free(t);return 0;
}
