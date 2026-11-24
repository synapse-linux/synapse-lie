/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q8_weight_tile.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Independent inverse addresses each tile's scale prefix/code slab. It never
 * calls the production forward mapper or converts a half to floating point. */
static bool inverse_matches(const unsigned char *source,const unsigned char *mirror,
                            size_t blocks) {
    for (size_t tile=0;tile<(blocks+7)/8;++tile)
        for (unsigned within=0;within<8 && tile*8+within<blocks;++within) {
            const unsigned char *s=source+(tile*8+within)*34;
            const unsigned char *m=mirror+tile*272;
            if (memcmp(s,m+within*2,2) || memcmp(s+2,m+16+within*32,32)) return false;
        }
    return true;
}
static size_t check_layout(size_t blocks) {
    enum { GUARD=16 };
    lie_qwen_q8_weight_tile_plan p;
    assert(lie_qwen_q8_weight_tile_plan_make(blocks,SIZE_MAX,&p));
    assert(lie_qwen_q8_weight_tile_plan_valid(&p) && p.source_bytes==blocks*34);
    unsigned char *source=malloc(p.source_bytes),*allocation=malloc(p.mirror_bytes+2*GUARD);
    unsigned char *seen=calloc(p.mirror_bytes,1);
    assert(source && allocation && seen);
    memset(allocation,0xa5,p.mirror_bytes+2*GUARD);
    unsigned char *mirror=allocation+GUARD;
    for (size_t b=0;b<blocks;++b) {
        source[b*34]=(unsigned char)b;source[b*34+1]=(unsigned char)(b>>8);
        for (unsigned j=0;j<32;++j) source[b*34+2+j]=(unsigned char)(b*131+j*17);
        const size_t scale=lie_q8_weight_tile_scale_byte(b);
        assert(scale+2<=p.mirror_bytes);
        for (unsigned j=0;j<2;++j) {
            assert(!seen[scale+j]++);mirror[scale+j]=source[b*34+j];
        }
        for (unsigned word=0;word<8;++word) {
            const size_t code=lie_q8_weight_tile_code_byte(b,word);
            assert(code%4==0 && code+4<=p.mirror_bytes);
            for (unsigned j=0;j<4;++j) {
                assert(!seen[code+j]++);mirror[code+j]=source[b*34+2+word*4+j];
            }
        }
    }
    assert(inverse_matches(source,mirror,blocks));
    for (unsigned i=0;i<GUARD;++i)
        assert(allocation[i]==0xa5 && mirror[p.mirror_bytes+i]==0xa5);
    size_t used=0;
    for (size_t i=0;i<p.mirror_bytes;++i) {
        used+=seen[i];if (!seen[i]) assert(mirror[i]==0xa5);
    }
    assert(used==p.source_bytes);
    mirror[lie_q8_weight_tile_code_byte(blocks-1,7)]^=1;
    assert(!inverse_matches(source,mirror,blocks));
    free(seen);free(allocation);free(source);
    return used;
}
int main(void) {
    const size_t cases[]={1,7,8,9,255,256,257,65536};
    size_t mapped=0;
    for (unsigned i=0;i<sizeof cases/sizeof cases[0];++i) mapped+=check_layout(cases[i]);
    lie_qwen_q8_weight_tile_plan p,after,before;
    memset(&before,0x6b,sizeof before);
    const size_t bad[]={0,SIZE_MAX,(size_t)UINT32_MAX+1};
    for (unsigned i=0;i<sizeof bad/sizeof bad[0];++i) {
        after=before;assert(!lie_qwen_q8_weight_tile_plan_make(bad[i],SIZE_MAX,&after));
        assert(memcmp(&after,&before,sizeof before)==0);
    }
    assert(!lie_qwen_q8_weight_tile_plan_make(8,SIZE_MAX,NULL));
    assert(lie_qwen_q8_weight_tile_plan_make(65536,SIZE_MAX,&p));
    after=before;
    assert(!lie_qwen_q8_weight_tile_plan_make(65536,p.mirror_bytes-1,&after));
    assert(memcmp(&after,&before,sizeof before)==0);
    for (unsigned i=0;i<6;++i) {
        after=p;
        switch(i) {case 0:++after.abi_version;break;case 1:--after.blocks;break;
          case 2:++after.tiles;break;case 3:--after.pack_grid;break;
          case 4:--after.source_bytes;break;default:--after.mirror_bytes;break;}
        assert(!lie_qwen_q8_weight_tile_plan_valid(&after));
    }
    assert(!lie_qwen_q8_weight_tile_plan_valid(NULL));
    for (unsigned m=13312;m<=16384;m+=3072) {
        assert(lie_qwen_q8_weight_tile_plan_make((size_t)m*80,SIZE_MAX,&p));
        assert(p.source_bytes==p.mirror_bytes && p.mirror_bytes==(size_t)m*2720);
    }
    printf("{\"GPU_used\":false,\"layout_cases\":8,\"all_scale_bits_copied\":65536,\"all_signed_codes_covered\":256,\"mapped_bytes\":%zu,\"partial_tiles_and_guards\":true,\"independent_inverse\":true}\n",mapped);
}
