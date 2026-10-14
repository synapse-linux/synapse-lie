/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_ATTN_TILE_FIXTURE_H
#define LIE_TEST_ATTN_TILE_FIXTURE_H
#include "attn_block_fixture.h"
/* Replace only row-dependent temporary storage; keep full QKV preparation,
 * attention output and wide projections. The allocator owns all returned spans. */
static void lie_test_attn_tile(lie_cuda_attn_block_args *a,unsigned tile,
                               lie_cuda_span (*alloc)(size_t),void (*release)(lie_cuda_span)) {
    unsigned rows=a->prep.rows;assert(tile && tile<=rows && tile<=256);
    lie_cuda_span *p[45];lie_test_attn_block_spans(a,p);
    const unsigned temporary[]={18,20,21,22,23,24,25,26,27,29,30};
    for(unsigned i=0;i<sizeof(temporary)/sizeof(*temporary);++i) {
        lie_cuda_span *s=p[temporary[i]];size_t bytes=(size_t)(s->bytes/rows)*tile;
        release(*s);*s=alloc(bytes);
    }
    a->tile_rows=tile;a->tile_control=alloc(8);
    a->index.rows=a->selection.rows=a->attention.rows=tile;
    a->index.position=a->selection.position=a->attention.position=(lie_cuda_span){a->tile_control.data,4};
    a->gate.upstream_status=(lie_cuda_span){(char*)a->tile_control.data+4,4};
    a->selection.scores=a->index.scores;
    a->attention.ids=a->selection.ids;a->attention.counts=a->selection.counts;
    a->attention.sparse=a->selection.sparse;a->attention.selection_status=a->selection.status;
}
#endif
