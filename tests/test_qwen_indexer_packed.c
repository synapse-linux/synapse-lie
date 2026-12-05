/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_packed.h"
#include <assert.h>
#include <stdint.h>

int main(void) {
    const uint32_t first = 196608, last = 262144, chunk = 2048;
    const lie_qwen_indexer_pair_request initial = {
        .batch_rows=chunk, .start=first-chunk, .rows=512, .heads=4,
        .dim=128, .ratio=4, .budget=512, .mask_words=2050, .max_blocks=65600,
        .enabled=true, .qualified_target=true, .ordinary_prefill=true
    };
    for (uint32_t end=first-chunk; end<=last+chunk; end+=chunk) {
        lie_qwen_indexer_pair_request request = initial;
        request.start=end-chunk;
        for (request.first_token=0; request.first_token<=2048; request.first_token+=256)
            assert(lie_qwen_indexer_packed_prefill_select(&request) ==
                (end>=first && end<=last && request.first_token<chunk && request.first_token%512==0));
    }

    lie_qwen_indexer_pair_request request = initial;
    request.captured=true;
    assert(!lie_qwen_indexer_packed_prefill_select(&request));
    request=initial;
    request.ordinary_prefill=false;
    assert(!lie_qwen_indexer_packed_prefill_select(&request));
    request=initial;
    request.qualified_target=false;
    assert(!lie_qwen_indexer_packed_prefill_select(&request));
    request=initial;
    request.start++;
    assert(!lie_qwen_indexer_packed_prefill_select(&request));
    request.start=UINT32_MAX;
    assert(!lie_qwen_indexer_packed_prefill_select(&request));
    assert(!lie_qwen_indexer_packed_prefill_select(NULL));

    const size_t native=(size_t)512*65600*sizeof(float);
    const size_t scratch=lie_qwen_indexer_packed_scratch_bytes(512,2050);
    assert(scratch==LIE_QWEN_INDEXER_PACKED_SCRATCH_BYTES);
    assert(lie_qwen_indexer_packed_scratch_bytes(511,2050)==0);
    assert(lie_qwen_indexer_packed_scratch_bytes(512,2049)==0);
    const lie_qwen_indexer_pair_binding valid = {
        .query=(const float *)(uintptr_t)0x100000000ULL,
        .keys=(const void *)(uintptr_t)0x200000000ULL,
        .mask=(uint32_t *)(uintptr_t)0x300000000ULL,
        .scores=(float *)(uintptr_t)0x400000000ULL,
        .position=(const uint32_t *)(uintptr_t)0x500000000ULL,
        .query_bytes=(size_t)512*4*128*sizeof(float),
        .key_bytes=(size_t)65600*128*2,
        .mask_bytes=(size_t)512*2050*sizeof(uint32_t),
        .score_bytes=native, .rows=512, .first_token=1536, .ratio=4,
        .budget=512, .mask_words=2050, .max_blocks=65600
    };
    void *workspace=NULL;
    assert(lie_qwen_indexer_packed_workspace(&valid,first-chunk,native+scratch,&workspace));
    assert((uintptr_t)workspace==(uintptr_t)valid.scores+native);
    void *const selected=workspace;
    assert(!lie_qwen_indexer_packed_workspace(&valid,first-chunk,native+scratch-1,&workspace));
    assert(!lie_qwen_indexer_packed_workspace(&valid,last,native+scratch,&workspace));
    assert(!lie_qwen_indexer_packed_workspace(&valid,first-chunk,native+scratch,NULL));
    lie_qwen_indexer_pair_binding invalid=valid;
    invalid.position=(const uint32_t *)((uintptr_t)valid.scores+native+4);
    assert(!lie_qwen_indexer_packed_workspace(&invalid,first-chunk,native+scratch,&workspace));
    invalid=valid;
    invalid.scores=(float *)((uintptr_t)valid.scores+16);
    assert(!lie_qwen_indexer_packed_workspace(&invalid,first-chunk,native+scratch,&workspace));
    invalid=valid;
    invalid.scores=(float *)(UINTPTR_MAX-31u);
    assert(!lie_qwen_indexer_packed_workspace(&invalid,first-chunk,native+scratch,&workspace));
    assert(workspace==selected);

    lie_qwen_indexer_pair_binding full=valid;
    full.rows=chunk;
    full.first_token=0;
    full.query_bytes*=4;
    full.mask_bytes*=4;
    for (uint32_t end=first;end<=last;end+=chunk) {
        assert(lie_qwen_indexer_packed_chunk_workspace(&full,end-chunk,native+scratch,&workspace));
        assert(workspace==selected);
    }
    assert(!lie_qwen_indexer_packed_chunk_workspace(&full,last,native+scratch,&workspace));
    assert(!lie_qwen_indexer_packed_chunk_workspace(&full,first-chunk,native+scratch-1,&workspace));
    invalid=full;
    invalid.query_bytes--;
    assert(!lie_qwen_indexer_packed_chunk_workspace(&invalid,first-chunk,native+scratch,&workspace));
    invalid=full;
    invalid.mask_bytes--;
    assert(!lie_qwen_indexer_packed_chunk_workspace(&invalid,first-chunk,native+scratch,&workspace));
    invalid=full;
    invalid.first_token=512;
    assert(!lie_qwen_indexer_packed_chunk_workspace(&invalid,first-chunk,native+scratch,&workspace));
    invalid=full;
    invalid.mask=(uint32_t *)((uintptr_t)full.scores-full.mask_bytes+valid.mask_bytes);
    assert(!lie_qwen_indexer_packed_chunk_workspace(&invalid,first-chunk,native+scratch,&workspace));
    invalid=full;
    invalid.position=(const uint32_t *)((uintptr_t)full.query+full.query_bytes-sizeof(uint32_t));
    assert(!lie_qwen_indexer_packed_chunk_workspace(&invalid,first-chunk,native+scratch,&workspace));
    assert(!lie_qwen_indexer_packed_chunk_workspace(&valid,first-chunk,native+scratch,&workspace));
    assert(workspace==selected);
    return 0;
}
