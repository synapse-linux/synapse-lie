/* SPDX-License-Identifier: MIT */
#include "lie/qwen_mtp_cache.h"
#include <assert.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

static void refuse(lie_qwen_mtp_cache_request r) {
    lie_qwen_mtp_cache_plan p;
    memset(&p, 0xa5, sizeof(p));
    const lie_qwen_mtp_cache_plan saved = p;
    assert(!lie_qwen_mtp_cache_plan_make(&r, &p));
    assert(!memcmp(&p, &saved, sizeof(p)));
}

int main(void) {
    lie_qwen_mtp_kv_view view = {0};
    for (unsigned n = 0; n <= 9; ++n) {
        assert(lie_qwen_mtp_batch_kv_view(n,true,2560,13312,6144,512,&view) ==
               (n >= 2 && n <= 8));
    }
    assert(view.rows == 1024 && view.offset_bytes == 33423360);
    assert(!lie_qwen_mtp_batch_kv_view(8,false,2560,13312,6144,512,&view));
    assert(!lie_qwen_mtp_batch_kv_view(8,true,2560,13311,6144,512,&view));
    assert(!lie_qwen_mtp_batch_kv_view(8,true,2559,13312,6144,512,&view));
    assert(!lie_qwen_mtp_batch_kv_view(8,true,2560,13312,6143,513,&view));
    assert(!lie_qwen_mtp_batch_kv_view(8,true,2560,13312,6144,512,NULL));
    assert(view.rows == 1024 && view.offset_bytes == 33423360);
    assert(lie_qwen_mtp_cache_can_export(8192,8192,0,false));
    assert(!lie_qwen_mtp_cache_can_export(8192,8192,1,true));
    assert(!lie_qwen_mtp_cache_can_export(8192,8193,2,true));
    assert(!lie_qwen_mtp_cache_can_export(8192,8191,0,true));
    assert(!lie_qwen_mtp_cache_can_export(8192,8190,1,true));
    assert(lie_qwen_mtp_cache_can_export(8192,8191,1,true));
    assert(lie_qwen_mtp_cache_can_export(8192,8190,2,true));
    assert(!lie_qwen_mtp_cache_can_export(1,0,UINT32_MAX,true));
    unsigned cases = 0;
    uint32_t scratch_rows = 0;
    assert(lie_qwen_mtp_hidden_scratch_rows(2048,4,&scratch_rows) && scratch_rows==8192);
    assert(lie_qwen_mtp_hidden_scratch_rows(33,4,&scratch_rows) && scratch_rows==136);
    assert(lie_qwen_mtp_hidden_scratch_rows(1,4,&scratch_rows) && scratch_rows==8);
    const uint32_t saved_rows = scratch_rows;
    assert(!lie_qwen_mtp_hidden_scratch_rows(UINT32_MAX,4,&scratch_rows));
    assert(!lie_qwen_mtp_hidden_scratch_rows(INT32_MAX,1,&scratch_rows));
    assert(!lie_qwen_mtp_hidden_scratch_rows(2048,0,&scratch_rows));
    assert(!lie_qwen_mtp_hidden_scratch_rows(0,4,&scratch_rows));
    assert(!lie_qwen_mtp_hidden_scratch_rows(2048,4,NULL));
    assert(scratch_rows==saved_rows);
    /* Every segmentation builds the same logical KV frontier. Cache-only
     * success must not enable recursive hidden input. No numeric GPU claim. */
    for (uint32_t total = 1; total <= 65; ++total) {
        for (uint32_t chunk = 1; chunk <= 33; ++chunk) {
            uint32_t pos = 0, blocks = 0;
            while (pos < total) {
                uint32_t n = total-pos < chunk ? total-pos : chunk;
                lie_qwen_mtp_cache_request r = {
                    .rows=n, .max_batch=33, .hidden_capacity=65,
                    .position=pos, .max_context=256, .pooled_blocks=blocks,
                    .compress_ratio=4, .hidden_row=(int32_t)pos, .kv_only=true};
                lie_qwen_mtp_cache_plan p;
                assert(lie_qwen_mtp_cache_plan_make(&r,&p));
                assert(p.next_position==pos+n && !p.residual_after_success);
                assert(p.pool_blocks==p.complete_blocks-blocks);
                pos=p.next_position; blocks=p.complete_blocks; ++cases;
            }
            assert(pos==total && blocks==total/4);
        }
    }
    lie_qwen_mtp_cache_request r = {
        .rows=1, .max_batch=2048, .hidden_capacity=8, .position=33,
        .max_context=4096, .pooled_blocks=8, .compress_ratio=4, .hidden_row=-1};
    refuse(r);                        /* cache-only carry is stale */
    r.hidden_row=0;
    lie_qwen_mtp_cache_plan p;
    assert(lie_qwen_mtp_cache_plan_make(&r,&p) && p.residual_after_success);
    r.position=p.next_position; r.residual_valid=p.residual_after_success;
    r.hidden_row=-1; r.token_output=true;
    assert(lie_qwen_mtp_cache_plan_make(&r,&p)); /* now recursion is legal */
    r.kv_only=true; refuse(r);
    r.hidden_row=0; refuse(r);          /* KV-only cannot emit a head */
    r.token_output=false; r.candidates_output=true; refuse(r);
    r.candidates_output=false; r.trace_output=true; refuse(r);
    r.trace_output=false;
    assert(lie_qwen_mtp_cache_plan_make(&r,&p) && !p.residual_after_success);
    r.hidden_row=INT32_MAX; refuse(r);
    r.hidden_row=-2; refuse(r);
    r.hidden_row=7; r.rows=2; refuse(r);
    r.hidden_row=0; r.rows=2049; refuse(r);
    r.rows=0; refuse(r);
    r.rows=1; r.position=UINT32_MAX; r.max_context=UINT32_MAX; refuse(r);
    r.position=0; r.pooled_blocks=1; refuse(r);
    r.pooled_blocks=0; r.compress_ratio=0; refuse(r);
    r.compress_ratio=4; r.hidden_row=-1; r.kv_only=false; refuse(r);
    for (uint32_t pos=0;pos<64;++pos) {
        assert(!lie_qwen_mtp_residual_after_rewind(false,pos,pos));
        assert(lie_qwen_mtp_residual_after_rewind(true,pos,pos)==(pos!=0));
        assert(!lie_qwen_mtp_residual_after_rewind(true,pos,pos+1));
        if(pos) assert(!lie_qwen_mtp_residual_after_rewind(true,pos,pos-1));
        assert(lie_qwen_mtp_residual_snapshot_valid(true,pos,0));
        assert(lie_qwen_mtp_residual_snapshot_valid(true,pos,1)==(pos!=0));
        assert(!lie_qwen_mtp_residual_snapshot_valid(true,pos,2));
        assert(!lie_qwen_mtp_residual_snapshot_valid(false,pos,1));
        assert(lie_qwen_mtp_residual_snapshot_valid(false,pos,0)==(pos==0));
    }
    puts("MTP cache segmentation, recursive-state admission, rewind and snapshot contracts passed; CPU only");
    printf("Segment transitions checked: %u\n",cases);
    return 0;
}
