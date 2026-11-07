/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_mark.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    lie_qwen_indexer_pair_request r={2048,260096,512,1536,4,128,4,512,
                                    2050,65600,true,true,true,false};
    const lie_qwen_indexer_pair_request original=r;
    unsigned accepted=0,refused=0;
    /* Every physical corpus frontier and every possible subcall offset, not
     * just the positive example. Adjacent depths/offsets must remain native. */
    for(uint32_t end=2048;end<=264192;end+=2048) {
        r.start=end-2048;
        for(r.first_token=0;r.first_token<2048;++r.first_token) {
            const bool expected=end==262144 && r.first_token==1536;
            assert(lie_qwen_indexer_mark_word_select(&r,true)==expected);
            assert(!lie_qwen_indexer_mark_word_select(&r,false));
            if(expected)++accepted;else ++refused;
        }
    }
#define BAD(field,value) do { r=original;r.field=(value); \
    const lie_qwen_indexer_pair_request before=r; \
    assert(!lie_qwen_indexer_mark_word_select(&r,true)); \
    assert(memcmp(&r,&before,sizeof r)==0);++refused; } while(0)
    BAD(enabled,false);BAD(qualified_target,false);BAD(ordinary_prefill,false);
    BAD(captured,true);BAD(batch_rows,1);BAD(batch_rows,2047);BAD(batch_rows,4096);
    BAD(rows,1);BAD(rows,511);BAD(rows,513);BAD(first_token,0);
    BAD(first_token,1535);BAD(first_token,1537);BAD(first_token,UINT32_MAX);
    BAD(heads,8);BAD(dim,64);BAD(ratio,8);BAD(budget,511);
    BAD(mask_words,2049);BAD(mask_words,2051);BAD(max_blocks,65536);
    BAD(start,260095);BAD(start,260097);BAD(start,UINT32_MAX);
    BAD(start,UINT32_MAX-2047);
#undef BAD
    assert(!lie_qwen_indexer_mark_word_select(NULL,true));++refused;
    assert(!lie_qwen_indexer_mark_word_select(NULL,false));++refused;
    r=original;
    assert(lie_qwen_indexer_mark_word_select(&r,true));
    assert(accepted==1);
    printf("Indexer word policy: %u accepted, %u native; CPU-only\n",accepted,refused);
    return 0;
}
