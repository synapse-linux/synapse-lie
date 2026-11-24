/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_pair.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    lie_qwen_indexer_pair_request r={2048,6144,512,0,4,128,4,512,2050,65600,
                                    true,true,true,false};
    unsigned accepted=0, refused=0, carry_accepted=0;
    /* Exhaust the supported 2048-row corpus sequence through128K. Every
     * scoring chunk must choose consistently within its parent call. The carry
     * instance extends the same shape guard through the qualified 256K end. */
    for (uint32_t end=2048;end<=264192;end+=2048) {
        r.start=end-2048;
        for (r.first_token=0;r.first_token<2048;r.first_token+=512) {
            const bool eligible=end>=8192 && end<=32768;
            assert(lie_qwen_indexer_pair_select(&r)==eligible);
            const bool carry_eligible=end>=8192 && end<=262144;
            assert(lie_qwen_indexer_float_carry_select(&r)==carry_eligible);
            if (carry_eligible) ++carry_accepted;
            if (eligible) ++accepted; else ++refused;
        }
    }
    r.start=6144;r.first_token=0;
    const lie_qwen_indexer_pair_request original=r;
#define BAD(field,value) do { r=original;r.field=(value); \
    assert(!lie_qwen_indexer_pair_select(&r)); \
    assert(!lie_qwen_indexer_float_carry_select(&r));++refused; } while (0)
    BAD(enabled,false);BAD(qualified_target,false);BAD(ordinary_prefill,false);
    BAD(captured,true);BAD(batch_rows,1);BAD(batch_rows,2047);BAD(batch_rows,4096);
    BAD(rows,1);BAD(rows,511);BAD(rows,513);BAD(first_token,2048);BAD(first_token,1537);
    BAD(heads,8);BAD(dim,256);BAD(ratio,8);BAD(budget,2048);
    BAD(mask_words,2049);BAD(mask_words,2051);BAD(max_blocks,65536);
    BAD(start,6143);BAD(start,260097);BAD(start,UINT32_MAX);
#undef BAD
    assert(!lie_qwen_indexer_pair_select(NULL));++refused;
    assert(!lie_qwen_indexer_float_carry_select(NULL));
    r=original;r.start=30721;
    assert(!lie_qwen_indexer_pair_select(&r));
    assert(lie_qwen_indexer_float_carry_select(&r));
    /* No state is latched across contexts: returning to a qualified prefix
     * after a long-context/singleton/graph request must work again. */
    r=original;assert(lie_qwen_indexer_pair_select(&r));
    r.start=131072;assert(!lie_qwen_indexer_pair_select(&r));
    assert(lie_qwen_indexer_float_carry_select(&r));
    r.captured=true;assert(!lie_qwen_indexer_float_carry_select(&r));
    r=original;r.start=260096;
    assert(lie_qwen_indexer_float_carry_select(&r));
    r=original;assert(lie_qwen_indexer_pair_select(&r));
    assert(lie_qwen_indexer_float_carry_select(&r));
    printf("Indexer selector: %u paired, %u native, %u carry; CPU-only\n",
           accepted,refused,carry_accepted);
    return 0;
}
