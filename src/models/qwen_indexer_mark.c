/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_mark.h"

bool lie_qwen_indexer_mark_word_select(const lie_qwen_indexer_pair_request *r,
                                       bool requested) {
    return requested && lie_qwen_indexer_float_carry_select(r) &&
        (uint64_t)r->start + r->batch_rows == 262144 &&
        r->first_token == 1536;
}
