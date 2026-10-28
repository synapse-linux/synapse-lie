/* SPDX-License-Identifier: MIT */
#include "lie/qwen_indexer_reuse.h"

lie_qwen_indexer_reuse lie_qwen_indexer_reuse_plan_make(
    const lie_qwen_indexer_pair_binding *binding,bool enabled,
    lie_qwen_indexer_plan *out) {
    lie_qwen_indexer_plan plan;
    if (!out || !lie_qwen_indexer_float_carry_plan_make(binding,&plan))
        return LIE_QWEN_INDEXER_REUSE_REFUSED;
    const bool wide=enabled && binding->rows==512 &&
        binding->first_token<=1536 && binding->first_token%512==0 &&
        binding->ratio==4 && binding->budget==512 &&
        binding->mask_words==2050 && binding->max_blocks==65600;
    if (wide) plan.score.x=(binding->rows+7u)/8u;
    *out=plan;
    return wide?LIE_QWEN_INDEXER_REUSE_EIGHT:LIE_QWEN_INDEXER_REUSE_FOUR;
}
