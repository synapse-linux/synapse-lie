// SPDX-License-Identifier: MIT
// Same four-query numerical body as the measured selected scorer. Its existing
// provenance and license are retained in indexer_query_pair.hip. The private
// model comparison must independently verify this compiled function against
// the selected object; source inclusion alone is not that verification.
#define LIE_INDEXER_SCORE_ONLY 1
#include "indexer_float_carry.hip"
#include "lie/qwen_indexer_mark.h"

namespace lie::qwen_hip::indexer_word {
// Link the qualified R830 word-mark object without copying its numerical body.
__global__ void IndexerWordMarkKernel(std::uint32_t*,const float*,
    const std::uint32_t*,std::uint32_t,std::uint32_t,std::uint32_t,
    std::uint32_t,std::uint32_t);
}
#include "indexer_word_model_entry.inc"
