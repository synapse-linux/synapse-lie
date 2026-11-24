// SPDX-License-Identifier: MIT
// Shared normal/private module over the single original F32 scoring body.
#if defined(LIE_QWEN_INDEXER_REUSE8_NORMAL) && LIE_QWEN_INDEXER_REUSE8_NORMAL && \
    defined(LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC) && LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC
#error "Select normal delivery or private comparison, not both"
#endif
#if !(defined(LIE_QWEN_INDEXER_REUSE8_NORMAL) && LIE_QWEN_INDEXER_REUSE8_NORMAL) && \
    !(defined(LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC) && LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC)
#error "The shared indexer requires an explicit normal or diagnostic build"
#endif
#include "lie/qwen_indexer_reuse.h"
#include "lie/kernel_plan.h"
#include <cstdlib>
#define LIE_INDEXER_SCORE_ONLY 1
#define LIE_INDEXER_FLOAT_CARRY 1
#define LIE_INDEXER_QUERY_REUSE 4
#define IndexerQueryPairScore IndexerQueryFloatCarry4Score
#include "indexer_query_pair.hip"
#undef IndexerQueryPairScore
#undef LIE_INDEXER_QUERY_REUSE
#define LIE_INDEXER_QUERY_REUSE 8
#define IndexerQueryPairScore IndexerQueryFloatCarry8Score
#include "indexer_query_pair.hip"
#undef IndexerQueryPairScore
#undef LIE_INDEXER_QUERY_REUSE
#undef LIE_INDEXER_FLOAT_CARRY
#undef LIE_INDEXER_SCORE_ONLY
#include "indexer_reuse_model_entry.inc"
