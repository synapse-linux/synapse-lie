// SPDX-License-Identifier: MIT
// R419-qualified four-query instance of the shared exact scoring body.
// Provenance and the full arithmetic/mark contract are in that implementation.
// Distinct entry names retain unambiguous loaded-module and launch evidence.
#define LIE_INDEXER_FLOAT_CARRY 1
#define LIE_INDEXER_QUERY_REUSE 4
#define LIE_INDEXER_PLAN_MAKE lie_qwen_indexer_float_carry_plan_make
#define IndexerQueryPairScore IndexerQueryFloatCarry4Score
#define lie_hip_qwen_indexer_pair lie_hip_qwen_indexer_float_carry
#include "indexer_query_pair.hip"
