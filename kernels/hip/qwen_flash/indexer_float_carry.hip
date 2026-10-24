// SPDX-License-Identifier: MIT
// Exact register-representation specialization of the shared query-pair scorer.
// Provenance and the full arithmetic/mark contract are in that implementation.
// Distinct entry names retain unambiguous loaded-module and launch evidence.
#define LIE_INDEXER_FLOAT_CARRY 1
#define IndexerQueryPairScore IndexerQueryFloatCarryScore
#define lie_hip_qwen_indexer_pair lie_hip_qwen_indexer_float_carry
#include "indexer_query_pair.hip"
