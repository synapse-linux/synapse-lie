/* SPDX-License-Identifier: MIT */
#ifndef LIE_INDEXER_QUERY_PAIR_QUALIFICATION_H
#define LIE_INDEXER_QUERY_PAIR_QUALIFICATION_H
#include "lie/qwen_indexer_pair.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Retained fixture names forward to the single owned C17/HIP implementation. */
typedef lie_qwen_indexer_pair_binding lie_indexer_pair_binding;
bool lie_indexer_pair_plan_make(const lie_indexer_pair_binding *, lie_qwen_indexer_plan *);
bool lie_qualify_indexer_query_pair(const lie_indexer_pair_binding *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
