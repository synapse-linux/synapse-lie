/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_INDEXER_WORD_LAUNCH_H
#define LIE_QUALIFY_INDEXER_WORD_LAUNCH_H
#include "lie/qwen_indexer_pair.h"
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
enum lie_indexer_word_role { LIE_INDEXER_WORD_UNKNOWN=0, LIE_INDEXER_WORD_SCORE=1,
    LIE_INDEXER_WORD_NATIVE=2, LIE_INDEXER_WORD_CANDIDATE=3 };
enum lie_indexer_word_action { LIE_INDEXER_WORD_REFUSE=0,
    LIE_INDEXER_WORD_FORWARD=1, LIE_INDEXER_WORD_REPLACE=2 };
typedef struct {
    uintptr_t function,stream;
    uint32_t grid[3],block[3];
    size_t shared;
    const float *query;
    const void *keys;
    uint32_t *mask;
    float *scores;
    const uint32_t *position;
    uint32_t rows,first,ratio,budget,words,blocks;
} lie_indexer_word_launch_view;
typedef struct {
    uint64_t control_chains,candidate_chains,forwarded_calls,suppressed_native_calls;
    unsigned discoveries,refusals;
    bool active,sealed;
} lie_indexer_word_launch_stats;
bool lie_indexer_word_launch_reset(void);
bool lie_indexer_word_launch_begin(const lie_qwen_indexer_pair_binding*,uintptr_t,bool);
bool lie_indexer_word_launch_active(void);
bool lie_indexer_word_launch_discovery_allowed(void);
unsigned lie_indexer_word_launch_role(uintptr_t);
bool lie_indexer_word_launch_bind(unsigned,uintptr_t);
unsigned lie_indexer_word_launch_observe(unsigned,const lie_indexer_word_launch_view*);
bool lie_indexer_word_launch_binding(lie_qwen_indexer_pair_binding*);
void lie_indexer_word_launch_status(int);
int lie_indexer_word_launch_error(void);
void lie_indexer_word_launch_fail(void);
bool lie_indexer_word_launch_end(bool);
bool lie_indexer_word_launch_seal(void);
bool lie_indexer_word_launch_keys(uintptr_t keys[3]);
lie_indexer_word_launch_stats lie_indexer_word_launch_statistics(void);
/* Qualification-only adapter: uses the original four-query entry unchanged,
 * substituting only its native mark enqueue in the candidate arm. */
bool lie_qualify_indexer_word_run(const lie_qwen_indexer_pair_binding*,void*,bool);
#ifdef __cplusplus
}
#endif
#endif
