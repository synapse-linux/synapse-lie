/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_NGRAM_H
#define LIE_QWEN_NGRAM_H
#include "lie/qwen_mlx.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_NGRAM_MAX 8u
#define LIE_QWEN_NGRAM_HEADS 448u
typedef struct lie_qwen_ngram lie_qwen_ngram;
typedef struct {
    uint32_t vocab,eos,n,heads,heads_per_ngram,head_dim;
    uint64_t rows,multipliers[LIE_QWEN_NGRAM_MAX];
    uint64_t sizes[LIE_QWEN_NGRAM_HEADS],offsets[LIE_QWEN_NGRAM_HEADS];
} lie_qwen_ngram_info;
/* Pure C17 token indexing, not a CPU numerical forward. Ordinal is the index
 * in config.ple_layers, not a decoder-layer number. Derives immutable SplitMix64
 * multipliers and prime head sizes. No model payload or implicit history. */
lie_status lie_qwen_ngram_create(const lie_qwen_mlx_config *,uint32_t ordinal,lie_qwen_ngram **,lie_error *);
void lie_qwen_ngram_destroy(lie_qwen_ngram **);
lie_status lie_qwen_ngram_get_info(const lie_qwen_ngram *,lie_qwen_ngram_info *,lie_error *);
/* I32 history[n-1] and tokens[rows], all IDs in [0,vocab). Output U64[rows,heads],
 * capacity in elements. Rows 1..65535. Output disjoint from plan/inputs. EOS
 * resets following tokens; the EOS token itself still sees its preceding
 * segment. All input validation precedes writing; no allocation or mutation
 * of history/plan. Concurrent calls with independent outputs are permitted. */
lie_status lie_qwen_ngram_ids(const lie_qwen_ngram *,const int32_t *history,const int32_t *tokens,uint32_t rows,uint64_t *out,size_t capacity,lie_error *);
/* Materialize raw history after an explicitly accepted prefix (0..65535).
 * No publication/commit. Output n-1 tokens; may overlap history/tokens since
 * the result is staged before writing. Invalid input leaves output untouched. */
lie_status lie_qwen_ngram_history(const lie_qwen_ngram *,const int32_t *history,const int32_t *accepted,uint32_t keep,int32_t *out,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
