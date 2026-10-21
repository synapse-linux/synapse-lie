/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_NGRAM_H
#define LIE_QWEN_NGRAM_H
#include "lie/qwen_mlx.h"
#include "lie/weight_decode.h"
#include "lie/row_reader.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_QWEN_NGRAM_MAX 8u
#define LIE_QWEN_NGRAM_ORDER LIE_QWEN_NGRAM_MAX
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

/* Qwen4Exp/Antirez stores explicit per-head vocabularies and offsets rather
 * than deriving the MLX profile's prime-sized heads. Keep these options
 * distinct from the shared immutable n-gram object above. */
#define LIE_QWEN4EXP_NGRAM_OPTIONS_ABI 1u
#define LIE_QWEN4EXP_NGRAM_ORDER 8u
#define LIE_QWEN4EXP_NGRAM_HEADS 64u
typedef struct {
    uint32_t abi_version,struct_bytes,order,heads_per_order,eos_token;
    uint64_t multipliers[LIE_QWEN4EXP_NGRAM_ORDER];
    uint32_t vocab[LIE_QWEN4EXP_NGRAM_HEADS],offsets[LIE_QWEN4EXP_NGRAM_HEADS];
} lie_qwen_ngram_options;
void lie_qwen_ngram_options_init(lie_qwen_ngram_options *);
/* Pure row-index planning for the Antirez GGUF profile. Physical token IDs
 * and newest-first history are borrowed; on refusal outputs are untouched. */
bool lie_qwen_ngram_plan(const lie_qwen_ngram_options *,const int32_t *history,
    size_t history_count,const int32_t *tokens,size_t count,uint32_t *rows,
    size_t row_capacity,int32_t *tail,size_t tail_capacity);
/* Cold-open encoded-weight cache policy, not KV state. The isolated candidate
 * expands only the default 8MiB BF16/160 budget to 32MiB (64K physical slots).
 * Explicit budgets, other shapes/formats and the control remain unchanged.
 * The reader still enforces its total owned-memory limit. No allocation here. */
size_t lie_qwen_ngram_cache_budget(lie_weight_encoding encoding,uint32_t elements,
    size_t requested_bytes,bool expanded_candidate);
/* Cold-open reader policy for the qualified gfx1151 BF16/160 table route.
 * Preserve explicit BUFFERED/DIRECT_REQUIRED choices and unknown targets or
 * geometry. No allocation, model forward, cache budget or numeric change.
 * Bench/server share this policy through the same model table owner. */
lie_row_io lie_qwen_ngram_reader_io(lie_weight_encoding encoding,uint32_t elements,
    lie_row_io requested,const char *architecture);

#ifdef __cplusplus
}
#endif
#endif
