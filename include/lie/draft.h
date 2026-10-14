/* SPDX-License-Identifier: MIT */
#ifndef LIE_DRAFT_H
#define LIE_DRAFT_H
#include "lie/executor.h"
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_DRAFT_ABI 1u
#define LIE_DRAFT_MAX_SLOTS 16u
typedef struct lie_draft_chain lie_draft_chain;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,depth,vocabulary;
    size_t metadata_budget_bytes;
} lie_draft_chain_options;
typedef struct {
    uint32_t slot,keep_rows,remaining_outputs,source_row,capacity,mtp_len,mtp_drafted;
    uint64_t position;
    const int32_t *keep_tokens;
    uint32_t copy_count;
    const int32_t *copy_tokens;
} lie_draft_chain_stream;
typedef enum {LIE_DRAFT_MAIN_STREAMS,LIE_DRAFT_HEAD_STREAMS} lie_draft_source;
typedef struct {
    uint32_t slot,rows,source_row;
    lie_draft_source source;
    const int32_t *tokens;
} lie_draft_chain_window;
typedef struct {uint32_t slot,logit_row,residual_row;uint64_t position;} lie_draft_chain_pick_row;
typedef struct {int32_t token;double probability;} lie_draft_pick;
typedef struct {
    uint32_t slot,mtp_len,mtp_drafted,count;
    const int32_t *tokens;
} lie_draft_chain_result;
typedef enum {LIE_DRAFT_IDLE,LIE_DRAFT_NEXT,LIE_DRAFT_PICKS,LIE_DRAFT_DONE,LIE_DRAFT_ABSORBED} lie_draft_chain_phase;
/* Exclusive caller, bounded metadata only. Exact original _draft_all policy;
 * no worker, numerical execution, wait, State commit or output publication.
 * Numerical owner must stage/execute each NEXT window before computed, and
 * retire all loans before begin/close. Copy continuations are supplied by the
 * separately owned original copy-index producer and consumed after absorption.
 * Positions/rows select original model operands, never generated ordinals. */
lie_status lie_draft_chain_plan(const lie_draft_chain_options *,size_t *,lie_error *);
lie_status lie_draft_chain_create(const lie_draft_chain_options *,lie_draft_chain **,lie_error *);
lie_status lie_draft_chain_begin(lie_draft_chain *,const lie_draft_chain_stream *,uint32_t,double confidence,lie_error *);
lie_status lie_draft_chain_next(lie_draft_chain *,const lie_draft_chain_window **,uint32_t *,lie_error *);
lie_status lie_draft_chain_computed(lie_draft_chain *,lie_error *);
/* Additive split of computed: publish independent logical MTP frontiers,
 * permit original CPU copy proposals after first absorption, then select
 * remaining head rows. No numerical completion or HOST synchronization is
 * implied. Existing computed is the same begin+finish with supplied copies. */
lie_status lie_draft_chain_computed_begin(lie_draft_chain *,lie_error *);
lie_status lie_draft_chain_copies(lie_draft_chain *,uint32_t slot,const int32_t *,uint32_t,lie_error *);
lie_status lie_draft_chain_computed_finish(lie_draft_chain *,lie_error *);
lie_status lie_draft_chain_pick_rows(lie_draft_chain *,const lie_draft_chain_pick_row **,uint32_t *,lie_error *);
lie_status lie_draft_chain_picked(lie_draft_chain *,const lie_draft_pick *,uint32_t,lie_error *);
lie_status lie_draft_chain_results(lie_draft_chain *,const lie_draft_chain_result **,uint32_t *,lie_error *);
lie_draft_chain_phase lie_draft_chain_state(const lie_draft_chain *);
/* Metadata helper owns no device operands; close requires caller-established
 * retirement even on numerical failure. Does not destroy model/State owners. */
void lie_draft_chain_close(lie_draft_chain **);

typedef struct lie_draft_sampler lie_draft_sampler;
typedef struct {lie_sampling options;double min_p;uint32_t present;} lie_draft_sampling;
typedef struct {
    uint32_t abi_version,struct_bytes,vocabulary,physical_vocabulary,slots;
    const lie_draft_sampling *sampling;
    const uint32_t *id_map; /* Immutable, borrowed, unique IDs; NULL=identity. */
    size_t metadata_budget_bytes;
} lie_draft_sampler_options;
typedef struct {
    uint32_t count,top_column,status;
    const float *values;
    const int32_t *columns;
    float top,logsumexp;
} lie_draft_candidates;
/* Original MultiDecoder._picks consumer: cohort max(top_k+8), or1, clipped
 * to vocabulary, including its top_k0 branch. Greedy uses producer's first
 * maximum column. Confidence is exp(raw-logit - raw-logsumexp), independent
 * of sampling temperature/top-p/min-p. Producer must supply exact original
 * GPU topk/max/logsumexp descriptors and completed HOST copies. This module
 * neither extracts GPU candidates nor substitutes full-row HOST logits. */
lie_status lie_draft_sampler_plan(const lie_draft_sampler_options *,size_t *,lie_error *);
lie_status lie_draft_sampler_create(const lie_draft_sampler_options *,lie_draft_sampler **,lie_error *);
/* Additive Engine.sample_draft HOST consumer: a SINGLE slot, k=full
 * vocabulary for positive-temperature top_k0. Greedy uses first max, positive
 * draws use original choose_rows. Original raw-logit confidence remains.
 * Same ABI1 options; no collective _picks width/order is substituted. */
lie_status lie_draft_initial_sampler_plan(const lie_draft_sampler_options *,size_t *,lie_error *);
lie_status lie_draft_initial_sampler_create(const lie_draft_sampler_options *,lie_draft_sampler **,lie_error *);
lie_status lie_draft_sampler_width(lie_draft_sampler *,const uint32_t *,uint32_t,uint32_t *,lie_error *);
/* Atomic cohort output, disjoint from every input. No allocation/RNG advance. */
lie_status lie_draft_sampler_pick(lie_draft_sampler *,const uint32_t *,const uint64_t *,const lie_draft_candidates *,uint32_t,lie_draft_pick *,lie_error *);
void lie_draft_sampler_close(lie_draft_sampler **);
#ifdef __cplusplus
}
#endif
#endif
