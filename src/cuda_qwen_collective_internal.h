/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_COLLECTIVE_INTERNAL_H
#define LIE_CUDA_QWEN_COLLECTIVE_INTERNAL_H
#include "lie/cuda_qwen_collective.h"
#include "lie/cuda_qwen_requests.h"
#include "lie/cuda_completion.h"
#include "lie/cuda_attn_block.h"
#include "lie/cuda_embedding.h"
#include "lie/cuda_head.h"
#include "lie/cuda_gdn.h"
#include "lie/cuda_moe_mixed.h"
#include "lie/cuda_window_shift.h"
#include "lie/cuda_memory_live.h"
#include "lie/cuda_mapped_sample.h"
#include "lie/cuda_qwen_serial_resources.h"
#include "cuda_qwen_slots_internal.h"
#include <pthread.h>
#define LIE_QCOL_SLOTS 16u
#define LIE_QCOL_FLAGS 11u
#define LIE_QCOL_KEPT 8u
typedef struct lie_qcol_snapshot {
    struct lie_qcol_snapshot *next;
    uint32_t refs,slot,position,mtp_length,row,at,layers,interior,prepared;
    uint64_t device_bytes;
    lie_cuda_span rec,conv,ple_tail,tail;
    /* Retained per-layer convolution windows for an interior point. */
    lie_cuda_span conv_windows[LIE_QWEN_MLX_LAYERS];
    int64_t history[32];
} lie_qcol_snapshot;
typedef struct {
    uint32_t slot,count;
    int32_t *ids;
    lie_qcol_snapshot *snapshot;
} lie_qcol_prefix;
typedef struct {
    uint32_t slot,at,rows,logits;
} lie_qcol_segment;
typedef struct {
    uint32_t rows,count,ends_count,ends[16];
    lie_qcol_segment segments[LIE_QCOL_SLOTS];
    lie_cuda_qwen_buffers_view b;
    lie_cuda_hc_writeback_args pending;
    uint32_t pending_active;
    lie_cuda_span flags[LIE_QCOL_FLAGS];
    lie_qwen_ple_pipeline_ticket io;
    uint32_t io_active,io_segment,ids_staged,staged;
    uint32_t mtp,serial;
} lie_qcol_batch;
typedef struct {
    uint32_t slot,rows;
    const int32_t *tokens;
    lie_cuda_span streams;
} lie_qcol_mtp_window;
typedef struct lie_qcol_warm lie_qcol_warm;
typedef struct {
    lie_pending_rows_saved saved;
    lie_cuda_span data;
    uint32_t rows;
    uint64_t charged;
} lie_qcol_saved_rows;
struct lie_cuda_qwen_collective {
    pthread_t owner;int device;
    lie_cuda_qwen_collective_phase phase;
    lie_cuda_qwen_collective_options options;
    lie_cuda_qwen_collective_sizes sizes;
    lie_cuda_qwen_weights *weights;
    const lie_qwen_model_weights *host;
    const lie_qwen_mlx_config *c;
    lie_cuda_memory *memory;void *stream;
    lie_kernel_setup *kernel_setup;
    lie_io *io;lie_qwen_ple_pipeline *pipeline;
    lie_cuda_qwen_slots *slots;lie_cuda_qwen_slots_view view;
    lie_qwen_request_policy *policy;lie_memory_live_options live_options;
    lie_qcol_snapshot *snapshots,*checkpoints[LIE_QCOL_SLOTS],*resume_snapshot;
    lie_qcol_prefix prefixes[LIE_QCOL_KEPT];uint32_t prefix_count;
    int32_t *source_prompts[LIE_QCOL_SLOTS];
    uint32_t *source_stops[LIE_QCOL_SLOTS],stop_counts[LIE_QCOL_SLOTS],stop_allocated[LIE_QCOL_SLOTS];
    uint32_t source_counts[LIE_QCOL_SLOTS],source_draft[LIE_QCOL_SLOTS],cached[LIE_QCOL_SLOTS];
    lie_status prefix_cleanup_status;lie_error prefix_cleanup_error;
    uint32_t checkpoint_prepared,checkpoint_boundaries,resume_slot,resume_position,resume_mtp,resume_staged;
    int32_t resume_token;
    uint32_t prompt_rows[LIE_QCOL_SLOTS],output_limits[LIE_QCOL_SLOTS],ended_mask;
    uint32_t failed_prompt_mask,prompt_cancel_requested;
    lie_status prompt_failure_status;
    lie_error prompt_failure_error;
    /* Prompt-only read-ahead can precede the pinned staging frontier. The
     * borrowed window-array identities remain valid until the matching begin. */
    const lie_cuda_qwen_collective_window *ahead_windows,*ahead_future;
    uint32_t ahead_count,ahead_future_count,ahead_prepared;
    lie_status ahead_status;
    lie_error ahead_error;
    /* Selected mixed rounds stage decode before touching prior prompt HOST
     * staging; their admitted immutable source supplies current/future IDs. */
    uint32_t mixed_deferred,mixed_ahead_done,mixed_prefetch;
    uint64_t next_stream_id;
    uint64_t passed[LIE_QCOL_SLOTS],timed_round;
    uint32_t background[LIE_QCOL_SLOTS];double decode_share;
    lie_prompt_policy_timing prompt_timing;
    uint64_t joined[LIE_QCOL_SLOTS],next_join_id;
    uint32_t weights_pinned,memory_pinned,pipeline_pinned,slots_held,drained;
    lie_cuda_completion *completion,*gdn_completion;
    int completion_mux_fd;
    lie_cuda_completion_ticket completion_ticket;
    lie_cuda_completion_ticket gdn_completion_ticket;
    lie_cuda_sampling_streams *sampler;
    lie_draft_sampling main_sampling[LIE_QCOL_SLOTS];
    lie_qcol_warm *warm;uint32_t warm_active,warm_call;
    lie_cuda_sampling_streams_ticket sampling_ticket;
    uint64_t *sampling_positions;
    int32_t *sampling_tokens;
    lie_cuda_qwen_collective_sample *samples;
    uint32_t sampling_role,sampling_prompt,sample_count,sample_valid,sample_joined,sample_serial;
    uint64_t sample_round;
    lie_cuda_span controls,pinned,temporary[6];
    uint32_t positions[LIE_QCOL_SLOTS],capacities[LIE_QCOL_SLOTS],pending_kept[LIE_QCOL_SLOTS];
    lie_qcol_saved_rows replay[LIE_QCOL_SLOTS];
    lie_cuda_qwen_collective_replay_status replay_status;
    uint32_t mtp_positions[LIE_QCOL_SLOTS];
    uint32_t mtp_drafted[LIE_QCOL_SLOTS],draft_positions[LIE_QCOL_SLOTS];
    lie_draft_chain *draft_chain;
    lie_cuda_draft_packet *draft_packet;
    lie_cuda_draft_packet *initial_packet;
    lie_cuda_mapped_sample *initial_sample;
    lie_cuda_sampling_streams_ticket initial_unmapped_ticket;
    lie_draft_sampling draft_sampling[LIE_QCOL_SLOTS];
    uint32_t *draft_map,draft_packet_pending;
    int32_t *draft_keep;
    uint32_t draft_active,draft_valid,draft_initial,initial_mask,initial_sample_pending;
    double initial_confidence;
    uint64_t draft_round;
    int32_t *verify_parents,*verify_tokens;
    int64_t *verify_rows;
    uint64_t *verify_positions;
    uint32_t *verify_path;
    void *verify_workspace;
    size_t verify_workspace_bytes;
    uint32_t verify_pending,verify_valid,verify_count;
    lie_cuda_qwen_collective_verified verified[LIE_QCOL_SLOTS];
    lie_cuda_qwen_request requests[LIE_QCOL_SLOTS];
    lie_qwen_mask prompt_masks[LIE_QCOL_SLOTS];
    lie_cuda_span prompt_logits[LIE_QCOL_SLOTS];
    lie_cuda_qwen_request_status request_status;
    uint32_t request_retained,request_callback,request_prompt,request_index,copy_enabled;
    lie_cuda_logprob_capture *logprob_profiles[LIE_QCOL_SLOTS],*logprob_slots[LIE_QCOL_SLOTS],*active_capture;
    lie_cuda_logprob_capture_sizes logprob_sizes[LIE_QCOL_SLOTS];
    const lie_cuda_logprob_lse_bundle *logprob_bundles[LIE_QCOL_SLOTS];
    lie_probabilities *probabilities[LIE_QCOL_SLOTS];
    uint32_t probability_retained,capture_retained;
    lie_grammar_constraint *grammars[LIE_QCOL_SLOTS];
    lie_stream *grammar_streams[LIE_QCOL_SLOTS];
    lie_cuda_grammar_mask *grammar_masks[LIE_QCOL_SLOTS];
    lie_cuda_grammar_mask_sizes grammar_sizes[LIE_QCOL_SLOTS];
    lie_grammar_constraint_window grammar_windows[LIE_QCOL_SLOTS];
    uint32_t grammar_retained,grammar_stream_retained,grammar_prepared,grammar_pending,grammar_index;
    lie_cuda_qwen_grammar_resources grammar_retired;
    lie_grammar_constraint_compiler *grammar_compiler;
    lie_grammar_constraint_compiler_options grammar_compiler_options;
    char *grammar_tokenizer_info;
    uint32_t grammar_owned;
    double request_confidence;
    uint64_t *ngram_ids;
    lie_qcol_batch batch[2];
    lie_qcol_batch mtp;
    lie_qcol_batch absorb;
    lie_qcol_batch resume;
    int32_t *absorb_tokens,*prompt_tokens;
    uint32_t absorb_source[LIE_QCOL_SLOTS],absorb_next[LIE_QCOL_SLOTS];
    lie_cuda_span prompt_lasts[LIE_QCOL_SLOTS];
    uint32_t finished,absorb_enabled,absorb_saved,absorb_staged,absorb_complete,prompt_committed,prompt_published,decode_published;
    uint32_t layer,linear,embedded,head_rows[2],commit_queued;
    uint64_t rounds,mixed_layers,moe_launches;
    lie_pending_rows_ticket ticket;
    lie_cuda_gdn_cycle *active_gdn_cycle;
    uint32_t cycle_active,next_gdn_cycle;
    lie_pending_rows_ticket queued_gdn_ticket;
    lie_cuda_gdn_cycle *queued_gdn_cycle;
    uint32_t queued_gdn_active,queued_gdn_settled;
    /* Original forward.compute is shared by Python Engine and MultiDecoder.
     * A dedicated serial controller binds State-only resources here; it never
     * constructs/starts a collective scheduler or pending-tree Scratch. */
    lie_cuda_qwen_serial_resources *serial_resources;
    lie_cuda_qwen_serial_resource_ticket serial_ticket;
    uint32_t serial_logits,serial_finished,serial_committed,serial_guard_initialized;
    /* Nonzero only while original serial graph compute is being prepared.
     * Captured attention reads DEVICE pos dynamically within this bucket. */
    uint32_t serial_graph_context;
    const int32_t *serial_tokens; /* Original immutable ple_last tokens loan. */
    lie_cuda_gdn_pending_state gdn_states[LIE_QCOL_SLOTS];
    lie_cuda_span conv[LIE_QCOL_SLOTS][LIE_QWEN_MLX_LAYERS],rec[LIE_QCOL_SLOTS][LIE_QWEN_MLX_LAYERS];
    lie_cuda_span windows[LIE_QCOL_SLOTS][LIE_QWEN_MLX_LAYERS+1];
    int32_t kept[LIE_QCOL_SLOTS];
    lie_row_pointer_loan cache[LIE_QCOL_SLOTS][LIE_QWEN_MLX_LAYERS][6];
    lie_row_tables_segment attn_segments[LIE_QCOL_SLOTS];
    lie_cuda_span attn_positions[LIE_QCOL_SLOTS];uint32_t attn_capacities[LIE_QCOL_SLOTS];
    lie_row_tables_args attn_tables;lie_row_tables_info attn_info;
    lie_cuda_span attn_ints,attn_ptrs,attn_caps;
    lie_row_pointer_loan mtp_cache[LIE_QCOL_SLOTS][6];
    lie_row_tables_segment mtp_segments[LIE_QCOL_SLOTS];
    lie_cuda_span mtp_position_loans[LIE_QCOL_SLOTS];
    uint32_t mtp_capacities[LIE_QCOL_SLOTS];
    lie_row_tables_args mtp_tables;lie_row_tables_info mtp_info;
    lie_cuda_span mtp_ints,mtp_ptrs,mtp_caps;
    lie_cuda_gdn_launch gdn_launch;lie_cuda_gdn_tree_launch gdn_io_launch;
    lie_cuda_expert_launch experts;
    lie_cuda_window_shift_launch shift;
    lie_cuda_hc_upmix_qualification upmix;
    lie_cuda_hc_write_norm_qualification write_norm;
};
/* Owner-only numerical functions: actual borrowed original tensors on the
 * same queue. A failure poisons the enclosing owner and retains every loan. */
lie_status lie_qcol_embed(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_layer(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_finish(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_prepare(lie_cuda_qwen_collective *,lie_error *);
/* Private original serial compute/commit binding. The enclosing dedicated
 * controller owns allocations, exact staging, prefill/cut/request/graph state,
 * original sampling HOST frontiers and every actual completion/drain. It must
 * retain the resource ticket and all flags/weights/tensors across consumers.
 * These methods submit on the existing queue; they create no owner/scheduler,
 * completion event, worker or GPU wait and do not retire resource loans. */
lie_status lie_qcol_serial_bind(lie_cuda_qwen_collective *,lie_cuda_qwen_serial_resources *,lie_cuda_qwen_serial_resource_ticket,lie_error *);
lie_status lie_qcol_serial_begin(lie_cuda_qwen_collective *,uint32_t prefill,const int32_t *tokens,uint32_t rows,uint32_t logits,lie_error *);
lie_status lie_qcol_serial_commit(lie_cuda_qwen_collective *,uint32_t keep,lie_error *);
lie_status lie_qcol_commit(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_accept_prefix(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_commit_prompt(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_tables(lie_cuda_qwen_collective *,lie_error *);
/* Original mtp_compute on already staged IDs/streams/LAST and held flags.
 * No allocation, wait, sampling or mtp_len update. Caller owns staging/table
 * completion and advances mtp_positions only at the original caller frontier.
 * Prepare dedicated decode tables outside capturable compute, retain them
 * through checked completion/drain; do not repack in-flight HOST tables. */
lie_status lie_qcol_mtp_tables(lie_cuda_qwen_collective *,lie_qcol_batch *,lie_error *);
lie_status lie_qcol_mtp_compute(lie_cuda_qwen_collective *,lie_qcol_batch *,uint32_t last_only,uint32_t logits,lie_error *);
lie_status lie_qcol_mtp_stage(lie_cuda_qwen_collective *,lie_qcol_batch *,const lie_qcol_mtp_window *,uint32_t,uint32_t *,lie_error *);
lie_status lie_qcol_absorb_validate(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,const lie_cuda_qwen_collective_absorb *,uint32_t,lie_error *);
lie_status lie_qcol_absorb_begin(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,const lie_cuda_qwen_collective_absorb *,uint32_t,lie_error *);
lie_status lie_qcol_absorb_finish(lie_cuda_qwen_collective *,uint32_t *,lie_error *);
lie_status lie_qcol_draft_step(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_sample_step(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_sample_submit(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_grammar_step(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_grammar_validate_forward(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,lie_error *);
lie_status lie_qcol_grammar_validate_request(lie_cuda_qwen_collective *,uint32_t,lie_stream *,uint32_t,lie_error *);
lie_status lie_qcol_grammar_unbind(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status lie_qcol_grammars_close(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_grammar_retire(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status lie_qcol_grammar_prompt_begin(lie_cuda_qwen_collective *,uint32_t,lie_cuda_span,lie_error *);
lie_status lie_qcol_prompt_sample(lie_cuda_qwen_collective *,lie_cuda_span,lie_error *);
lie_status lie_qcol_verify_plan(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_verification *,uint32_t,lie_error *);
lie_status lie_qcol_requests_release(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_logprobs_close(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_logprob_unbind(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status lie_qcol_requests_copies(lie_cuda_qwen_collective *,const lie_draft_chain_window *,uint32_t,lie_error *);
static inline int lie_qcol_request_active(const lie_cuda_qwen_collective *p) {
    return p->request_retained!=0;
}
lie_status lie_qcol_allocate(lie_cuda_qwen_collective *,uint64_t,lie_cuda_span *,lie_error *);
lie_status lie_qcol_retire(lie_cuda_qwen_collective *,lie_cuda_span *,lie_error *);
lie_status lie_qcol_owner(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status lie_qcol_cache_resize(lie_cuda_qwen_collective *,uint32_t,uint32_t,lie_error *);
lie_status lie_qcol_state_reset(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status lie_qcol_prefix_check(lie_cuda_qwen_collective *,lie_error *);
void lie_qcol_prefix_drop(lie_cuda_qwen_collective *,uint32_t);
lie_status lie_qcol_prefix_release_request(lie_cuda_qwen_collective *,uint32_t,lie_error *);
uint32_t lie_qcol_prefix_stop(const lie_cuda_qwen_collective *,uint32_t,uint32_t);
lie_status lie_qcol_checkpoints_begin(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_checkpoints_prepare(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_checkpoints_boundary(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_checkpoints_remember(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_prefix_close(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_prefix_forget(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status lie_qcol_warm_close(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_replay_prepare(lie_cuda_qwen_collective *,const lie_cuda_qwen_collective_window *,uint32_t,lie_error *);
lie_status lie_qcol_replay_drop(lie_cuda_qwen_collective *,uint32_t,lie_error *);
lie_status lie_qcol_replay_close(lie_cuda_qwen_collective *,lie_error *);
lie_status lie_qcol_resume_step(lie_cuda_qwen_collective *,lie_error *);
/* One borrowed State/snapshot window and accepted prefix on the ordered queue.
 * Uses the direct pinned shift body without a per-window DEVICE table. */
lie_status lie_qcol_shift_window(lie_cuda_qwen_collective *,lie_qcol_batch *,lie_cuda_span,uint32_t,lie_cuda_span,uint32_t,uint32_t,uint32_t,uint32_t,lie_error *);
lie_status lie_qcol_policy_plan(uint32_t,uint32_t,uint64_t *,lie_error *);
lie_status lie_qcol_policy_create(lie_cuda_qwen_collective *,lie_error *);
/* Small DEVICE control operations. Numerical operators remain the existing
 * attributed TensorFold ports; these only fill/gather/combine LIE fault flags. */
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_qcol_fill(lie_cuda_span,uint64_t,uint32_t,void *,lie_error *);
lie_status lie_qcol_sticky(lie_cuda_span,lie_cuda_span,uint32_t,void *,lie_error *);
lie_status lie_qcol_select(lie_cuda_span,lie_cuda_span,lie_cuda_span,uint32_t,uint32_t,void *,lie_error *);
lie_status lie_qcol_finite(const lie_cuda_span *,const uint32_t *,uint32_t,lie_cuda_span,void *,lie_error *);
#ifdef __cplusplus
}
#endif
static inline lie_cuda_span lie_qcol_slice(lie_cuda_span s,uint64_t at,uint64_t bytes) {
    if(!bytes || !s.data || at>s.bytes || bytes>s.bytes-at)return (lie_cuda_span){0};
    return (lie_cuda_span){(char *)s.data+at,bytes};
}
static inline uint32_t lie_qcol_mtp_first(const lie_cuda_qwen_collective *p,const lie_qcol_batch *b,uint32_t slot) {
    if(b==&p->resume && slot==p->resume_slot)return p->resume_mtp;
    return b==&p->mtp && p->draft_active?p->draft_positions[slot]:p->mtp_positions[slot];
}
#endif
