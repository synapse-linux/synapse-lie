/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_BIND_H
#define LIE_CUDA_MODELOPT_BIND_H
#include "lie/cuda_modelopt_compute.h"
#include "lie/cuda_modelopt_scratch.h"
#include "lie/cuda_qwen_buffers.h"
#include "lie/cuda_qwen_slots.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {
    LIE_MODELOPT_HC_ATTENTION=0,
    LIE_MODELOPT_HC_MLP=1,
    LIE_MODELOPT_HC_MIXER=2
} lie_cuda_modelopt_hc_role;
typedef struct {
    lie_cuda_expert_launch route;
    lie_cuda_nvfp4_expert_launch numerical;
} lie_cuda_modelopt_moe_launches;
/* Borrowed views must remain live through completion. These constructors
 * submit no work and bind no HTTP/benchmark state. Scratch and base buffers
 * must be on the same creator queue and cover the same mode and row window. */
lie_status lie_cuda_modelopt_bind_embedding(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,
    const lie_cuda_qwen_modelopt_embedding_weights *,uint32_t rows,
    lie_cuda_modelopt_embedding_args *,lie_error *);
/* Bank 0 is the sequential branch/head workspace; bank 1 is the concurrent
 * shared-MoE down workspace. PLE projections borrow their respective banks
 * earlier in the decoder step. The face's pinned MX prompt choice must exist. */
lie_status lie_cuda_modelopt_bind_face(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,
    const lie_cuda_qwen_modelopt_face_weights *,uint32_t rows,uint32_t x_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t prefill,uint32_t bank,
    lie_cuda_modelopt_face_args *,lie_error *);
/* Complete deferred routed/shared MoE operands. Prepared launch descriptors
 * belong to the creator's current CUDA device; the caller owns their setup. */
lie_status lie_cuda_modelopt_bind_plain_moe(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,
    const lie_cuda_qwen_modelopt_plain_moe_weights *,uint32_t rows,float limit,
    lie_cuda_span counts,
    const lie_cuda_modelopt_moe_launches *,lie_cuda_nvfp4_moe_args *,lie_error *);
lie_status lie_cuda_modelopt_bind_face_moe(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,
    const lie_cuda_qwen_modelopt_face_moe_weights *,uint32_t rows,float limit,
    lie_cuda_span counts,
    const lie_cuda_modelopt_moe_launches *,lie_cuda_nvfp4_face_moe_args *,lie_error *);
/* The caller stages original n-gram table rows and owns one state tail and
 * four distinct device U32 status words (upstream, embed, gate, final).
 * The upstream word remains immutable while the GPU consumes it. */
lie_status lie_cuda_modelopt_bind_ple(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,const lie_qwen_mlx_config *,
    const lie_qwen_modelopt_ple_view *,
    const lie_cuda_qwen_modelopt_ple_weights *,uint32_t rows,float embedding_scale,
    lie_cuda_span tail,const lie_cuda_span status[4],
    lie_cuda_modelopt_ple_args *,lie_error *);
/* Wrap caller-owned State/cache numerical descriptors with the original
 * ModelOpt branch faces. The caller supplies GDN or attention cache frontier,
 * candidate, positions and fault words; both faces reuse bank 0 in order. */
lie_status lie_cuda_modelopt_bind_gdn(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,
    const lie_cuda_qwen_modelopt_branch_weights *,uint32_t rows,
    const lie_cuda_gdn_args *,const lie_cuda_window_shift_serial_args *,
    uint32_t *cur,uint32_t cur_index,uint32_t cur_count,
    lie_cuda_modelopt_gdn_args *,lie_error *);
lie_status lie_cuda_modelopt_bind_attention(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,
    const lie_cuda_qwen_modelopt_branch_weights *,uint32_t rows,
    const lie_cuda_modelopt_attn_args *,lie_cuda_modelopt_attn_args *,lie_error *);
/* Original serial State bank/linear-index mapping for one decode GDN layer.
 * Consumes the borrowed State's recurrent/conv/scratch arrays and selects the
 * unchanged current/alternate banks; it never flips State.cur or commits. */
lie_status lie_cuda_modelopt_bind_serial_gdn(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,const lie_qwen_mlx_config *,
    const lie_cuda_qwen_slot_layout *,const lie_cuda_qwen_slot_view *,
    const lie_cuda_qwen_modelopt_branch_weights *,uint32_t layer,uint32_t rows,
    const lie_cuda_gdn_launch *,lie_cuda_modelopt_gdn_args *,lie_error *);
/* A prompt segment uses the original front/chain/back numerical path.
 * The original front allocates Q/K/V/gate/beta for the prompt chunk, rather
 * than borrowing the State's decode-sized GDNScratch. Numerical Y is a
 * separate device loan too. The scratch owner supplies these work arrays;
 * mutable State.cur tracks the original per-layer bank flip after the
 * shift is queued. This source path is not graph-capture safe yet. */
typedef struct {
    lie_cuda_span q,k,v,g,beta,y;
    uint32_t *cur;
    uint32_t cut_row; /* 0=no interior Cut; otherwise 0<row<rows */
    lie_cuda_span cut_rec,cut_conv; /* this linear layer's kept tensors */
} lie_cuda_modelopt_gdn_prefill_work;
lie_status lie_cuda_modelopt_bind_serial_prefill_gdn(
    const lie_cuda_qwen_buffers_view *,const lie_cuda_modelopt_scratch_view *,
    const lie_qwen_mlx_config *,const lie_cuda_qwen_slot_layout *,
    const lie_cuda_qwen_slot_view *,const lie_cuda_qwen_modelopt_branch_weights *,
    uint32_t layer,uint32_t rows,const lie_cuda_gdn_launch *,
    const lie_cuda_window_shift_launch *,
    const lie_cuda_modelopt_gdn_prefill_work *,lie_cuda_modelopt_gdn_args *,lie_error *);
/* One text-only State/cache segment. Caller supplies the original logical
 * context bound and independent device fault words; this constructor neither
 * advances the cache frontier nor waits for numerical completion. */
typedef struct {
    lie_cuda_span prep,pool,row,selection,plan,chunk,attention,gate,tile_control;
} lie_cuda_modelopt_attn_work;
lie_status lie_cuda_modelopt_bind_serial_text_attention(
    const lie_cuda_qwen_buffers_view *,const lie_cuda_modelopt_scratch_view *,
    const lie_qwen_mlx_config *,const lie_cuda_qwen_slot_layout *,
    const lie_cuda_qwen_slot_view *,const lie_cuda_qwen_modelopt_branch_weights *,
    lie_cuda_span inv_freq,uint32_t layer,uint32_t rows,uint32_t context,
    uint32_t bits,const lie_cuda_modelopt_attn_work *,
    lie_cuda_modelopt_attn_args *,lie_error *);
/* h is the exact readout input: base h for a decoder HC, or the selected
 * final streams for the mixer. pss is the original state PSS buffer. */
lie_status lie_cuda_modelopt_bind_hc(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,const lie_cuda_qwen_modelopt_hc_weights *,
    uint32_t rows,lie_cuda_modelopt_hc_role,lie_cuda_span h,
    lie_cuda_span pss,float epsilon,lie_cuda_modelopt_hc_args *,lie_error *);
/* Constructs finish with pending=NULL for lie_cuda_modelopt_compute; its
 * final pending is derived from the last layer by compute_validate/enqueue.
 * For standalone finish the caller supplies the actual pending and validates
 * before submission. Multi-end DEVICE I64 indices are staged separately. */
lie_status lie_cuda_modelopt_bind_finish(const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,const lie_cuda_qwen_modelopt_tail_weights *,
    uint32_t rows,uint32_t end_count,uint32_t last,uint32_t logits,float epsilon,
    lie_cuda_modelopt_finish_args *,lie_error *);
/* Assemble one already-bound decoder array with the shared embedding and
 * finish resources. The numerical compute entry performs the complete
 * cross-layer validation once, immediately before queue submission. */
lie_status lie_cuda_modelopt_bind_compute(const lie_qwen_modelopt_text_weights *,
    const lie_cuda_modelopt_text_weights *,const lie_cuda_qwen_buffers_view *,
    const lie_cuda_modelopt_scratch_view *,const lie_cuda_modelopt_layer_args *,
    uint32_t rows,uint32_t end_count,uint32_t last,uint32_t logits,float epsilon,
    lie_cuda_modelopt_compute_args *,lie_error *);
/* Assemble every text decoder layer in catalogue order for one TP1 serial
 * segment. Per-ordinal attention and PLE fault work is carved from the
 * scratch owner's durable status allocation. `position` is the State's HOST
 * position at segment start. Prompt
 * attention uses position+rows for exact tile ends; decode uses `context` as
 * an optional graph bucket (zero means position+rows). The resident model
 * supplies the one shared RoPE array. GDN
 * prompt work may be reused by sequential layers on the same queue. Caller
 * owns all State/cache/fault loans and the output layer array through
 * completion. A failed bind leaves the output layer array undefined; no
 * launch occurs. */
typedef struct {
    const lie_cuda_qwen_slot_layout *state_layout;
    const lie_cuda_qwen_slot_view *state;
    uint32_t *cur; /* mutable HOST State.cur, same address as state->cur */
    const lie_cuda_qwen_buffers_view *buffers;
    const lie_cuda_modelopt_scratch_view *scratch;
    const lie_cuda_gdn_launch *gdn_launch;
    const lie_cuda_window_shift_launch *shift_launch;
    const lie_cuda_modelopt_moe_launches *moe_launches;
    uint32_t rows,position,context,kv_bits,end_count,last,logits;
    uint32_t cut_row;
    lie_cuda_span cut_rec,cut_conv;
} lie_cuda_modelopt_serial_bind;
lie_status lie_cuda_modelopt_bind_serial_compute(
    const lie_qwen_modelopt_text_weights *,const lie_cuda_modelopt_text_weights *,
    const lie_cuda_modelopt_serial_bind *,lie_cuda_modelopt_layer_args *,
    uint32_t layer_capacity,lie_cuda_modelopt_compute_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
