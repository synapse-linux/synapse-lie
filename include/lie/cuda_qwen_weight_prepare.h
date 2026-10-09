/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_WEIGHT_PREPARE_H
#define LIE_CUDA_QWEN_WEIGHT_PREPARE_H
#include "lie/cuda_weight_source.h"
#include "lie/cuda_qwen_weights.h"
#include "lie/qwen_weight_sources.h"
#include "lie/qwen_modelopt_moe_weights.h"
#include "lie/qwen_modelopt_text_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_qwen_weight_prepare lie_cuda_qwen_weight_prepare;
typedef struct {
    uint32_t abi_version,struct_bytes;void *context;
    lie_status (*allocate)(void *,uint64_t bytes,lie_cuda_span *,lie_error *);
    lie_status (*take)(void *,lie_cuda_weight_tensor **,lie_cuda_span *,lie_error *);
    lie_status (*adopt)(void *,lie_cuda_span *,lie_error *);
} lie_cuda_qwen_weight_resident;
/* Before preparation, install an exclusive caller-owned persistent array
 * allocator. take detaches an original whole tensor/cut; adopt transfers an
 * existing temporary allocation. Successful callbacks retain ownership before
 * return, including subsequent preparation failure. Context/shared queue and
 * memory outlive checked close. Outputs are allocated at original operations,
 * never a per-layer arena. Legacy preparation remains preallocated. */
lie_status lie_cuda_qwen_weight_prepare_resident(lie_cuda_qwen_weight_prepare *,const lie_cuda_qwen_weight_resident *,lie_error *);
/* Select the pinned ModelOpt optional FP8 prompt preparation before loading
 * any face. The BF16 default allocates no FP8 group-scale residents. */
lie_status lie_cuda_qwen_weight_prepare_modelopt_prompt_precision(
    lie_cuda_qwen_weight_prepare *,uint32_t prefill_fp8,lie_error *);
typedef struct {
    uint32_t source_loans,temporary_loans,host_copy_pending,failed;
    uint64_t metadata_bytes;
    uint32_t persistent_loans,rope_ready;
    uint64_t rope_bytes;
} lie_cuda_qwen_weight_prepare_state;
/* Bounded creator-owned GPU preparation scope, externally borrowing the source
 * through close and pinning the same shared compute memory owner. All resident
 * outputs are admitted by the caller and either preallocated or acquired by
 * the selected persistent callbacks at their original operation. Source cuts and
 * intermediate planes stay retained on partial failure, for checked close.
 * Enqueue success is not completion; resident outputs remain caller-owned. */
size_t lie_cuda_qwen_weight_prepare_storage(void);
lie_status lie_cuda_qwen_weight_prepare_create(lie_cuda_weight_source *,lie_cuda_memory *,uint64_t metadata_budget,
    lie_cuda_qwen_weight_prepare **,lie_error *);
/* Before original timed embedding/layer loading: Reader.get norm, original
 * BF16->F32 operation, distinct original F32 MeanOps reduction, concrete
 * per-layer scalar HOST retirement, then original double classification.
 * No CPU weight reduction, conservative interval or catalogue mutation.
 * Caller selects this returned convention in its exclusive native loader. */
lie_status lie_cuda_qwen_norm_calibrate(lie_cuda_qwen_weight_prepare *,const lie_qwen_model_weights *,
    lie_qwen_norm_convention *,lie_error *);
/* ModelOpt uses the same pinned norms_around_one classification but its
 * attn HC norms may be BF16/F16/F32. Cast each source to F32 on GPU, reduce
 * and retire one HOST mean in layer order before any resident model loading. */
lie_status lie_cuda_qwen_modelopt_norm_calibrate(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_text_weights *,lie_qwen_norm_convention *,lie_error *);
/* Original global phase AFTER full head/draft and BEFORE MTP. CPU F64 stages,
 * distinct F32 conversion and concrete blocking GPU upload of 32 frequencies.
 * Output is an immutable borrowed span owned by this scope through close;
 * it survives each typed component's temporary retirement and must be bound
 * into decoder and MTP attention at their original loading phases. Explicit
 * rope_transfer moves that ownership to the installed persistent store. */
lie_status lie_cuda_qwen_rope_prepare(lie_cuda_qwen_weight_prepare *,double theta,lie_cuda_span *,lie_error *);
/* Transfer completed global frequencies to the installed persistent owner,
 * without copy/free/wait. Failure retains them in the preparation scope. */
lie_status lie_cuda_qwen_rope_transfer(lie_cuda_qwen_weight_prepare *,lie_cuda_span *,lie_error *);
/* Original HC ordering: fetch down/injection/up, tiled down/up, norm, then
 * fragment down/up. Both stack calls cat each plane independently, including
 * a one-part final mixer. No CPU staging or per-tensor HOST synchronization. */
lie_status lie_cuda_qwen_hc_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_hc_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_hc_weights *,lie_error *);
/* Original complete single-device GDN order: distinct GPU q/v arange and v/k
 * scalar adds, original cat into channels, qkv index_select on each plane,
 * input stack, conv index_select, output-triple fetch, A_log/dt_bias/norm,
 * output pack last. Identity channel order at TP1 is never a copy shortcut.
 * Parameters use the existing immutable GDN byte layout. Actual device SM/grid
 * metadata is captured once at scope creation, not queried per operation. */
lie_status lie_cuda_qwen_gdn_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_gdn_weights *,
    lie_cuda_qwen_branch_weights *,lie_error *);
/* Input stack, output-triple fetch, four norm conversions, then output pack.
 * RoPE storage is deliberately filled later at the original global RoPE point
 * with rope_bind; never derive/copy per-layer frequencies during layer load. */
lie_status lie_cuda_qwen_attn_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_attn_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_branch_weights *,lie_error *);
lie_status lie_cuda_qwen_attn_rope_bind(lie_cuda_qwen_weight_prepare *,const lie_qwen_attn_weights *,
    lie_cuda_span original_f32_frequencies,lie_cuda_qwen_branch_weights *,lie_error *);
/* Original router first, then gate/up/down full routed + shared cat, original
 * complete expert pack and dimension3 stack. No per-expert whole-array reread.
 * Destinations are already admitted resident spans. */
lie_status lie_cuda_qwen_moe_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_moe_weights *,
    lie_cuda_span router,lie_cuda_span gate_up,lie_cuda_span down,lie_error *);
/* Complete layer destination fields preserve persistent array publication at
 * each original router/cat, expert stack and down-pack operation. */
lie_status lie_cuda_qwen_moe_prepare_resident(lie_cuda_qwen_weight_prepare *,const lie_qwen_moe_weights *,
    lie_cuda_qwen_layer_weights *,lie_error *);
/* Original hc_nvfp4 source order: BF16 down and optional injection, stacked
 * down rows, BF16 up, then F32 cscale (including a separate delta add).
 * Resident spans are caller-owned and retained after the preparation scope;
 * this does not admit or execute a full ModelOpt model. */
typedef struct {
    lie_cuda_span down,up,scale;
    uint32_t wide,low,streams,has_inject;
} lie_cuda_qwen_modelopt_hc_weights;
lie_status lie_cuda_qwen_modelopt_hc_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_hc_view *,lie_qwen_norm_mode,
    lie_cuda_qwen_modelopt_hc_weights *,lie_error *);
/* ModelOpt main-layer routed experts: the original stack of complete
 * per-expert checkpoint tensors, separate gate/up GPU pack, gate/up block
 * stack, down pack, then F32 global-scale arrays. Requires installed resident
 * allocation callbacks or preallocated outputs, and the same pinned source/
 * compute queue. Shared expert/router are separate original MoE phases. */
typedef struct {
    lie_cuda_span gate_up,down,up_scale,down_scale;
} lie_cuda_qwen_modelopt_routed_weights;
lie_status lie_cuda_qwen_modelopt_routed_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_routed_weights *,lie_error *);
/* Original weights.py::moe_nvfp4 router and BF16 shared branch, followed by
 * nvfp4_moe.expert4_from_bf16. Source matrices convert on GPU to BF16, router
 * and gate/up concatenate in source row order, then both shared matrices are
 * identity-scaled FP4-style bit tables. The MXFP8 shared face is separate. */
typedef struct {
    lie_cuda_span router;
    lie_cuda_span gate_up_bits,gate_up_scale,gate_up_scale2;
    lie_cuda_span down_bits,down_scale,down_scale2;
} lie_cuda_qwen_modelopt_plain_weights;
lie_status lie_cuda_qwen_modelopt_plain_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_plain_weights *,lie_error *);
/* Single-rank plain-shared main MoE source order: router/shared, then complete
 * routed gate/up/down checkpoint stacks and finally the packed grids. This
 * prepares weights only; model-level loader/forward dispatch is separate. */
typedef struct {
    lie_cuda_qwen_modelopt_plain_weights plain;
    lie_cuda_qwen_modelopt_routed_weights routed;
} lie_cuda_qwen_modelopt_plain_moe_weights;
lie_status lie_cuda_qwen_modelopt_plain_moe_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_plain_moe_weights *,lie_error *);
/* Original shared `face` MXFP8 branch. Gate/up rows and their E8M0 scales are
 * concatenated in checkpoint order before Mx8Linear.from_checkpoint; down is
 * a one-part face. Block-FP8 shared faces retain a separate route. */
typedef struct {
    lie_cuda_span weight,scale;
    uint32_t rows,columns,padded_rows;
} lie_cuda_qwen_modelopt_mx_face_weights;
typedef struct {
    lie_cuda_span router;
    lie_cuda_qwen_modelopt_mx_face_weights gate_up,down;
} lie_cuda_qwen_modelopt_mx_shared_weights;
lie_status lie_cuda_qwen_modelopt_mx_shared_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_mx_shared_weights *,lie_error *);
typedef struct {
    lie_cuda_qwen_modelopt_mx_shared_weights shared;
    lie_cuda_qwen_modelopt_routed_weights routed;
} lie_cuda_qwen_modelopt_mx_moe_weights;
lie_status lie_cuda_qwen_modelopt_mx_moe_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_mx_moe_weights *,lie_error *);
/* Pure FP8_PB_WO shared face: scale_inv is expanded from 128x128 checkpoint
 * blocks to F32 [N,K/64] separately for each projection, concatenated with
 * its weight rows, then packed to Fp8BlockLinear's fragment/F32 tile order. */
typedef struct {
    lie_cuda_span weight,scale;
    uint32_t rows,columns,padded_rows;
} lie_cuda_qwen_modelopt_block_face_weights;
typedef struct {
    lie_cuda_span router;
    lie_cuda_qwen_modelopt_block_face_weights gate_up,down;
} lie_cuda_qwen_modelopt_block_shared_weights;
lie_status lie_cuda_qwen_modelopt_block_shared_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_block_shared_weights *,lie_error *);
typedef struct {
    lie_cuda_qwen_modelopt_block_shared_weights shared;
    lie_cuda_qwen_modelopt_routed_weights routed;
} lie_cuda_qwen_modelopt_block_moe_weights;
lie_status lie_cuda_qwen_modelopt_block_moe_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_block_moe_weights *,lie_error *);
/* General original `face` representation for an E4M3 shared gate. A pure
 * MXFP8 face is one run; a face containing block-FP8 keeps its consecutive
 * block and plain-BF16 runs for `Concat` in the original output-row order.
 * scale is E8M0 bytes for MXFP8, F32 tiles for block-FP8, absent for plain. */
typedef struct {
    lie_qwen_dense_kind kind;
    uint32_t row_offset,rows,columns,padded_rows;
    /* MXFP8 prefill: 0=not yet prepared, 1=all tiled E8M0 bytes in [3,134],
     * 2=predicate false. Preparation resolves the original GPU predicate
     * before publishing the run to a prompt consumer. */
    uint32_t mx_prompt_fold;
    lie_cuda_span weight,scale,prefill_groups;
} lie_cuda_qwen_modelopt_face_run;
typedef struct {
    uint32_t count,rows,columns,force_lane;
    lie_cuda_qwen_modelopt_face_run run[LIE_QWEN_DENSE_FACE_PART_LIMIT];
} lie_cuda_qwen_modelopt_face_weights;
/* The same pinned dense/face loader serves ordinary GDN, attention and head
 * projections as well as shared experts. Each ordered run owns resident GPU
 * arrays. The first MXFP8 prompt predicate is resolved on the preparation
 * stream so the prompt can select the pinned lane/GEMM branch. */
lie_status lie_cuda_qwen_modelopt_dense_face_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_dense_face *,lie_cuda_qwen_modelopt_face_weights *,lie_error *);
/* weights.py::gdn_nvfp4 and attention_nvfp4 load order, single rank.
 * GDN first constructs q/k/v I64 channel indices on GPU, then selects the
 * BF16 conv rows on GPU after input-face loading, even when TP1 is identity.
 * Other parameters: A_log F32, dt_bias F32, norm BF16.
 * Attention parameters: q/k/index-q/index-k F32 cscale. */
typedef struct {
    lie_cuda_qwen_modelopt_face_weights input,output;
    lie_cuda_span parameter[4];
    uint32_t parameter_count[4],kind;
} lie_cuda_qwen_modelopt_branch_weights;
lie_status lie_cuda_qwen_modelopt_branch_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_branch_view *,uint32_t kind,lie_qwen_norm_mode,
    lie_cuda_qwen_modelopt_branch_weights *,lie_error *);
typedef struct {
    lie_cuda_span router;
    lie_cuda_qwen_modelopt_face_weights gate_up,down;
} lie_cuda_qwen_modelopt_face_shared_weights;
lie_status lie_cuda_qwen_modelopt_face_shared_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_face_shared_weights *,lie_error *);
typedef struct {
    lie_cuda_qwen_modelopt_face_shared_weights shared;
    lie_cuda_qwen_modelopt_routed_weights routed;
} lie_cuda_qwen_modelopt_face_moe_weights;
lie_status lie_cuda_qwen_modelopt_face_moe_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_moe_weights *,lie_cuda_qwen_modelopt_face_moe_weights *,lie_error *);
/* Complete one-rank decoder layer weight order from weights.py::layer:
 * attention HC, MLP HC, GDN/attention branch, then MoE. An attached PLE is
 * loaded at the separate original post-layer phase by the outer owner. */
typedef struct {
    lie_cuda_qwen_modelopt_hc_weights hc[2];
    lie_cuda_qwen_modelopt_branch_weights branch;
    uint32_t kind,shared_face;
    union {
        lie_cuda_qwen_modelopt_plain_moe_weights plain;
        lie_cuda_qwen_modelopt_face_moe_weights face;
    } moe;
} lie_cuda_qwen_modelopt_layer_weights;
lie_status lie_cuda_qwen_modelopt_layer_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_layer_view *,lie_qwen_norm_mode,
    lie_cuda_qwen_modelopt_layer_weights *,lie_error *);
/* ModelOpt weights.load's global points around the decoder loop. Embedding
 * precedes all layers; mixer and head follow the last layer and its PLE.
 * The existing RoPE API stays separate so a configured draft head can be
 * loaded between head and RoPE at the original point.
 * BF16 embedding source ownership transfers directly when the resident
 * allocator supports it. Non-BF16 source casts on the same GPU queue. */
typedef struct {
    lie_cuda_span embedding;
    uint32_t vocab,hidden;
} lie_cuda_qwen_modelopt_embedding_weights;
lie_status lie_cuda_qwen_modelopt_embedding_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_global_view *,lie_cuda_qwen_modelopt_embedding_weights *,lie_error *);
typedef struct {
    lie_cuda_qwen_modelopt_hc_weights mixer;
    lie_cuda_qwen_modelopt_face_weights head;
} lie_cuda_qwen_modelopt_tail_weights;
lie_status lie_cuda_qwen_modelopt_tail_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_global_view *,lie_qwen_norm_mode,
    lie_cuda_qwen_modelopt_tail_weights *,lie_error *);
/* ModelOpt ple_nvfp4: verify the three GPU I64 hash vectors before opening
 * mapped table shards. Each copy has its original HOST synchronization. The
 * same checked view must then supply scale and resident projection loading. */
lie_status lie_cuda_qwen_modelopt_ple_check(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_ple_view *,lie_error *);
/* Publish the same retired GPU -> HOST constants to the shared mapped-table
 * binding. No second checkpoint payload read or device synchronization. */
lie_status lie_cuda_qwen_modelopt_ple_check_table(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_ple_view *,lie_qwen_ple_weights *,lie_error *);
/* Original per-table scalar read; which=0 is weight_scale and which=1 is
 * weight_scale_2 for NVFP4 tables. Absent scalars resolve to 1. */
lie_status lie_cuda_qwen_modelopt_ple_scale(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_ple_view *,uint32_t which,float *,lie_error *);
typedef struct {
    lie_cuda_span key,value,norm_key,norm_query,norm_conv,conv;
    uint32_t key_rows,value_rows,columns,conv_taps;
} lie_cuda_qwen_modelopt_ple_weights;
/* Invoke after check, mapping/scale and table prefetch. GPU read order is
 * conv, key, value, then the three F32 cscale norms. BF16 source ownership
 * transfers directly when the persistent owner permits it. */
lie_status lie_cuda_qwen_modelopt_ple_prepare(lie_cuda_qwen_weight_prepare *,
    const lie_qwen_modelopt_ple_view *,lie_qwen_norm_mode,
    lie_cuda_qwen_modelopt_ple_weights *,lie_error *);
/* Original three GPU -> CPU I64 checks; each concrete copy retires before the
 * existing C17 token/hash metadata check. This HOST synchronization belongs
 * specifically to original cold validation, never serving/inference. */
lie_status lie_cuda_qwen_ple_check(lie_cuda_qwen_weight_prepare *,const lie_qwen_model_weights *,uint32_t ordinal,lie_error *);
/* After original table maps and before table prefetch: Reader.get, original
 * .float() device conversion, then one retired HOST scalar read. Missing
 * weight_scale publishes exactly 1 without device work. Failure retains any
 * pending copy destination and source/temporary loans in the loading scope. */
lie_status lie_cuda_qwen_ple_scale(lie_cuda_qwen_weight_prepare *,const lie_qwen_ple_weights *,float *,lie_error *);
/* Invoke after ple_check, table mapping/scale and prefetch dispatch. Conv is
 * fetched before key/value projections and the three norm conversions. */
lie_status lie_cuda_qwen_ple_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_ple_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_ple_weights *,lie_error *);
/* Both original pre-FC norms precede either FC read/pack. The MTP layer/mixer
 * are prepared separately with their normal typed component functions. */
lie_status lie_cuda_qwen_mtp_fc_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_mtp_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_mtp_weights *,lie_error *);
/* Original plain q4 projection (lm_head included): named complete triple then
 * GPU packing into the supplied resident matrix. Raw embedding stays on the
 * original direct Reader path and does not call this packed projection helper. */
lie_status lie_cuda_qwen_matrix_prepare(lie_cuda_qwen_weight_prepare *,const lie_affine4 *,
    uint32_t layout,lie_cuda_qwen_matrix *,lie_error *);
/* Complete original typed decoder/MTP layer composition: attention HC, MLP
 * HC, the configured GDN/attention branch, then MoE. Attached PLE has its own
 * original check/table-startup/projection phase. No group publication or wait.
 * Complete MTP composition excludes separately prepared draft head and global
 * RoPE binding; both are controlled at their original outer loading points. */
lie_status lie_cuda_qwen_layer_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_layer_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_layer_weights *,lie_error *);
lie_status lie_cuda_qwen_mtp_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_mtp_weights *,
    lie_qwen_norm_mode,lie_cuda_qwen_mtp_weights *,lie_error *);
/* Original reduced head: reread complete lm_head triple, index_select each
 * GPU plane using the already-uploaded resident I64 out->ids, then pack.
 * Actual device SM/grid limits are admitted by the calling cold-loader owner.
 * ALL has no separate catalogue and continues to borrow the main head. */
lie_status lie_cuda_qwen_draft_prepare(lie_cuda_qwen_weight_prepare *,const lie_qwen_draft_weights *,
    uint32_t multiprocessors,uint32_t max_grid_y,lie_cuda_qwen_draft_weights *,lie_error *);
/* Metadata only; loans and pending HOST copy retention are not completion. */
lie_status lie_cuda_qwen_weight_prepare_snapshot(lie_cuda_qwen_weight_prepare *,lie_cuda_qwen_weight_prepare_state *,lie_error *);
/* Already captured original device launch limits; metadata only, no SDK query. */
lie_status lie_cuda_qwen_weight_prepare_limits(lie_cuda_qwen_weight_prepare *,uint32_t *multiprocessors,uint32_t *max_grid_y,lie_error *);
lie_status lie_cuda_qwen_weight_prepare_close(lie_cuda_qwen_weight_prepare **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
