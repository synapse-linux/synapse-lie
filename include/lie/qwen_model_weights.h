/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_MODEL_WEIGHTS_H
#define LIE_QWEN_MODEL_WEIGHTS_H
#include "lie/qwen_io_weights.h"
#include "lie/qwen_gdn_weights.h"
#include "lie/qwen_attn_weights.h"
#include "lie/qwen_moe_weights.h"
#include "lie/qwen_ple_weights.h"
#include "lie/qwen_draft_weights.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_qwen_model_weights lie_qwen_model_weights;
typedef struct lie_qwen_mtp_weights lie_qwen_mtp_weights;
typedef struct lie_qwen_draft_weights lie_qwen_draft_weights;
typedef struct {
    lie_qwen_hc_weights *hc[2];
    lie_qwen_gdn_weights *gdn;
    lie_qwen_attn_weights *attention;
    lie_qwen_moe_weights *moe;
    lie_qwen_hc_weight_layout hc_layout[2];
    lie_qwen_gdn_weight_layout gdn_layout;
    lie_qwen_attn_weight_layout attention_layout;
    lie_qwen_moe_weight_layout moe_layout;
    uint64_t payload_bytes,packed_bytes,staging_bytes;
} lie_qwen_layer_weights;
typedef struct {
    uint64_t payload_bytes,packed_bytes,staging_bytes,deferred_table_bytes,hash_constant_bytes;
    uint64_t global_payload_bytes,global_packed_bytes;
    uint32_t decoder_layers,ple_count;
} lie_qwen_model_weight_info;
typedef struct {
    uint64_t payload_bytes,packed_bytes,staging_bytes,temporary_device_bytes;
} lie_qwen_model_weight_group;
/* Complete text-backbone catalogue, including every decoder layer and PLE,
 * embedding and final mixer/head. A configured one-layer affine4 MTP module
 * and its original default reduced draft head are bound and accounted by
 * default; vision weights remain separate.
 * Binding is metadata-only: no norm calibration, table payload, GPU allocation
 * or forward. Borrows the pinned index and copies configuration; all returned
 * layer/component pointers are immutable loans, never close them individually.
 * Exclusive close follows every loader/session user, before index close. */
lie_status lie_qwen_model_weights_bind(const lie_weight_index *,const lie_qwen_mlx_config *,lie_qwen_model_weights **,lie_error *);
/* Additive original draft-vocabulary selection. NULL retains default. ALL
 * keeps no second lm_head catalogue/packing/ID map; MTP uses main head. */
lie_status lie_qwen_model_weights_bind_selected(const lie_weight_index *,const lie_qwen_mlx_config *,const lie_qwen_draft_selection *,lie_qwen_model_weights **,lie_error *);
/* Explicit original loading choice, independent of a request's AR/MTP mode.
 * load_mtp is 0 or 1; depth0 selects 0, every positive engine depth selects 1.
 * With 0, neither MTP nor the unused draft selection is inspected/bound.
 * Checkpoint capability is copied unchanged, while config() describes the
 * modules actually bound for State/workspace planning. Legacy bind functions
 * select 1 and keep their existing default behavior. Metadata-only. */
lie_status lie_qwen_model_weights_bind_load(const lie_weight_index *,const lie_qwen_mlx_config *,uint32_t load_mtp,const lie_qwen_draft_selection *,lie_qwen_model_weights **,lie_error *);
void lie_qwen_model_weights_close(lie_qwen_model_weights **);
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *);
const lie_qwen_mlx_config *lie_qwen_model_weights_checkpoint_config(const lie_qwen_model_weights *);
/* Immutable borrowed metadata; parent lifetime is unchanged. */
const lie_weight_index *lie_qwen_model_weights_index(const lie_qwen_model_weights *);
lie_status lie_qwen_model_weights_info(const lie_qwen_model_weights *,lie_qwen_model_weight_info *,lie_error *);
/* Arena bytes include 16-byte alignment between objects. Staging is the peak
 * requested host allocation; temporary_device_bytes is additional to the arena.
 * Group 0 is global, 1..layers decoder, then PLE ordinals and optional MTP.
 * Existing group IDs and public structure layouts are unchanged. */
lie_status lie_qwen_model_weights_group(const lie_qwen_model_weights *,uint32_t,lie_qwen_model_weight_group *,lie_error *);
uint32_t lie_qwen_model_weights_groups(const lie_qwen_model_weights *);
const lie_qwen_mtp_weights *lie_qwen_model_weights_mtp(const lie_qwen_model_weights *);
const lie_qwen_draft_weights *lie_qwen_model_weights_draft(const lie_qwen_model_weights *);
const lie_qwen_layer_weights *lie_qwen_model_weights_layer(const lie_qwen_model_weights *,uint32_t);
const lie_qwen_io_weights *lie_qwen_model_weights_io(const lie_qwen_model_weights *);
const lie_qwen_hc_weights *lie_qwen_model_weights_mixer(const lie_qwen_model_weights *);
const lie_qwen_ple_weights *lie_qwen_model_weights_ple(const lie_qwen_model_weights *,uint32_t ordinal);
/* Exclusive loading-owner calibration/check. Reads bounded normalization and
 * shipped PLE constants only; verification failure revokes the prior result.
 * A copy of the verified norm convention is required before any device load.
 * Do not reverify while a device loader/session borrows this catalogue. */
lie_status lie_qwen_model_weights_verify(lie_qwen_model_weights *,lie_error *);
lie_status lie_qwen_model_weights_norm(const lie_qwen_model_weights *,lie_qwen_norm_convention *,lie_error *);
/* Exclusive native cold-loader path. Revoke before borrowing the unverified
 * metadata catalogue. Accept only after actual GPU calibration and every PLE
 * check; verifies calibration geometry but reads no payload. No serving user
 * may borrow the catalogue during either mutation. */
void lie_qwen_model_weights_revoke(lie_qwen_model_weights *);
lie_status lie_qwen_model_weights_accept_gpu_norm(lie_qwen_model_weights *,const lie_qwen_norm_convention *,lie_error *);
/* Exclusive cold-loader check using the original already-retired GPU -> HOST
 * constants. Updates only the PLE binding's verification state, not immutable
 * catalogue geometry or calibration; no additional constant payload read. */
lie_status lie_qwen_model_weights_check_ple_views(const lie_qwen_model_weights *,uint32_t ordinal,
    const lie_qwen_ple_constant_views *,lie_error *);
void lie_qwen_model_weights_uncheck_ple(const lie_qwen_model_weights *,uint32_t ordinal);
#ifdef __cplusplus
}
#endif
#endif
