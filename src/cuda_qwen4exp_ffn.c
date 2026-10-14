/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_ffn.h"
#include "cuda_qwen4exp_ffn_internal.h"
#include "cuda_qwen4exp_hc_readout_internal.h"
#include "cuda_qwen4exp_hc_internal.h"
#include <stdio.h>
#include <stdint.h>

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
static int overlaps(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return an && bn && (x < y ? y - x < an : x - y < bn);
}

lie_status lie_cuda_qwen4exp_ffn_validate(
    const lie_cuda_qwen4exp_ffn_args *a,
    lie_cuda_qwen4exp_ffn_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_FFN_ABI ||
        a->struct_bytes != sizeof(*a))
        return invalid(e, "Invalid Qwen4Exp FFN ABI");
    lie_cuda_qwen4exp_ffn_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_hc_readout_validate(&a->readout, &sizes.readout, e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_moe_validate(&a->moe, &sizes.moe, e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_hc_grouped_validate(
        &a->grouped_writeback, &sizes.grouped_writeback, e);
    if (st != LIE_OK) return st;

    const lie_cuda_qwen4exp_hc_readout_args *r = &a->readout;
    const lie_cuda_qwen4exp_moe_args *m = &a->moe;
    const lie_cuda_qwen4exp_hc_grouped_args *w = &a->grouped_writeback;
    if (r->mode != m->mode ||
        w->expert_output_f32!=(m->mode==LIE_CUDA_QMM_DECODE) ||
        r->rows != m->rows || r->rows != w->rows || r->stream != m->stream ||
        r->stream != w->stream || r->mixed.data != m->x.data ||
        r->injection.data != w->inject.data || r->h.data != w->h.data ||
        r->h.data != w->hout.data || r->pss.data != w->pss.data ||
        m->expert_outputs.data != w->expert_outputs.data ||
        m->route_weights.data != w->route_weights.data ||
        m->logits.data != w->logits.data || m->status.data != w->fault.data)
        return invalid(e, "Qwen4Exp FFN components do not share the expected ordered row and state loans");

    const lie_cuda_span readout_spans[] = {
        r->norm.encoded, r->down.encoded, r->up.encoded, r->inject_weight.encoded,
        r->h, r->pss, r->normed, r->down_logits, r->inject_logits,
        r->activations, r->up_output, r->mixed, r->injection
    };
    const uint64_t readout_bytes[] = {
        sizes.readout.norm_weight_bytes, sizes.readout.down_weight_bytes,
        sizes.readout.up_weight_bytes, sizes.readout.inject_weight_bytes,
        sizes.readout.h_bytes, sizes.readout.pss_bytes, sizes.readout.normed_bytes,
        sizes.readout.down_logits_bytes, sizes.readout.inject_logits_bytes,
        sizes.readout.activation_bytes, sizes.readout.up_output_bytes,
        sizes.readout.mixed_bytes, sizes.readout.injection_bytes
    };
    const lie_cuda_span moe_spans[] = {
        m->x, m->router.encoded, m->shared_router.encoded,
        m->gate_experts.encoded, m->up_experts.encoded, m->down_experts.encoded,
        m->shared_gate.encoded, m->shared_up.encoded, m->shared_down.encoded,
        m->router_logits, m->shared_logit, m->logits, m->expert_ids,
        m->route_weights, m->routed_activations, m->shared_gate_logits,
        m->shared_up_logits, m->shared_activations, m->shared_down_output,
        m->expert_outputs, m->status, m->route_members, m->route_items,
        m->route_counts, m->route_rank, m->route_hist,
        m->packed_gate_up,m->packed_down
    };
    const uint64_t moe_bytes[] = {
        sizes.moe.input_bytes, sizes.moe.router_weight_bytes,
        sizes.moe.shared_router_weight_bytes,
        m->gate_experts.packed_only?0u:sizes.moe.gate_weight_bytes,
        m->up_experts.packed_only?0u:sizes.moe.up_weight_bytes,
        m->down_experts.packed_only?0u:sizes.moe.down_weight_bytes,
        sizes.moe.shared_gate_weight_bytes, sizes.moe.shared_up_weight_bytes,
        sizes.moe.shared_down_weight_bytes, sizes.moe.router_logits_bytes,
        sizes.moe.shared_logit_bytes, sizes.moe.logits_bytes,
        sizes.moe.expert_id_bytes, sizes.moe.route_weight_bytes,
        sizes.moe.routed_activation_bytes, sizes.moe.shared_gate_logits_bytes,
        sizes.moe.shared_up_logits_bytes, sizes.moe.shared_activation_bytes,
        sizes.moe.shared_down_bytes, sizes.moe.expert_output_bytes,
        sizes.moe.status_bytes, sizes.moe.route_plan.members_bytes,
        sizes.moe.route_plan.items_bytes, sizes.moe.route_plan.counts_bytes,
        sizes.moe.route_plan.rank_bytes, sizes.moe.route_plan.hist_bytes,
        m->packed_gate_up.bytes,m->packed_down.bytes
    };
    const lie_cuda_span hc_spans[] = {w->h, w->hout, w->pss, w->inject,
        w->expert_outputs, w->route_weights, w->logits, w->fault};
    const uint64_t hc_bytes[] = {sizes.grouped_writeback.h, sizes.grouped_writeback.h,
        sizes.grouped_writeback.pss, sizes.grouped_writeback.inject,
        sizes.grouped_writeback.expert_outputs, sizes.grouped_writeback.route_weights,
        sizes.grouped_writeback.logits, sizes.grouped_writeback.fault};
    for (size_t i = 0; i < sizeof(readout_spans) / sizeof(readout_spans[0]); ++i) {
        for (size_t j = 0; j < sizeof(moe_spans) / sizeof(moe_spans[0]); ++j) {
            if (i == 11u && j == 0u) continue;
            if (overlaps(readout_spans[i], readout_bytes[i], moe_spans[j], moe_bytes[j]))
                return invalid(e, "Qwen4Exp HC readout and MoE workspaces overlap");
        }
        for (size_t j = 0; j < sizeof(hc_spans) / sizeof(hc_spans[0]); ++j) {
            if ((i == 4u && (j == 0u || j == 1u)) ||
                (i == 5u && j == 2u) || (i == 12u && j == 3u))
                continue;
            if (overlaps(readout_spans[i], readout_bytes[i], hc_spans[j], hc_bytes[j]))
                return invalid(e, "Qwen4Exp HC readout and grouped write-back workspaces overlap");
        }
    }
    for (size_t i = 0; i < sizeof(moe_spans) / sizeof(moe_spans[0]); ++i) {
        for (size_t j = 0; j < sizeof(hc_spans) / sizeof(hc_spans[0]); ++j) {
            if ((i == 19u && j == 4u) || (i == 13u && j == 5u) ||
                (i == 11u && j == 6u) || (i == 20u && j == 7u))
                continue;
            if (overlaps(moe_spans[i], moe_bytes[i], hc_spans[j], hc_bytes[j]))
                return invalid(e, "Qwen4Exp MoE and grouped write-back workspaces overlap");
        }
    }
    *out = sizes;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_ffn_continue_enqueue(const lie_cuda_qwen4exp_ffn_args *a,
    uint32_t normalized,const lie_cuda_qwen4exp_hc_readout_args *next,lie_error *e) {
    lie_cuda_qwen4exp_ffn_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_ffn_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    (void)sizes;
    if(next) {
        st=lie_cuda_qwen4exp_hc_grouped_norm_validate(&a->grouped_writeback,next,e);
        if(st!=LIE_OK)return st;
    }
    st = normalized?lie_cuda_qwen4exp_hc_readout_from_norm_enqueue(&a->readout,e):
        lie_cuda_qwen4exp_hc_readout_enqueue(&a->readout,e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_moe_enqueue(&a->moe, e);
    if (st != LIE_OK) return st;
    return next?lie_cuda_qwen4exp_hc_grouped_norm_enqueue(&a->grouped_writeback,next,e):
        lie_cuda_qwen4exp_hc_grouped_enqueue(&a->grouped_writeback,e);
}
lie_status lie_cuda_qwen4exp_ffn_enqueue(const lie_cuda_qwen4exp_ffn_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_ffn_continue_enqueue(a,0u,NULL,e);
}
lie_status lie_cuda_qwen4exp_ffn_from_norm_enqueue(
    const lie_cuda_qwen4exp_ffn_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_ffn_continue_enqueue(a,1u,NULL,e);
}
