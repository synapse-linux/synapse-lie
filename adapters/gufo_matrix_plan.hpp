// SPDX-License-Identifier: MIT
// Transitional model descriptor binding, not owned numerical/model execution.
#ifndef LIE_GUFO_MATRIX_PLAN_HPP
#define LIE_GUFO_MATRIX_PLAN_HPP
#include "lie/qwen_matrix.h"
#include <cstdio>
#ifdef LIE_GUFO_QWEN_MATRIX_PLAN
#include "gufo-state/access.hpp"
namespace lie_gufo {
inline lie_status bind_model_matrices(gufo::models::qwen38_flash_next::Model& model,
    const lie_qwen_output_binding& expected,lie_qwen_matrix_observer& observer,
    lie_error *error) {
    using gufo::models::qwen38_flash_next::LieStateAccess;
    const auto& device=LieStateAccess::MatrixDevice(model);
    const auto& output=device.output();
    if(static_cast<uint32_t>(output.lie_source_type)!=expected.storage_type||
       output.cols!=expected.k||output.rows!=expected.m||
       (expected.tied_embedding&&output.data!=device.token_embd().data)) {
        if(error)std::snprintf(error->message,sizeof(error->message),"Qwen output binding changed during upload");
        return LIE_BACKEND_FAILED;
    }
    lie_qwen_matrix_observer_init(&observer,device.max_half_cols());
    lie_status status=LIE_OK;
    const auto bind=[&](const auto& tensor,const char *role){
        if(status!=LIE_OK||tensor.empty())return;
        status=lie_qwen_matrix_observer_bind(&observer,role,
            static_cast<uint32_t>(tensor.lie_source_type),static_cast<uint32_t>(tensor.type),
            tensor.cols,tensor.rows,tensor.lie_matrix_plan,error);
    };
    const auto mixer=[&](const auto& value,const char *down,const char *up){
        bind(value.down,down);bind(value.up,up);
        // Inject/norm are fused operators, not Dense consumers.
    };
    const auto layer=[&](const auto& value){
        mixer(value.hc_attn,"hc.attn.down","hc.attn.up");
        mixer(value.hc_ffn,"hc.ffn.down","hc.ffn.up");
        bind(value.ssm_in,"ssm.input.stack");bind(value.ssm_qkv,"ssm.qkv");
        bind(value.ssm_gate,"ssm.gate");bind(value.ssm_alpha_beta,"ssm.alpha.beta");
        bind(value.ssm_out,"ssm.output");bind(value.attn_qkv,"attn.qkv.stack");
        bind(value.attn_q,"attn.q");bind(value.attn_k,"attn.k");bind(value.attn_v,"attn.v");
        bind(value.attn_out,"attn.output");bind(value.indexer_q,"indexer.q");bind(value.indexer_k,"indexer.k");
        bind(value.ple_key,"ple.key");bind(value.ple_value,"ple.value");bind(value.router,"router.stack");
        bind(value.shexp_gate,"shared.gate");bind(value.shexp_up,"shared.up");bind(value.shexp_down,"shared.down");
        bind(value.nextn_fc_embedding,"mtp.embedding");bind(value.nextn_fc_hidden,"mtp.hidden");
        mixer(value.nextn_head,"mtp.head.down","mtp.head.up");
    };
    bind(output,"output");mixer(device.hc_head(),"head.down","head.up");
    for(const auto& value:device.layers())layer(value);
    if(device.has_mtp())layer(device.mtp());
    if(status==LIE_OK && output.lie_planar_vocabulary.mirror)
        status=lie_qwen_matrix_observer_bind_planar(&observer,output.lie_matrix_plan,error);
#ifdef LIE_GUFO_MOE_Q8_REUSE_C1
    if(status==LIE_OK && LieStateAccess::MoeQ8Reuse(model))
        status=lie_qwen_matrix_observer_bind_moe_q8_reuse(&observer,error);
#endif
#ifdef LIE_GUFO_FUSED_ROUTER_C1
    if(status==LIE_OK && LieStateAccess::FusedRouter(model))
        status=lie_qwen_matrix_observer_bind_fused_router(&observer,error);
#endif
#ifdef LIE_GUFO_GREEDY_VOCABULARY
    if(status==LIE_OK && LieStateAccess::GreedyVocabulary(model))
        status=lie_qwen_matrix_observer_bind_greedy(&observer,output.lie_matrix_plan[1],error);
#endif
    if(status==LIE_OK && lie_qwen_model_q8_cu_route()==LIE_QWEN_DENSE_Q8_K_WEIGHT_HINT) {
        const auto hint=lie_qwen_matrix_observer_bind_q8_weight_hint(&observer,nullptr);
        if(hint!=LIE_OK && hint!=LIE_UNSUPPORTED) {
            status=hint;
            if(error)std::snprintf(error->message,sizeof(error->message),"Q8 weight-hint observation binding failed");
        }
    }
#if defined(LIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN) && LIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN
    if(status==LIE_OK)
        status=lie_qwen_matrix_observer_bind_generic_cu(&observer,error);
#endif
    return status;
}
}
#endif
#endif
