# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
include("${REPOSITORY}/tests/qwen_hc_mix_parallel_recipe.cmake")
foreach(fragment
    "lie_qwen_hqv_ticket q8_norm_view;"
    "prefill_phase&&!session.mtp_enabled_&&!speculative"
    "!session.LieSteeringActive()&&MtpTracePosition()==UINT32_MAX"
    "nullptr,allow_q8_view?&q8_norm_view:nullptr"
    "nullptr,allow_q8_view?&q8_norm_view:nullptr,&q4_residual)"
    "q4_residual.pending ? nullptr : s_.block_out"
    "lie_hip_qwen_hc_q4_residual_resume"
    [=[const bool enabled = lie_kernel_variant_enabled(false,
      std::getenv("LIE_QWEN_Q4_PP2048_EPILOGUES"))]=]
    "q4_residual->packed_mix_only && packed_q4"
    "lie_hip_qwen_hc_q4_residual_mix_packed_ffn : lie_hip_qwen_hc_q4_residual_mix"
    "launch_mix(&view_binding,q4_residual,stream_)"
    "lie_qwen_gated_dense_pre_route(&shared) == LIE_QWEN_GATED_SHARED_HALF"
    "scales ? nullptr : s_.xn,scales,norm_half"
    "fuse_q4_next && deferred_ticket && request.inject.rows == 4"
    "deferred_ticket,q4_next_norm,next_weights,s_.inject"
    "(q4_norm.rows && epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_RAW_F16)"
    "(!reused_deferred && !fused_inject)"
    "lie_qwen_hc_norm_publish(q4_next_norm,res,gamma,scales,n_tokens)"
    "epilogue_route.kind!=LIE_QWEN_HC_EPILOGUE_RAW_F16"
    "lie_qwen_hc_norm_matches(q4_next_norm,res,m.norm.f32(),n_tokens)"
    "lie_hip_qwen_hc_q4_norm_mix(m.up.data,s_.hc_gate,&q4_norm"
    "Q4 deferred norm has no exact half down reader"
    "if (keep_f32_experts) return true"
    "Q4 deferred residual retirement failed"
    "lie_qwen_hqv_valid(&binding)"
    "lie_hip_qwen_hc_q8_norm_view_produce(&binding,c.rms_eps,stream_)"
    "lie_qwen_hqv_fail(q8_view)"
    "Accepted producer: never fall back"
    "lie_qwen_stage_match(&stage_cache_,LIE_QWEN_STAGE_F16"
    "lie_qwen_hqv_take(q8_view,&expected,eligible,half_ready || packed_q4)"
    "q4_residual->pending && q4_residual->panel32_input"
    "if (!q4_residual->panel32_input) publish_half()"
    "if (!packed_q4) PrepareHalfInput(s_.xn, n_tokens, c.HcDim())"
    "ffn_panel32 && start_pos == 0"
    "No stale F32 fallback"
    "reused_materialized || reused_deferred || use_q8_view"
    "!use_q8_view && parallel_enabled"
    "lie_hip_qwen_hc_q8_norm_view_mix(&view_binding,stream_)"
    "span(LIE_QWEN_HQV_NORM_HALF,s_.x_half,n*dim*2)"
    "span(LIE_QWEN_HQV_MIX_HALF,s_.x_half,n*h*2)"
    "s_.hc_gate+n*c.hc_low_rank,n*4*4"
    "lie_qwen_hqv_enabled(qualified_target"
    "LIE_QWEN_HC_Q8_NORM_VIEW_ENABLED"
    "LIE_DIAG_HC_Q8_NORM_VIEW")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC normalized-view owner/phase/fallback lost ${fragment}")
  endif()
endforeach()
if(format_code MATCHES "q8_norm_view|lie_qwen_hqv_|q4_next_norm")
  message(FATAL_ERROR "Format-only caller acquired HC normalized view")
endif()
foreach(fragment "option(LIE_QWEN_HC_Q8_NORM_VIEW_DIAGNOSTIC"
    "exact HC normalized-view model comparison\" OFF)"
    [=[LIE_QWEN_HC_Q8_NORM_VIEW_ENABLED=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>]=]
    "HC normalized view requires optimized gfx1151")
  string(FIND "${runtime}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC normalized-view build gate lost ${fragment}")
  endif()
endforeach()
message(STATUS "HC normalized-view ${HC_MOE_SIGNATURE} shared owner, stage alias, phase and failure propagation PASS; NOT-INFERENCE")
