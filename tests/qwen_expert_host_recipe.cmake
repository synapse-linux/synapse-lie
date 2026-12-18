# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
# Pinned source composition only. No HIP discovery, model or GPU use.
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(LIE_HIP_ARCHITECTURE gfx1151)
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON selected changed)
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
string(JSON code GET "${changed}" "${executor}")
# On IQ2_XXS/Q2_K, automatic_q4_profile is false. Its fused_gdn default
# must never decide whether the two upstream SSM readers can share input.
string(JSON engine GET "${changed}" "src/models/qwen38_flash_next/engine.cpp")
string(FIND "${engine}" [=[exec.lie_c1_q2_ssm_panel = options.decode_concurrency == 1 &&
            lie_kernel_variant_enabled(true, std::getenv("LIE_DIAG_QWEN_Q2_SSM_PANEL"));
        exec.lie_c1_q2_ssm_long_panel = exec.lie_c1_q2_ssm_panel &&
            lie_kernel_variant_enabled(LIE_QWEN_F32_HEAD_PAIR_ENABLED, std::getenv("LIE_DIAG_QWEN_Q2_SSM_LONG_PANEL"));]=] long_panel)
if(long_panel LESS 0)
  message(FATAL_ERROR "The Q2 release panel default requires C1 and the optimized F32 provider")
endif()
file(READ "${REPOSITORY}/cmake/gufo-runtime/CMakeLists.txt" provider)
string(FIND "${provider}" [=["${GUFO_SOURCE}/src/models/qwen38_flash_next/engine.cpp"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_F32_HEAD_PAIR_ENABLED=$<BOOL:${LIE_QWEN_F32_HEAD_PAIR_ENABLED}>"]=] engine_flag)
if(engine_flag LESS 0)
  message(FATAL_ERROR "The engine translation unit needs the same F32 capability as attention")
endif()
string(FIND "${code}" "lie_qwen_ssm_q2_panel_dispatch(options_.lie_c1_q2_ssm_panel,
                q2_panel, start_pos, n, session.max_context_, hc_state_.deferred.rows,
                options_.lie_c1_q2_ssm_long_panel)" q2_ssm)
if(q2_ssm LESS 0)
  message(FATAL_ERROR "The Q2 SSM input selector must be independent of Q4 GDN output fusion")
endif()
foreach(call IN ITEMS lie_qwen_experts_route_select lie_qwen_gated_experts_route_select
    lie_qwen_moe_host_admit lie_qwen_moe_host_dispatch_select lie_qwen_moe_q4_wide_down_eligible
    lie_qwen_moe_mxfp4_wide_down_eligible lie_qwen_moe_mxfp4_mixed_prefill_eligible
    lie_qwen_route_append_mixed_pair lie_hip_qwen_routed)
  string(FIND "${code}" "${call}(" found)
  if(found LESS 0)
    message(FATAL_ERROR "Selected expert host route is not bound to C17: ${call}")
  endif()
endforeach()
string(FIND "${code}" "lie_qwen_moe_host_admit(&host_request)" admit)
string(FIND "${code}" "RouteHints(n_tokens, error_msg, mixed_pairs, expert_major_pair)" hints)
string(FIND "${code}" "lie_qwen_moe_host_dispatch_select(" dispatch)
if(admit LESS 0 OR hints LESS 0 OR dispatch LESS 0 OR
   NOT admit LESS hints OR NOT hints LESS dispatch)
  message(FATAL_ERROR "MoeExperts admission/RouteHints/dispatch order changed")
endif()
foreach(guard IN ITEMS
    "lie_kernel_variant_enabled(true, std::getenv(\"LIE_DIAG_QWEN_MIXED_GATE_ORDER\"))"
    "true, std::getenv(\"LIE_DIAG_QWEN_Q4_MIXED_CONTINUED\")"
    "std::getenv(\"LIE_DIAG_QWEN_Q4_MIXED_LATE\")"
    "static const auto mixed_gate_limit = lie_qwen_moe_q4_mixed_gate_limit("
    "expert_major_pair = mixed_q4 && expert_major_enabled && iq2_scope &&"
    "iq2_scope->ordinary_prefill && lie_qwen_moe_q4_mixed_gate_prefix("
    "iq2_scope->context_capacity, mixed_gate_continuation, mixed_gate_limit)"
    "const auto gate_launch = Q4PrefillGateDsWeights(l, iq2_scope)"
    "? lie_hip_qwen_q4_gate_half_wave_ds : lie_hip_qwen_routed_mixed_pair;"
    "return gate_launch(&request, &binding, stream_);")
  string(FIND "${code}" "${guard}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Q4 expert-major admission lost a scope guard: ${guard}")
  endif()
endforeach()
string(JSON engine GET "${changed}" "src/models/qwen38_flash_next/engine.cpp")
string(FIND "${engine}" "exec.lie_c1_q4_prefill_profile = options.decode_concurrency == 1" q4_profile_c1)
if(q4_profile_c1 LESS 0)
  message(FATAL_ERROR "Automatic Q4 prefill lost its C1 guard")
endif()
string(FIND "${engine}" [=[exec.lie_c1_q4_extended_prefill = exec.lie_c1_q4_prefill_profile &&
            lie_kernel_variant_enabled(false, std::getenv("LIE_DIAG_QWEN_Q4_PREFILL_20K"));]=] q4_extension)
if(q4_extension LESS 0 OR code MATCHES "LIE_DIAG_QWEN_Q4_PREFILL_20K")
  message(FATAL_ERROR "The Q4 extension must be opt-in at engine creation, outside the forward path")
endif()
string(FIND "${engine}" [=[exec.lie_c1_q4_share_late_prefill = exec.lie_c1_q4_extended_prefill &&
            lie_kernel_variant_enabled(false, std::getenv("LIE_DIAG_QWEN_Q4_MTP_LATE_PREFILL"));]=] q4_share)
string(REGEX MATCHALL "share_late_q4" q4_consumers "${code}")
list(LENGTH q4_consumers q4_occurrences)
if(q4_share LESS q4_extension OR NOT q4_occurrences EQUAL 3 OR code MATCHES "LIE_DIAG_QWEN_Q4_MTP_LATE_PREFILL")
  message(FATAL_ERROR "Late Q4 sharing requires an explicit extended prompt and exactly two consumers")
endif()
foreach(expression IN ITEMS
    "const bool share_late_q4 = share_mtp_prompt && automatic_q4_profile &&\n      options_.lie_c1_q4_share_late_prefill;"
    "LazyMtpPrefill() && prefill_phase && !speculative && !correction_hidden"
    "lie_qwen_q4_prefill_chunk_selected(start_pos, n, session.max_context_, options_.lie_c1_q4_extended_prefill)"
    "const bool optimized_prompt = prefill_phase && !speculative &&"
    "options_.lie_c1_q4_prefill_profile && ordinary_prompt && !correction_hidden"
    "const auto& profile = Q4PrefillPlan(iq2_scope && iq2_scope->automatic_q4_profile)"
    "lie_qwen_q4_prefill_plan_resolve(true, &overrides)"
    "q4_profile.fused_gdn && !gdn_window8")
  string(FIND "${code}" "${expression}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Q4 profile selection lost its C17 or GPU caller: ${expression}")
  endif()
endforeach()
string(FIND "${code}" "if (compact_q4_final && keep_f32_experts && mxfp4_down && expert_major_pair &&" tail_guard)
string(FIND "${code}" "lie_hip_qwen_q4_select_last_route_tiles(" tail_tiles)
string(FIND "${code}" "if (compact_q4_final && q4_residual.pending)" tail_retire)
string(FIND "${code}" "lie_hip_qwen_hc_q4_retire_last(" tail_launch)
if(tail_guard LESS 0 OR tail_tiles LESS 0 OR tail_retire LESS 0 OR tail_launch LESS 0 OR
   NOT tail_guard LESS tail_tiles OR NOT tail_tiles LESS tail_retire OR NOT tail_retire LESS tail_launch)
  message(FATAL_ERROR "Compact Q4 route selection or deferred residual retirement lost its guard")
endif()
string(FIND "${code}" "if (!direct_last_route && ExpertMatrixRows(n_tokens))" direct_skip_counts)
string(FIND "${code}" "lie_hip_qwen_q4_build_last_route(" direct_map)
string(FIND "${code}" "Q4 direct last route submission failed" direct_error)
if(direct_skip_counts LESS 0 OR direct_map LESS 0 OR direct_error LESS 0 OR
   NOT direct_skip_counts LESS direct_map OR NOT direct_map LESS direct_error)
  message(FATAL_ERROR "Direct Q4 final route lost its count bypass or submission check")
endif()
string(FIND "${code}" "const bool same_shape = a.type == b.type" prior_gate)
string(FIND "${code}" "const bool tiled =\n      (prefill_phase || n_rows > 4 * kVecBatch)" prior_tile)
string(FIND "${code}" "const bool iq2_wmma = ExpertMatrixRows(n_tokens)" prior_moe)
if(NOT prior_gate LESS 0 OR NOT prior_tile LESS 0 OR NOT prior_moe LESS 0)
  message(FATAL_ERROR "Selected expert source still owns the previous host predicates")
endif()
string(JSON batch_code GET "${changed}" "src/models/qwen38_flash_next/kernels/rocm/batch.cpp")
string(FIND "${batch_code}" "if (narrow_q4 && allow_narrow_q4_down && batch_mxfp4_down" q4_ar_guard)
string(FIND "${batch_code}" "verify_router || lie_kernel_variant_enabled(true, router_mode)" q4_router_default)
string(FIND "${batch_code}" "lie_qwen_router_rows_candidate(" q4_router_shape)
string(FIND "${batch_code}" "DenseBatch(l.router, x, base.router, rows, error)" q4_router_projection)
string(FIND "${batch_code}" "false, router_projection);" q4_router_consumer)
# qwen-mtp-q4-plain-edits also admits explicit plain Q4 target rows.
# The separate predictor invocation below must still omit both permissions.
string(FIND "${batch_code}" "return item.session->mtp_enabled_ || item.session->LieSteeringActive() ||
           item.session->VisionLayout().PrefixLength() != 0;" ar_exclusions)
string(FIND "${batch_code}" "MoeBatch(l, base.mixed, base.block_out, rows, error,
                    ordinary_ar || plain_q4_layers != nullptr, true, plain_q4_layers)" q4_router_ar)
if(ar_exclusions LESS 0 OR q4_ar_guard LESS 0 OR q4_router_default LESS 0 OR q4_router_shape LESS 0 OR
   q4_router_projection LESS 0 OR q4_router_consumer LESS 0 OR q4_router_ar LESS 0 OR
   NOT q4_ar_guard LESS q4_router_default OR NOT q4_router_default LESS q4_router_shape OR
   NOT q4_router_shape LESS q4_router_projection OR NOT q4_router_projection LESS q4_router_consumer)
  message(FATAL_ERROR "Grouped Q4 router lost its ordinary AR guard, default, shape check or projection handoff")
endif()
string(JSON mmq_code GET "${changed}" "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.hip.cpp")
foreach(guard IN ITEMS
    "true, std::getenv(\"LIE_DIAG_QWEN_Q4_WIDE_MXFP4_ROWS4\")"
    "wide_rows4 && route == MtpBatchTarget::kQ4")
  string(FIND "${batch_code}" "${guard}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Wide MXFP4 down lost its qualified default or route guard: ${guard}")
  endif()
endforeach()
string(FIND "${mmq_code}" "if (mxfp4_decode_rows4 && !W_b && input_k == K" decode_guard)
string(FIND "${mmq_code}" "if (lie_hip_qwen_moe_mxfp4_decode_rows4(&shape" decode_rows4)
string(FIND "${mmq_code}" "for (int projection = 0; projection < (W_b ? 2 : 1);" raw_dispatch)
if(decode_guard LESS 0 OR decode_rows4 LESS 0 OR raw_dispatch LESS 0 OR
   NOT decode_guard LESS decode_rows4 OR NOT decode_rows4 LESS raw_dispatch)
  message(FATAL_ERROR "Wide MXFP4 down lost its raw fallback")
endif()
string(FIND "${batch_code}" "true, std::getenv(\"LIE_DIAG_QWEN_Q2_IQ2_COHORT_GATE\")" cohort_default)
string(FIND "${batch_code}" "if (wide_q2 && allow_iq2_cohort && iq2_cohort)" cohort_guard)
set(cohort_target "${q4_router_ar}")
string(FIND "${batch_code}" "MoeBatch(l, tail.mixed, tail.block_out, tail_rows, error)" cohort_predictor)
string(FIND "${batch_code}" "const bool ok = MoePrepared(l, x + offset, out + offset,\n            std::min(kDecodeRows, rows - first)" cohort_prepare)
string(FIND "${batch_code}" "if (lie_qwen_mmq_moe_iq2_cohort(" cohort_gate)
string(FIND "${batch_code}" "const bool ok = MoeExperts(l, x + offset, out + offset," cohort_down)
string(FIND "${batch_code}" "if (narrow_q4 || wide_q2)" cohort_fallback)
string(FIND "${code}" "if (expert_stop != RoutedExpertStop::kGateReady && !GatedExperts" gate_ready)
string(FIND "${batch_code}" "RoutedExpertStop::kGateReady);" cohort_resume)
if(cohort_default LESS 0 OR cohort_guard LESS 0 OR NOT cohort_default LESS cohort_guard OR
   cohort_target LESS 0 OR cohort_predictor LESS 0 OR
   cohort_prepare LESS 0 OR cohort_gate LESS 0 OR cohort_down LESS 0 OR
   cohort_fallback LESS 0 OR gate_ready LESS 0 OR cohort_resume LESS 0 OR
   NOT cohort_guard LESS cohort_prepare OR
   NOT cohort_prepare LESS cohort_gate OR NOT cohort_gate LESS cohort_down OR
   NOT cohort_down LESS cohort_fallback)
  message(FATAL_ERROR "Wide IQ2 lost prepare, gate, down or fallback ordering")
endif()
string(FIND "${batch_code}" "const bool joined = options_.lie_q2_verify_down16 &&" down16)
string(FIND "${batch_code}" "lie_qwen_experts_cohort_down_candidate(&down)" down16_shape)
string(FIND "${batch_code}" "if (joined && Q2DecodeDownBatchRows4(" down16_call)
string(FIND "${batch_code}" "joined ? RoutedExpertStop::kDownReady : RoutedExpertStop::kGateReady" down16_resume)
string(FIND "${code}" "else if (expert_stop != RoutedExpertStop::kDownReady)" down16_skip)
if(down16_skip LESS 0 OR NOT cohort_gate LESS down16 OR NOT down16 LESS down16_shape OR
   NOT down16_shape LESS down16_call OR NOT down16_call LESS cohort_down OR
   NOT cohort_down LESS down16_resume OR NOT down16_resume LESS cohort_fallback)
  message(FATAL_ERROR "Full Q2 verification must run down once after gate and resume the slice epilogues")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format_only format_changed)
string(JSON code GET "${format_changed}" "${executor}")
if(code MATCHES "share_late_q4|lie_qwen_experts_route_select|lie_qwen_gated_experts_route_select|lie_qwen_moe_host_admit|lie_qwen_moe_host_dispatch_select|lie_hip_qwen_routed_mixed_pair")
  message(FATAL_ERROR "Format-only Qwen source acquired selected expert policy")
endif()
message(STATUS "Selected expert host route and format-only isolation PASS; NOT-INFERENCE")
