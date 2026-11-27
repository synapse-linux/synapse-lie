# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
# Pinned source composition only. No HIP discovery, model or GPU use.
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON selected changed)
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
string(JSON code GET "${changed}" "${executor}")
foreach(call IN ITEMS lie_qwen_experts_route_select lie_qwen_gated_experts_route_select
    lie_qwen_moe_host_admit lie_qwen_moe_host_dispatch_select lie_qwen_moe_q4_wide_down_eligible
    lie_qwen_moe_mxfp4_wide_down_eligible lie_qwen_moe_mxfp4_mixed_prefill_eligible
    lie_qwen_route_append_mixed_pair lie_hip_qwen_routed_mixed_pair lie_hip_qwen_routed)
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
    "expert_major_pair = mixed_q4 && expert_major_enabled && iq2_scope &&"
    "iq2_scope->ordinary_prefill &&\n      (iq2_scope->prefix_tokens == 0 ||"
    "mixed_gate_continuation && n_tokens == 2048 &&\n        iq2_scope->prefix_tokens <= 6144 &&\n        iq2_scope->prefix_tokens % 2048 == 0")
  string(FIND "${code}" "${guard}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Q4 expert-major admission lost a scope guard: ${guard}")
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
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format_only format_changed)
string(JSON code GET "${format_changed}" "${executor}")
if(code MATCHES "lie_qwen_experts_route_select|lie_qwen_gated_experts_route_select|lie_qwen_moe_host_admit|lie_qwen_moe_host_dispatch_select|lie_hip_qwen_routed_mixed_pair")
  message(FATAL_ERROR "Format-only Qwen source acquired selected expert policy")
endif()
message(STATUS "Selected expert host route and format-only isolation PASS; NOT-INFERENCE")
