# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
# Pinned source composition only; no HIP discovery, model or GPU use.
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(FIND "${code}" "lie_qwen_attention_host_route_make(" host_route)
string(FIND "${code}" "if (sparse) {" sparse_branch)
string(FIND "${code}" "attention_route.prefer_wmma &&" matrix_route)
string(FIND "${code}" "attention_route.split_scalar" split_route)
if(host_route LESS 0 OR sparse_branch LESS 0 OR matrix_route LESS 0 OR
   split_route LESS 0 OR NOT host_route LESS sparse_branch OR
   NOT sparse_branch LESS matrix_route OR NOT matrix_route LESS split_route)
  message(FATAL_ERROR "Selected attention host route is not bound in original order")
endif()
if(code MATCHES "const bool split = !MatrixRows\\(n_tokens\\)" OR
   code MATCHES "const auto first_query = last_only")
  message(FATAL_ERROR "Selected attention source retains the old host decision")
endif()
string(FIND "${code}" "lie_hip_qwen_q4_final_qkv_tiles(" compact_qkv)
string(FIND "${code}" "Materialize complete DS4 block history" publish)
string(FIND "${code}" "lie_hip_qwen_q4_final_dense_queries(" compact_attention)
if(compact_qkv LESS 0 OR publish LESS 0 OR compact_attention LESS 0 OR
   NOT compact_qkv LESS publish OR NOT publish LESS compact_attention)
  message(FATAL_ERROR "Compact Q4 attention must publish full history before its tail")
endif()
foreach(scope IN ITEMS
    "compact_final_default, std::getenv(\"LIE_DIAG_QWEN_Q4_COMPACT_FINAL\")"
    "c.num_experts == 512 && c.num_experts_used == 10"
    "l.ffn_down_exps.experts == 512;"
    "end_layer == c.num_layers && n_logits == 1"
    "n == 2048 && first_layer == 0 && start_pos == 0 && prefill_phase"
    "!l.linear && !sparse && !speculative && !correction_hidden"
    "!session.mtp_enabled_ && !session.LieSteeringActive()"
    "session.VisionLayout().PrefixLength() == 0 && lie_gufo::activation_observer == nullptr")
  string(FIND "${code}" "${scope}" scoped)
  if(scoped LESS 0)
    message(FATAL_ERROR "Compact Q4 final layer lost a scope guard: ${scope}")
  endif()
endforeach()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format_only format_changed)
string(JSON code GET "${format_changed}" "${executor}")
if(code MATCHES "lie_qwen_attention_host_route_make|lie_hip_qwen_q4_final_dense_queries")
  message(FATAL_ERROR "Format-only source acquired selected attention policy")
endif()
message(STATUS "Selected attention host route and format-only isolation PASS; NOT-INFERENCE")
