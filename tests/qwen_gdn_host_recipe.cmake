# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
# Pinned source composition only; no HIP discovery, model or GPU use.
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(batch src/models/qwen38_flash_next/kernels/rocm/batch.cpp)
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON batch_code GET "${changed}" "${batch}")
string(REGEX MATCHALL "lie_qwen_gdn_host_route_make\\(" calls "${code}")
list(LENGTH calls count)
if(NOT count EQUAL 1)
  message(FATAL_ERROR "Selected GDN host route count changed")
endif()
foreach(fragment "gdn_route.probe_convolved_f16" "DenseF16Route(l.ssm_in, n_tokens)"
                 "gdn_route.tiled && !half_output ? s_.x_q8t : nullptr"
                 "gdn_route.row_split"
                 "gdn_route.output == LIE_QWEN_GDN_OUTPUT_SKIP"
                 "gdn_route.output == LIE_QWEN_GDN_OUTPUT_HALF"
                 "gdn_route.output == LIE_QWEN_GDN_OUTPUT_Q8"
                 "GatedDeltaNet(" "DenseF16SsmGemm(" "DenseF16Gemm(" "W8A8Gemm("
                 "q4_fixed_prefill_position = start_pos == 0"
                 "allow_q4_fixed_continuation && start_pos <= 6144"
                 "q4_fixed_prefill_position && !session.mtp_enabled_ && !speculative"
                 "enable_packed_ssm && prefill_phase && q4_fixed_prefill_position"
                 "deferred_q4 && allow_q8_view && q4_fixed_prefill_position"
                 "SSM output F16 GEMM failed" "W8A8 GEMM failed"
                 "return Dense(l.ssm_out, s_.gdn_out, out, n_tokens, error_msg)")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Selected GDN host/numerical source lost ${fragment}")
  endif()
endforeach()
foreach(fragment "GatedDeltaNetBatch(" "DenseBatch(l.linear ? l.ssm_out : l.attn_out"
                 "true, false))")
  string(FIND "${batch_code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Batched GDN numerical/deferred-output path lost ${fragment}")
  endif()
endforeach()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format_only changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON batch_code GET "${changed}" "${batch}")
if(code MATCHES "lie_qwen_gdn_host_route_make" OR
   batch_code MATCHES "lie_qwen_gdn_host_route_make")
  message(FATAL_ERROR "Format-only source acquired selected GDN host route")
endif()
foreach(fragment "n_tokens >= 1024" "const bool tiled = MatrixRows(n_tokens)"
                 "const bool half_output =" "if (!project_output)"
                 "if (tiled)" "GatedDeltaNet(" "DenseF16Gemm(" "W8A8Gemm(")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Format-only source lost original GDN choice ${fragment}")
  endif()
endforeach()
message(STATUS "Selected GDN host route and format-only isolation PASS; NOT-INFERENCE")
