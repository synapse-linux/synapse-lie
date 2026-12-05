# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
# Source composition only; no HIP discovery, model access or inference.
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
foreach(fragment "lie_qwen_hc_down_chain_eligible(&projection_request, ordinary_prefill)"
                 "LIE_QWEN_HC_DOWN_CHAIN_ENABLED"
                 "return !value || std::strcmp(value, \"1\") == 0;"
                 "gamma == next->norm.f32() &&\n          !next->inject.empty() && HcDownChainEnabled()"
                 "lie_qwen_hc_down_chain_eligible(&request, true)"
                 "PrepareHalfInput(s_.xn, n_tokens, c.HcDim())"
                 "lie_hip_qwen_hc_down_silu_half(&binding,stream_)"
                 "LIE_QWEN_DENSE_HC_DOWN_SILU_HALF"
                 "lie_gufo::observe_dense(m.down.lie_matrix_plan"
                 "if (!down_chain)" "SiluScale(s_.lo" "NarrowActivations(s_.lo"
                 "No fallback after an accepted device enqueue")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC chain selected source lost ${fragment}")
  endif()
endforeach()
foreach(scope
    "LazyMtpPrefill() && prefill_phase && !speculative && !correction_hidden"
    "const bool optimized_prompt = prefill_phase && !speculative &&\n      (!session.mtp_enabled_ || share_mtp_prompt);"
    "optimized_prompt, &deferred_inject,"
    "&next_inject,\n               optimized_prompt,")
  string(FIND "${code}" "${scope}" gate)
  if(gate LESS 0)
    message(FATAL_ERROR "HC chain lost attention/FFN session semantic gates")
  endif()
endforeach()
string(FIND "${declaration}" "bool ordinary_prefill = false" default_off)
if(default_off LESS 0)
  message(FATAL_ERROR "Other HC callers no longer retain native default")
endif()
string(FIND "${code}" "PrepareHalfInput(s_.xn, n_tokens, c.HcDim())" prepare)
string(FIND "${code}" "lie_hip_qwen_hc_down_silu_half(&binding,stream_)" enqueue)
if(prepare LESS 0 OR enqueue LESS prepare)
  message(FATAL_ERROR "HC input-stage preparation order changed")
endif()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format_only format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
string(JSON format_header GET "${format_changed}" "${header}")
if(format_code MATCHES "down_chain_eligible|down_silu_half" OR format_header MATCHES "ordinary_prefill")
  message(FATAL_ERROR "Unqualified format-only caller acquired automatic HC chain")
endif()
message(STATUS "HC chain actual session callers, native fallbacks and format isolation PASS; NOT-INFERENCE")
