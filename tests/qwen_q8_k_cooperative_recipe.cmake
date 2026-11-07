# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
if(Q8_REPLAY_SIGNATURE)
  set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
endif()
if(Q8_GROUPED_SIGNATURE)
  set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
endif()
if(Q8_NATIVE_SIGNATURE)
  set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
  set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
  set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
  set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
endif()
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
if(Q8_NATIVE_SIGNATURE OR Q8_REPLAY_SIGNATURE)
  if(NOT declaration MATCHES "bool indexer_ready = false,")
    message(FATAL_ERROR "Replay attention signature lost its indexer-ready parameter")
  endif()
elseif(declaration MATCHES "bool indexer_ready = false,")
  message(FATAL_ERROR "Base attention signature acquired a replay-only parameter")
endif()
foreach(fragment
    "lie_qwen_vector_k_cooperative_eligible(&request, ordinary_decode)"
    "lie_hip_qwen_q8_vector_k_cooperative(w.data, q.data, out, &request, stream_)"
    "lie_hip_qwen_q8_vector_k_cooperative_automatic(w.data, q.data, out, &request, stream_)"
    "LIE_QWEN_Q8_CU_MODE_ENABLED"
    "k_cooperative ? lie_qwen_model_q8_cu_route()"
    "LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC"
    "LIE_QWEN_Q8_K_COOPERATIVE_ENABLED"
    "std::getenv(\"LIE_DIAG_Q8_K_COOPERATIVE\")"
    "return !p || std::strcmp(p, \"1\") == 0;"
    "k_cooperative ? LIE_QWEN_DENSE_Q8_K_COOPERATIVE"
    "!Dense(l.ssm_in, x, s_.qkvz, n_tokens, error_msg, ordinary_input_decode)"
    "!Dense(l.attn_qkv, x, s_.qg, n_tokens, error_msg, ordinary_input_decode)")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Q8 actual caller lost ${fragment}")
  endif()
endforeach()
string(REGEX MATCHALL
  "ordinary_decode && !session.mtp_enabled_ && !speculative && !prefill_phase"
  semantics "${code}")
list(LENGTH semantics semantic_count)
if(NOT semantic_count EQUAL 2)
  message(FATAL_ERROR "Q8 input caller lost ordinary non-MTP session gates")
endif()
string(REGEX MATCHALL "ordinary_input_decode = false" defaults "${declaration}")
list(LENGTH defaults default_count)
if(NOT default_count EQUAL 2)
  message(FATAL_ERROR "Other attention/MTP/batch callers must retain native defaults")
endif()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format_only format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "k_cooperative|ordinary_input_decode")
  message(FATAL_ERROR "Unqualified format-only composition acquired Q8 candidate")
endif()
message(STATUS "Q8 stacked-input session/caller gates and native defaults PASS; NOT-INFERENCE")
