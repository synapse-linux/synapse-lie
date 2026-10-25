# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
set(LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC OFF)
unset(OUTPUT_EXECUTOR_SAVE)
if(DEFINED OUTPUT_EXECUTOR)
  set(OUTPUT_EXECUTOR_SAVE "${OUTPUT_EXECUTOR}")
  set(OUTPUT_HEADER_SAVE "${OUTPUT_HEADER}")
  unset(OUTPUT_EXECUTOR)
  unset(OUTPUT_HEADER)
endif()
include("${REPOSITORY}/tests/qwen_hc_q8_register_even_recipe.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON normal normal_changed)
string(JSON normal_code GET "${normal_changed}" "${executor}")
string(JSON normal_header GET "${normal_changed}" "${header}")
set(LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC ON)
lie_variant_files(ON ON candidate candidate_changed)
string(JSON candidate_code GET "${candidate_changed}" "${executor}")
string(JSON candidate_header GET "${candidate_changed}" "${header}")
foreach(fragment
    "const lie_qwen_hc_half_only_scope* half_only_scope"
    "lie_kernel_variant_enabled(false,"
    "std::getenv(\"LIE_DIAG_HC_DOWN_HALF_ONLY\")"
    "lie_qwen_hc_half_only_model_eligible(&projection_request,"
    "epilogue_route.kind,half_only_scope)"
    "? lie_hip_qwen_hc_down_half_only(&binding,stream_)"
    ": lie_hip_qwen_hc_down_silu_half(&binding,stream_)"
    "if (!enqueued)"
    "No fallback after an accepted device enqueue."
    "start_pos,n,session.max_context_,prefill_phase,session.mtp_enabled_"
    "speculative,false,session.VisionLayout().PrefixLength()!=0"
    "session.LieSteeringActive(),MtpTracePosition()!=UINT32_MAX"
    "lie_gufo::activation_observer!=nullptr"
    "&deferred_inject,nullptr,&half_only_scope"
    "allow_q8_view?&q8_norm_view:nullptr,&half_only_scope")
  string(FIND "${candidate_code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC half-only caller contract lost ${fragment}")
  endif()
endforeach()
if(NOT candidate_header MATCHES "half_only_scope = nullptr")
  message(FATAL_ERROR "Generic/batch callers lost default-false scope")
endif()
string(JSON count LENGTH "${normal}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${normal}" ${i})
  string(JSON before GET "${normal}" "${name}")
  string(JSON after GET "${candidate}" "${name}")
  if(NOT name STREQUAL executor AND NOT name STREQUAL header AND NOT before STREQUAL after)
    message(FATAL_ERROR "HC half-only changed unrelated provider ${name}")
  endif()
endforeach()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(normal_code MATCHES "LIE_DIAG_HC_DOWN_HALF_ONLY|hc_half_only_scope" OR
   format_code MATCHES "LIE_DIAG_HC_DOWN_HALF_ONLY|hc_half_only_scope")
  message(FATAL_ERROR "Unselected provider acquired half-only model code")
endif()
if(DEFINED OUTPUT_EXECUTOR_SAVE)
  file(WRITE "${OUTPUT_EXECUTOR_SAVE}" "${candidate_code}")
  file(WRITE "${OUTPUT_HEADER_SAVE}" "${candidate_header}")
  file(WRITE "${OUTPUT_EXECUTOR_SAVE}.normal" "${normal_code}")
  file(WRITE "${OUTPUT_HEADER_SAVE}.normal" "${normal_header}")
endif()
message(STATUS "Private shared HC half-only observer/phase/context/consumer/failure source PASS; NOT-INFERENCE")
