# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source required for HC Q8 caller qualification")
endif()
include("${REPOSITORY}/tests/qwen_hc_q8_norm_view_recipe.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC OFF)
lie_variant_files(ON ON parent parent_changed)
string(JSON parent_code GET "${parent_changed}" "${executor}")
set(LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC ON)
lie_variant_files(ON ON selected selected_changed)
string(JSON candidate_code GET "${selected_changed}" "${executor}")
if(NOT parent_code STREQUAL candidate_code)
  message(FATAL_ERROR "Diagnostic flag created a second HC Q8 source owner")
endif()
foreach(fragment
    "produce_half && q8_view && next && n_tokens==2048"
    "lie_qwen_hqv_model_eligible(&request,true,false,false)"
    "lie_qwen_hqv_valid(&binding)"
    "lie_qwen_hqv_register_even_enabled("
    "LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED"
    "constexpr bool qualified_default = true;"
    "constexpr bool qualified_default = false;"
    "lie_qwen_hqv_register_even_enabled(qualified_default,"
    "std::getenv(\"LIE_DIAG_HC_Q8_REGISTER_EVEN\")"
    "register_even_scope && q8_register_even_enabled"
    "allow_q8_view && session.VisionLayout().PrefixLength()==0 &&"
    "lie_qwen_hqv_register_even_context_allowed(start_pos,n,session.max_context_)"
    "? lie_hip_qwen_hc_q8_norm_view_register_even_produce(&binding,c.rms_eps,stream_)"
    ": lie_hip_qwen_hc_q8_norm_view_produce(&binding,c.rms_eps,stream_)"
    "if (!enqueued || !lie_qwen_hqv_publish(q8_view,&binding))"
    "lie_qwen_hqv_fail(q8_view)"
    "Accepted producer: never fall back on a mutated residual."
    "prefill_phase&&!session.mtp_enabled_&&!speculative"
    "!session.LieSteeringActive()&&MtpTracePosition()==UINT32_MAX")
  string(FIND "${candidate_code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Private HC Q8 phase, lifetime or sticky-failure contract lost ${fragment}")
  endif()
endforeach()
string(JSON count LENGTH "${parent}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${parent}" ${i})
  string(JSON before GET "${parent}" "${name}")
  string(JSON after GET "${selected}" "${name}")
  if(NOT name STREQUAL executor AND NOT before STREQUAL after)
    message(FATAL_ERROR "Private HC Q8 changed unrelated source ${name}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${candidate_code}")
  string(JSON candidate_header GET "${selected_changed}" "${header}")
  file(WRITE "${OUTPUT_HEADER}" "${candidate_header}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "LIE_DIAG_HC_Q8_REGISTER_EVEN|norm_view_register_even_produce")
  message(FATAL_ERROR "Format-only source acquired the private HC Q8 producer")
endif()
file(READ "${REPOSITORY}/cmake/gufo-runtime/CMakeLists.txt" runtime)
foreach(fragment
    "option(LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC"
    "register-delivery model comparison\" OFF)"
    "HC Q8 register-delivery comparison requires optimized gfx1151"
    "LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL \"gfx1151\""
    "LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED=$<AND:$<BOOL:"
    "LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC=$<BOOL:")
  string(FIND "${runtime}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Private HC Q8 target/default gate lost ${fragment}")
  endif()
endforeach()
message(STATUS "HC Q8 shared target/context default, native fallbacks, borrowed spans and sticky enqueue PASS; NOT-INFERENCE")
