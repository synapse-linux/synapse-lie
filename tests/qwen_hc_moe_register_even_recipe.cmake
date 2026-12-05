# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source required for HC caller qualification")
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
set(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC OFF)
lie_variant_files(ON ON parent parent_changed)
string(JSON native_code GET "${parent_changed}" "${executor}")
string(FIND "${native_code}" "LIE_QWEN_HC_REGISTER_EVEN_ENABLED" admitted_default)
if(admitted_default LESS 0)
  message(FATAL_ERROR "Normal optimized source lost the target-scoped HC caller")
endif()
set(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
if(NOT code STREQUAL native_code)
  message(FATAL_ERROR "Diagnostic flag created a second HC source owner")
endif()
foreach(fragment "bool Executor::ForwardBody(Session& session,"
    "LIE_QWEN_HC_REGISTER_EVEN_ENABLED"
    "LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC"
    "std::getenv(\"LIE_DIAG_HC_REGISTER_EVEN\")"
    "constexpr bool qualified_default = true;"
    "constexpr bool qualified_default = false;"
    "qualified_default, std::getenv(\"LIE_DIAG_HC_REGISTER_EVEN\")"
    "lie_qwen_hc_moe_register_even_shape(&b)"
    "register_even_scope && HcMoeRegisterEvenEnabled()"
    "lie_qwen_hc_moe_half_resume_default(start_pos, n, session.max_context_)"
    "lie_qwen_hc_moe_half_resume_plan(&q2_resume, prior_row, prior_weights)"
    "q4_residual.pending && !q4_residual.half_resume ? nullptr : s_.block_out"
    "lie_hip_qwen_hc_moe_half_resume(binding, prior_row, prior_weights,"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX"
    "session.VisionLayout().PrefixLength()==0 &&"
    "lie_qwen_hc_moe_register_even_context_allowed(start_pos,n,session.max_context_)"
    "? lie_hip_qwen_hc_moe_register_even(&b,c.rms_eps,stream_)"
    ": lie_hip_qwen_hc_moe_next_inject(&b,c.rms_eps,stream_)"
    "if (enqueued) {"
    "return;  // Enqueued producer: never fall back on the mutated row."
    "lie_qwen_hc_deferred_inject_publish(deferred_ticket,"
    "lie_qwen_hc_norm_publish(&hc_state_.deferred,res,gamma,scales,n_tokens)"
    "b.buffer[LIE_QWEN_HMN_NEXT] = b.buffer[LIE_QWEN_HMN_INJECT]"
    "prefill_phase && !session.mtp_enabled_ && !speculative,\n        adjacent, steering_ffn"
    "il + 1 < end_layer && !c.IsPleLayer(il + 1)"
    "request.up.storage_type == 1 && request.inject.storage_type == 0"
    "scope{2048,262144}"
    "lie_qwen_iq2_commit_select(&choice)")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC private phase/binding/failure or accepted IQ2 lost ${fragment}")
  endif()
endforeach()
string(JSON declaration GET "${changed}" "${header}")
string(REGEX MATCHALL "register_even_scope = false" defaults "${declaration}")
list(LENGTH defaults default_count)
if(NOT default_count EQUAL 1)
  message(FATAL_ERROR "Other CombinePrepared callers lost native private-scope default")
endif()
string(JSON count LENGTH "${parent}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${parent}" ${i})
  string(JSON old GET "${parent}" "${name}")
  string(JSON new GET "${selected}" "${name}")
  if(NOT name STREQUAL executor AND NOT name STREQUAL header AND NOT old STREQUAL new)
    message(FATAL_ERROR "HC recipe changed unrelated provider source ${name}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  string(JSON declaration GET "${changed}" "${header}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "LIE_DIAG_HC_REGISTER_EVEN|lie_hip_qwen_hc_moe_register_even")
  message(FATAL_ERROR "Format-only owner acquired HC private delivery")
endif()
file(READ "${REPOSITORY}/cmake/gufo-runtime/CMakeLists.txt" runtime)
string(FIND "${runtime}"
  [=[set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=]=]
  issue_fence_shared_definition)
if(issue_fence_shared_definition LESS 0)
  message(FATAL_ERROR "The issue-fence capability must reach the executor and the numerical unit")
endif()
foreach(fragment "option(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC"
    "delivery model comparison\" OFF)"
    "LIE_QWEN_HC_REGISTER_EVEN_ENABLED=$<AND:$<BOOL:"
    "LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL \"gfx1151\""
    "HC register-even model qualification requires optimized gfx1151")
  string(FIND "${runtime}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Private HC build isolation lost ${fragment}")
  endif()
endforeach()
message(STATUS "HC shared ordinary-prefill target/context delivery, native fallbacks, binding and sticky enqueue PASS; NOT-INFERENCE")
