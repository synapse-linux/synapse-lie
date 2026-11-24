# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_HIP_ARCHITECTURE gfx1151)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
if(BAD_TARGET)
  set(LIE_HIP_ARCHITECTURE gfx1100)
endif()
if(BAD_FORMAT)
  set(LIE_QWEN_Q2_OPTIMIZED OFF)
endif()
if(BAD_CONFLICT)
  set(LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC ON)
endif()
if(BAD_TARGET OR BAD_FORMAT OR BAD_CONFLICT)
  set(LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC ON)
  lie_variant_files(ON ON selected ignored)
  message(FATAL_ERROR "Invalid reuse-aware model envelope accepted")
endif()
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
lie_variant_files(ON ON selected normal)
set(LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
string(JSON normal_header GET "${normal}" "${header}")
if(NOT declaration STREQUAL normal_header)
  message(FATAL_ERROR "Reuse-aware Q2 entry changed shared session signatures")
endif()
foreach(fragment "#include \"lie/hip_qwen_q2_reuse4_model.h\""
    "lie_qwen_routed_live_act_eligible("
    "&request, n_tokens, iq2_scope && iq2_scope->ordinary_prefill)"
    "std::getenv(\"LIE_DIAG_Q2_REUSE4\")"
    "return value && std::strcmp(value, \"1\") == 0;"
    "return lie_qwen_q2_reuse4_model_submit(&request, &binding, n_tokens,"
    "iq2_scope->ordinary_prefill, reuse_enabled, stream_);"
    "binding.output_half = reinterpret_cast<__half*>(s_.down_e);"
    "binding.rows_in = s_.rows_slot;" "binding.rows_out = s_.rows_slot;"
    "? compact_down()" "return RoutedQ2ScaledHalfGemm("
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0 &&")
  string(FIND "${code}" "${fragment}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Reuse-aware shared caller lost ${fragment}")
  endif()
endforeach()
string(JSON normal_code GET "${normal}" "${executor}")
if(normal_code MATCHES "LIE_DIAG_Q2_REUSE4|lie_qwen_q2_reuse4_model_submit")
  message(FATAL_ERROR "Normal composition acquired an unqualified reuse-aware entry")
endif()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
  file(WRITE "${OUTPUT_EXECUTOR}.native" "${normal_code}")
endif()
foreach(bad TARGET FORMAT CONFLICT)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${REPOSITORY}"
    "-DBAD_${bad}=ON" -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT result EQUAL 1 OR NOT err MATCHES "Q2 reuse-aware model comparison requires isolated optimized gfx1151")
    message(FATAL_ERROR "Reuse-aware model refusal failed ${bad}: ${result}: ${err}")
  endif()
endforeach()
message(STATUS "Shared Q2 reuse-aware recipe and three refusal cases PASS; CPU only")
