# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source is required for this qualification")
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_HIP_ARCHITECTURE gfx1151)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
if(BAD_CODE_TARGET)
  set(LIE_HIP_ARCHITECTURE gfx1100)
endif()
if(BAD_CODE_FORMAT)
  set(LIE_QWEN_Q2_OPTIMIZED OFF)
endif()
if(BAD_CODE_CONFLICT)
  set(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC ON)
endif()
if(BAD_CODE_TARGET OR BAD_CODE_FORMAT OR BAD_CODE_CONFLICT)
  set(LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC ON)
  lie_variant_files(ON ON selected ignored)
  message(FATAL_ERROR "Invalid code-address model envelope accepted")
endif()
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
lie_variant_files(ON ON selected normal)
set(LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
string(JSON normal_header GET "${normal}" "${header}")
if(NOT declaration STREQUAL normal_header)
  message(FATAL_ERROR "Q2 address entry changed shared session signatures")
endif()
foreach(fragment "lie_qwen_routed_code_global32_eligible("
    "&request, n_tokens, iq2_scope && iq2_scope->ordinary_prefill)"
    "std::getenv(\"LIE_DIAG_Q2_CODE_GLOBAL32\")"
    "return value && std::strcmp(value, \"1\") == 0;"
    "return LieQ2CodeModelEnqueue(&request, &binding, n_tokens,"
    "iq2_scope->ordinary_prefill, code_enabled, stream_);"
    "binding.output_half = reinterpret_cast<__half*>(s_.down_e);"
    "binding.rows_in = s_.rows_slot;" "binding.rows_out = s_.rows_slot;"
    "? compact_down()" "return RoutedQ2ScaledHalfGemm("
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0 &&")
  string(FIND "${code}" "${fragment}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Q2 address shared caller lost ${fragment}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
string(JSON normal_code GET "${normal}" "${executor}")
if(normal_code MATCHES "compact_down\\(\\)|LIE_DIAG_Q2_CODE_GLOBAL32")
  message(FATAL_ERROR "Normal composition acquired a private Q2 entry")
endif()
foreach(bad TARGET FORMAT CONFLICT)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${REPOSITORY}"
    "-DBAD_CODE_${bad}=ON" -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(NOT code EQUAL 1 OR NOT err MATCHES "Q2 code-address model comparison requires isolated optimized gfx1151")
    message(FATAL_ERROR "Invalid Q2 address envelope refusal failed ${bad}: ${code}: ${err}")
  endif()
endforeach()
message(STATUS "Private Q2 address actual provider recipe PASS; CPU only")
