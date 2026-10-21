# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC ON)
if(Q2_LIVE_SIGNATURE STREQUAL "native")
  set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
  set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
endif()
if(Q2_LIVE_SIGNATURE MATCHES "^(native|grouped|exact)$")
  set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
endif()
if(Q2_LIVE_SIGNATURE MATCHES "^(native|exact)$")
  set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
endif()
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
foreach(fragment "lie_qwen_routed_live_act_eligible("
                 "&request, n_tokens, ordinary_prefill)"
                 "std::getenv(\"LIE_DIAG_Q2_LIVE_ACT\")"
                 "return value && std::strcmp(value, \"1\") == 0;"
                 "return lie_hip_qwen_routed_live_act(&request, &binding, stream_);"
                 "binding.output_half = reinterpret_cast<__half*>(s_.down_e);"
                 "binding.rows_in = s_.rows_slot;"
                 "binding.rows_out = s_.rows_slot;"
                 "? compact_down()"
                 "return RoutedQ2ScaledHalfGemm("
                 "error_msg, false,\n                    prefill_phase && !session.mtp_enabled_ && !speculative)")
  string(FIND "${code}" "${fragment}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Q2 live-store actual caller lost ${fragment}")
  endif()
endforeach()
string(REGEX MATCHALL "ordinary_prefill = false" defaults "${declaration}")
list(LENGTH defaults default_count)
# HC prepared entry plus the new Moe and MoeExperts defaults.
if(NOT default_count EQUAL 3)
  message(FATAL_ERROR "Other MTP/batch callers must retain native defaults: ${default_count}")
endif()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC OFF)
lie_variant_files(ON ON normal normal_changed)
string(JSON normal_code GET "${normal_changed}" "${executor}")
if(normal_code MATCHES "live_act|compact_down\\(\\)")
  message(FATAL_ERROR "Normal product unexpectedly acquired Q2 diagnostic")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
set(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC ON)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "live_act")
  message(FATAL_ERROR "Format-only source unexpectedly acquired Q2 diagnostic")
endif()
message(STATUS "Q2 live-store ${Q2_LIVE_SIGNATURE} session/caller/native defaults PASS; NOT-INFERENCE")
