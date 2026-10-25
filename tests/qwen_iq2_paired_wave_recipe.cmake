# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source required for paired-wave qualification")
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC OFF)
set(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC OFF)
lie_variant_files(ON ON normal normal_changed)
string(JSON normal_code GET "${normal_changed}" "${executor}")
if(normal_code MATCHES "Iq2PairedWaveEnabled|lie_qwen_iq2_paired_wave_select")
  message(FATAL_ERROR "Normal owner acquired the private paired-wave experiment")
endif()
set(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC ON)
if(TEST_CONFLICT)
  set(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC ON)
endif()
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
foreach(fragment "std::getenv(\"LIE_DIAG_IQ2_PAIRED_WAVE\")"
    "paired_choice.enabled=Iq2PairedWaveEnabled()"
    "lie_qwen_iq2_paired_wave_select(&paired_choice)"
    "lie_qwen_iq2_commit_select(&choice) || paired"
    "? lie_hip_qwen_iq2_paired_wave64(&request,&binding,stream_)"
    ": lie_hip_qwen_routed_iq2_direct_commit(&request,&binding,stream_)"
    "Accepted producer failure is sticky; never retry the native producer."
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0"
    "Iq2DirectCommitContextAllowed(start_pos,n,session.max_context_)")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Paired-wave shared phase/failure contract lost ${fragment}")
  endif()
endforeach()
string(JSON count LENGTH "${normal}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${normal}" ${i})
  string(JSON old GET "${normal}" "${name}")
  string(JSON new GET "${selected}" "${name}")
  if(NOT name STREQUAL executor AND NOT old STREQUAL new)
    message(FATAL_ERROR "Paired-wave recipe changed unrelated source ${name}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "Iq2PairedWaveEnabled|lie_qwen_iq2_paired_wave_select")
  message(FATAL_ERROR "Format-only owner acquired the private paired-wave producer")
endif()
execute_process(COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${REPOSITORY}"
  -DTEST_CONFLICT=ON -P "${CMAKE_CURRENT_LIST_FILE}"
  RESULT_VARIABLE conflict_result OUTPUT_VARIABLE conflict_out ERROR_VARIABLE conflict_err)
if(conflict_result EQUAL 0 OR NOT conflict_err MATCHES "Select only one private IQ2 BN64 producer")
  message(FATAL_ERROR "Competing BN64 producer was not explicitly refused: ${conflict_err}")
endif()
message(STATUS "Paired-wave private/shared C17 phase/refusal and native-source isolation PASS; NOT-INFERENCE")
