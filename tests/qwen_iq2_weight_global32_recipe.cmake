# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(LIE_HIP_ARCHITECTURE gfx1151)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
if(DEFINED TEST_FAULT)
  set(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC ON)
  if(TEST_FAULT STREQUAL architecture)
    set(LIE_HIP_ARCHITECTURE gfx1150)
  elseif(TEST_FAULT STREQUAL unoptimized)
    set(LIE_QWEN_Q2_OPTIMIZED OFF)
  elseif(TEST_FAULT STREQUAL formats)
    set(LIE_QWEN_Q2_FORMATS OFF)
  elseif(TEST_FAULT STREQUAL state)
    lie_variant_files(OFF ON refused refused_changed)
    message(FATAL_ERROR "Missing state owner was accepted")
  else()
    set(${TEST_FAULT} ON)
  endif()
  lie_variant_files(ON ON refused refused_changed)
  message(FATAL_ERROR "Invalid global32 model configuration was accepted")
endif()
# Both sides use the isolated provider defaults. The delivery flag is the
# only difference in this address comparison.
set(LIE_TEST_MATCHED_CONTROL_DIAGNOSTIC ON)
set(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC OFF)
lie_variant_files(ON ON native native_changed)
set(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC ON)
lie_variant_files(ON ON diagnostic diagnostic_changed)
if(NOT diagnostic STREQUAL native OR NOT diagnostic_changed STREQUAL native_changed)
  message(FATAL_ERROR "Address-only qualification changed provider/model source")
endif()
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
string(JSON code GET "${diagnostic_changed}" "${executor}")
foreach(fragment "lie_qwen_iq2_feature_wide_select(&feature_choice,128)"
    "Iq2FeatureWideScopeAllowed(iq2_scope)"
    "lie_qwen_iq2_feature_wide_normal_scope_allowed(scope)"
    "? lie_hip_qwen_iq2_feature_wide128(&request,&binding,stream_)"
    "Accepted producer failure is sticky; never retry the native producer."
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0")
  string(FIND "${code}" "${fragment}" position)
  if(position LESS 0)
    message(FATAL_ERROR "Shared phase/caller contract lost ${fragment}")
  endif()
endforeach()
foreach(fault IN ITEMS architecture unoptimized formats state
    LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC
    LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC
    LIE_QWEN_IQ2_FEATURE_CONTEXT_DIAGNOSTIC LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${REPOSITORY}"
    "-DTEST_FAULT=${fault}" -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE status OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(status EQUAL 0 OR NOT err MATCHES "IQ2 global32 comparison requires|IQ2 global32 comparison cannot combine")
    message(FATAL_ERROR "Global32 ${fault} did not fail closed: ${err}")
  endif()
endforeach()
message(STATUS "Global32 diagnostic retains exact normal shared phase/context source; ten invalid builds refused; NOT-INFERENCE")
