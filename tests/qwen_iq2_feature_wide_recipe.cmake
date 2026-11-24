# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC OFF)
if(DEFINED TEST_FAULT)
  set(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC ON)
  set(LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS 128)
  if(TEST_FAULT STREQUAL "width")
    set(LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS 32)
  elseif(TEST_FAULT STREQUAL "narrow")
    set(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC ON)
  elseif(TEST_FAULT STREQUAL "paired")
    set(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC ON)
  endif()
  lie_variant_files(ON ON unexpected unexpected_changed)
  message(FATAL_ERROR "Invalid private IQ2 combination accepted")
endif()
lie_variant_files(ON ON normal normal_changed)
string(JSON normal_code GET "${normal_changed}" "${executor}")
foreach(fragment "Iq2FeatureWideEnabled" "LIE_QWEN_IQ2_FEATURE_WIDE_ENABLED"
    "constexpr bool qualified_default=true;"
    "lie_qwen_iq2_feature_wide_select(&feature_choice,128)"
    "Iq2FeatureWideScopeAllowed(iq2_scope)"
    "lie_qwen_iq2_feature_wide_normal_scope_allowed(scope)"
    "const lie_qwen_iq2_prefill_scope iq2_scope{"
    "false, &iq2_scope)")
  string(FIND "${normal_code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Automatic shared IQ2 context contract lost ${fragment}")
  endif()
endforeach()
# A stale private width never changes the automatic producer's width.
set(LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS 64)
lie_variant_files(ON ON cached cached_changed)
string(JSON cached_code GET "${cached_changed}" "${executor}")
if(NOT cached_code STREQUAL normal_code)
  message(FATAL_ERROR "Private width cache changed automatic BN128 source")
endif()
set(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC ON)
foreach(width IN ITEMS 64 128)
  set(LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS "${width}")
  lie_variant_files(ON ON selected changed)
  string(JSON code GET "${changed}" "${executor}")
  foreach(fragment "std::getenv(\"LIE_DIAG_IQ2_FEATURE_WIDE\")"
      "feature_choice.enabled=Iq2FeatureWideEnabled()"
      "Iq2FeatureWideScopeAllowed(iq2_scope)"
      "lie_qwen_iq2_feature_wide_scope_allowed(scope,true)"
      "lie_qwen_iq2_feature_wide_select(&feature_choice,${width})"
      "lie_qwen_iq2_commit_select(&choice) || feature"
      "? lie_hip_qwen_iq2_feature_wide${width}(&request,&binding,stream_)"
      ": lie_hip_qwen_routed_iq2_direct_commit(&request,&binding,stream_)"
      "Accepted producer failure is sticky; never retry the native producer."
      "prefill_phase && !session.mtp_enabled_ && !speculative &&"
      "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
      "session.VisionLayout().PrefixLength()==0"
      "Iq2DirectCommitContextAllowed(start_pos,n,session.max_context_)")
    string(FIND "${code}" "${fragment}" at)
    if(at LESS 0)
      message(FATAL_ERROR "IQ2 feature phase/width/failure contract lost ${fragment}")
    endif()
  endforeach()
  string(JSON count LENGTH "${normal}")
  math(EXPR last "${count}-1")
  foreach(i RANGE 0 ${last})
    string(JSON name MEMBER "${normal}" ${i})
    string(JSON old GET "${normal}" "${name}")
    string(JSON new GET "${selected}" "${name}")
    if(NOT name STREQUAL executor AND NOT old STREQUAL new)
      message(FATAL_ERROR "IQ2 feature recipe changed unrelated source ${name}")
    endif()
  endforeach()
  if(DEFINED OUTPUT_DIRECTORY)
    file(WRITE "${OUTPUT_DIRECTORY}/model-feature-${width}.cpp" "${code}")
  endif()
  if(DEFINED OUTPUT_EXECUTOR AND width STREQUAL "128")
    file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  endif()
endforeach()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "Iq2FeatureWideEnabled|lie_qwen_iq2_feature_wide_select")
  message(FATAL_ERROR "Format-only owner acquired the private IQ2 feature producer")
endif()
foreach(fault IN ITEMS width narrow paired)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${REPOSITORY}"
    "-DTEST_FAULT=${fault}" -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE status OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(status EQUAL 0 OR NOT err MATCHES "IQ2 feature-wide comparison requires|Select only one private IQ2 feature producer")
    message(FATAL_ERROR "Private IQ2 ${fault} was not explicitly refused: ${err}")
  endif()
endforeach()
message(STATUS "IQ2 feature shared C17 caller, both widths and isolation PASS; NOT-INFERENCE")
