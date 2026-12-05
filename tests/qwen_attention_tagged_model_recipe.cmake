# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(DEFINED BAD_MTP_VIEW_REFERENCE)
  include("${REPOSITORY}/tests/qwen_mtp_view_reference.cmake")
  file(READ "${REPOSITORY}/tests/qwen_mtp_view_reference_edits.json" views)
  set(fixture "")
  foreach(index RANGE 0 2)
    string(JSON current GET "${views}" edits ${index} new)
    if(BAD_MTP_VIEW_REFERENCE LESS 7)
      math(EXPR included "(${BAD_MTP_VIEW_REFERENCE} >> ${index}) & 1")
    else()
      set(included 1)
    endif()
    if(included)
      string(APPEND fixture "${current}\n")
    endif()
  endforeach()
  if(BAD_MTP_VIEW_REFERENCE GREATER 6)
    math(EXPR duplicate "${BAD_MTP_VIEW_REFERENCE}-7")
    string(JSON current GET "${views}" edits ${duplicate} new)
    string(APPEND fixture "${current}\n")
  endif()
  lie_test_retained_mtp_view_reference(ignored "${fixture}")
  message(FATAL_ERROR "Invalid historical MTP view reference accepted")
endif()
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source is required for this qualification")
endif()
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_HIP_ARCHITECTURE gfx1151)
set(LIE_QWEN_F32_PREFILL_ATTENTION OFF)
set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
set(state_access ON)
if(DEFINED BAD_TAGGED)
  set(LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC ON)
  if(BAD_TAGGED STREQUAL "TARGET")
    set(LIE_HIP_ARCHITECTURE gfx1100)
  elseif(BAD_TAGGED STREQUAL "FORMAT")
    set(LIE_QWEN_Q2_OPTIMIZED OFF)
  elseif(BAD_TAGGED STREQUAL "F32")
    set(LIE_QWEN_F32_PREFILL_ATTENTION ON)
  elseif(BAD_TAGGED STREQUAL "STATE")
    set(state_access OFF)
  else()
    set("${BAD_TAGGED}" ON)
  endif()
  lie_variant_files("${state_access}" ON selected ignored)
  message(FATAL_ERROR "Invalid compact-tag model envelope accepted")
endif()
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
lie_variant_files(ON ON selected normal)
include("${REPOSITORY}/tests/qwen_q8_cu_reference.cmake")
lie_test_without_ssm_project_conv(normal "${normal}")
set(LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
string(JSON normal_code GET "${normal}" "${executor}")
string(JSON normal_header GET "${normal}" "${header}")
if(NOT declaration STREQUAL normal_header)
  message(FATAL_ERROR "Attention entry changed shared session signatures")
endif()
file(READ "${REPOSITORY}/adapters/gufo-state/qwen-attention-tagged-model-entry-edits.json" manifest)
set(restored "${code}")
string(JSON edits LENGTH "${manifest}" edits)
math(EXPR last "${edits}-1")
foreach(i RANGE 0 ${last})
  string(JSON old GET "${manifest}" edits ${i} old)
  string(JSON new GET "${manifest}" edits ${i} new)
  string(FIND "${restored}" "${new}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Private attention edit missing")
  endif()
  string(REPLACE "${new}" "${old}" restored "${restored}")
endforeach()
if(NOT code STREQUAL normal_code)
  message(FATAL_ERROR "Automatic and diagnostic attention must share one caller source")
endif()
# Verify the tagged splice in the current composed executor. The archived
# R654 full-file hash also fixes unrelated Q4 epilogues and Q2 residual code.
# The separate retained-MTP inversion controls below keep that normalizer tested.
set(tagged_replay "${restored}")
foreach(i RANGE 0 ${last})
  string(JSON old GET "${manifest}" edits ${i} old)
  string(JSON new GET "${manifest}" edits ${i} new)
  string(REPLACE "${old}" "" without_old "${tagged_replay}")
  string(LENGTH "${tagged_replay}" before)
  string(LENGTH "${without_old}" after)
  string(LENGTH "${old}" edit_size)
  math(EXPR occurrences "(${before}-${after})/${edit_size}")
  if(NOT occurrences EQUAL 1)
    message(FATAL_ERROR "Tagged attention replay lost exact edit ${i}")
  endif()
  string(REPLACE "${old}" "${new}" tagged_replay "${tagged_replay}")
endforeach()
if(NOT tagged_replay STREQUAL normal_code)
  message(FATAL_ERROR "Tagged attention replay changed the current normal executor")
endif()
string(JSON n LENGTH "${normal}")
string(JSON m LENGTH "${changed}")
if(NOT n EQUAL m)
  message(FATAL_ERROR "Attention caller acquired another source file")
endif()
math(EXPR last "${n}-1")
foreach(i RANGE 0 ${last})
  string(JSON path MEMBER "${normal}" ${i})
  string(JSON a GET "${normal}" "${path}")
  string(JSON b GET "${changed}" "${path}")
  if(NOT path STREQUAL executor AND NOT a STREQUAL b)
    message(FATAL_ERROR "Attention model edit changed an unrelated file: ${path}")
  endif()
endforeach()
foreach(fragment
    "lie_qwen_attention_tagged_model_eligible(&tagged_request)"
    "std::getenv(\"LIE_DIAG_ATTENTION_QK_TAGGED\")"
    "return value && std::strcmp(value, \"1\") == 0;"
    "c.compress_ratio, mask_words_, options_.max_batch, max_context,"
    "mask != nullptr, last_only, ordinary_indexer_prefill"
    "s_.q, s_.attn_gate, s.k_cache, s.v_cache, mask, s_.ctx,"
    "query_bytes, query_bytes, kv_bytes, kv_bytes,"
    "lie_qwen_attention_tagged_model_submit_automatic("
    "&tagged_request, &view, stream_);"
    "&tagged_request, &view, tagged_enabled, stream_);"
    "#if LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT"
    "return false; // Accepted work must not retry another producer."
    "wmma_complete = attention_route.prefer_wmma &&"
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0")
  string(FIND "${code}" "${fragment}" found)
  if(found LESS 0)
    message(FATAL_ERROR "Attention shared caller lost ${fragment}")
  endif()
endforeach()
include("${REPOSITORY}/cmake/qwen-matrix.cmake")
foreach(path IN ITEMS
    include/lie/qwen_attention_view.h include/lie/qwen_attention_model.h
    include/lie/hip_qwen_attention_tagged_model.h
    src/models/qwen_attention_view.c src/models/qwen_attention_model.c
    src/models/qwen_attention_tagged_submit.c
    kernels/hip/qwen_flash/attention_tagged_residency.hip
    kernels/hip/qwen_flash/attention_uniform_keys_normal.hip
    kernels/hip/qwen_flash/attention_uniform_keys_normal_entry.inc
    tools/qualification/attention-uniform-keys-compose.py
    third_party/gufo/qwen-attention-uniform-keys.json
    tools/qualification/attention-qk-tagged.hip
    tools/qualification/attention-query-group-plan.c
    adapters/gufo-state/qwen-attention-tagged-model-entry-edits.json
    cmake/qwen-attention-tagged-model.cmake)
  if(NOT path IN_LIST LIE_QWEN_DISPATCH_RECEIPT_FILES OR NOT EXISTS "${REPOSITORY}/${path}")
    message(FATAL_ERROR "Attention dispatch provenance lost ${path}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
  file(WRITE "${OUTPUT_EXECUTOR}.native" "${restored}")
endif()
set(negatives TARGET FORMAT F32 STATE
  LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC
  LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC
  LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC
  LIE_QWEN_IQ2_FEATURE_CONTEXT_DIAGNOSTIC)
foreach(bad IN LISTS negatives)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${REPOSITORY}"
    "-DBAD_TAGGED=${bad}" -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE exit_code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  string(REGEX REPLACE "[ \r\n\t]+" " " normalized "${err}")
  if(NOT exit_code EQUAL 1 OR NOT normalized MATCHES "Compact-tag attention requires isolated native-WMMA optimized gfx1151")
    message(FATAL_ERROR "Invalid attention envelope refusal failed ${bad}: ${exit_code}: ${err}")
  endif()
endforeach()
foreach(bad RANGE 1 9)
  execute_process(COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${REPOSITORY}"
    "-DBAD_MTP_VIEW_REFERENCE=${bad}" -P "${CMAKE_CURRENT_LIST_FILE}"
    RESULT_VARIABLE exit_code OUTPUT_VARIABLE out ERROR_VARIABLE err)
  if(bad LESS 7)
    set(expected "Partial retained MTP view reference coordinates")
  else()
    set(expected "Duplicated retained MTP view reference coordinate")
  endif()
  if(NOT exit_code EQUAL 1 OR NOT err MATCHES "${expected}")
    message(FATAL_ERROR "Invalid MTP view reference refusal failed ${bad}: ${exit_code}: ${err}")
  endif()
endforeach()
message(STATUS "Attention shared provider composition PASS; 8 invalid envelopes and 9 invalid historical view references refused; CPU only")
