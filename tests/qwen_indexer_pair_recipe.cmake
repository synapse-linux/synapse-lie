# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
set(LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC OFF)
include("${REPOSITORY}/tests/qwen_hc_q8_norm_view_recipe.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON parent parent_changed)
set(LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
foreach(fragment "#include \"lie/qwen_indexer_pair.h\""
    "lie_qwen_indexer_pair_select(&pair_request)"
    "n_tokens,start_pos,n,t0,c.indexer_heads,c.indexer_head_dim"
    "IndexerPairEnabled(),true,ordinary_indexer_prefill,!prefill_phase"
    "lie_hip_qwen_indexer_pair(&binding,stream_)"
    "return false; // Accepted work must never retry another producer."
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0"
    "const bool graph = MtpTracePosition() == UINT32_MAX && !prefill_phase && n <= kVecBatch"
    "std::getenv(\"LIE_DIAG_INDEXER_QUERY_PAIR\")"
    "std::strcmp(value,\"1\")==0")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Indexer shared-owner scope/failure contract lost ${fragment}")
  endif()
endforeach()
string(FIND "${declaration}" "bool ordinary_indexer_prefill = false" at)
if(at LESS 0)
  message(FATAL_ERROR "Existing decode/batch/draft calls lost native default")
endif()
# Only the shared transitional executor and its declaration may change.
string(JSON count LENGTH "${parent}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${parent}" ${i})
  string(JSON old GET "${parent}" "${name}")
  string(JSON new GET "${selected}" "${name}")
  if(NOT name STREQUAL executor AND NOT name STREQUAL header AND NOT old STREQUAL new)
    message(FATAL_ERROR "Indexer recipe changed unrelated source ${name}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "IndexerPairEnabled|lie_qwen_indexer_pair_select")
  message(FATAL_ERROR "Format-only caller acquired the indexer candidate")
endif()
message(STATUS "Shared C17 indexer/phase/position caller and unrelated-source isolation PASS; NOT-INFERENCE")
