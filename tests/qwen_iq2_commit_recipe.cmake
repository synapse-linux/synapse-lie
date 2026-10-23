# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source required for IQ2 caller qualification")
endif()
set(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC OFF)
include("${REPOSITORY}/tests/qwen_hc_q8_norm_view_recipe.cmake")
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON parent parent_changed)
set(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
foreach(fragment "#include \"lie/qwen_iq2_commit.h\""
    "lie_qwen_iq2_commit_select(&choice)"
    "request,n_tokens,c.num_experts,used"
    "Iq2DirectCommitEnabled(),true,ordinary_iq2_prefill"
    "return lie_hip_qwen_routed_iq2_direct_commit(&request,&binding,stream_)"
    "Accepted producer failure is sticky; never retry the native producer."
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0"
    "Iq2DirectCommitContextAllowed(start_pos,n,session.max_context_)"
    "lie_qwen_iq2_commit_context_allowed(&scope,prefix,rows,capacity)"
    "LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC"
    "scope{65536,262144}"
    "std::getenv(\"LIE_DIAG_IQ2_DIRECT_COMMIT\")"
    "return MoeExperts(l, x, out, n_tokens, error_msg, false, false,"
    "return RoutedGatedIQ2Gemm(l.ffn_gate_exps.data, l.ffn_up_exps.data")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "IQ2 shared-owner phase/fallback lost ${fragment}")
  endif()
endforeach()
string(REGEX MATCHALL "ordinary_iq2_prefill = false" defaults "${declaration}")
list(LENGTH defaults count)
if(NOT count EQUAL 2)
  message(FATAL_ERROR "Decode/batch/draft callers lost two native defaults")
endif()
string(JSON count LENGTH "${parent}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${parent}" ${i})
  string(JSON old GET "${parent}" "${name}")
  string(JSON new GET "${selected}" "${name}")
  if(NOT name STREQUAL executor AND NOT name STREQUAL header AND NOT old STREQUAL new)
    message(FATAL_ERROR "IQ2 recipe changed unrelated provider source ${name}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "Iq2DirectCommitEnabled|lie_qwen_iq2_commit_select")
  message(FATAL_ERROR "Format-only caller acquired IQ2 numerical candidate")
endif()
message(STATUS "Shared C17 IQ2 caller/phase/refusal and unrelated-source isolation PASS; NOT-INFERENCE")
