# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source required for IQ2 caller qualification")
endif()
set(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC OFF)
set(pack_wave_max_requested "${LIE_QWEN_Q2_PACK_WAVE_MAX_DIAGNOSTIC}")
set(LIE_QWEN_Q2_PACK_WAVE_MAX_DIAGNOSTIC OFF)
include("${REPOSITORY}/tests/qwen_hc_q8_norm_view_recipe.cmake")
set(LIE_QWEN_Q2_PACK_WAVE_MAX_DIAGNOSTIC "${pack_wave_max_requested}")
set(LIE_QWEN_Q2_OPTIMIZED ON)
lie_variant_files(ON ON parent parent_changed)
string(JSON normal_code GET "${parent_changed}" "${executor}")
if(LIE_QWEN_Q2_PACK_WAVE_MAX_DIAGNOSTIC)
  if(NOT normal_code MATCHES "lie_qwen_q2_pack_wave_max_allowed" OR
      NOT normal_code MATCHES "lie_hip_qwen_routed_scaled_pack_early")
    message(FATAL_ERROR "Q2 context-selected packing is missing from the shared caller")
  endif()
elseif(normal_code MATCHES "lie_hip_qwen_routed_scaled_pack_early")
  message(FATAL_ERROR "Normal IQ2 caller acquired an unqualified packing candidate")
endif()
if(NOT normal_code MATCHES "lie_qwen_iq2_commit_select")
  message(FATAL_ERROR "Normal optimized owner omitted accepted BN128 delivery")
endif()
if(normal_code MATCHES "Iq2NarrowDirectCommitEnabled|lie_qwen_iq2_narrow_commit_select")
  message(FATAL_ERROR "Normal owner admitted negative BN64 experiment")
endif()
set(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
foreach(fragment "#include \"lie/qwen_iq2_commit.h\""
    "lie_qwen_iq2_commit_select(&choice)"
    "request,n_tokens,c.num_experts,used"
    "Iq2DirectCommitEnabled(),true,iq2_scope && iq2_scope->ordinary_prefill"
    ": lie_hip_qwen_routed_iq2_direct_commit(&request,&binding,stream_)"
    "Accepted producer failure is sticky; never retry the native producer."
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0"
    "Iq2DirectCommitContextAllowed(start_pos,n,session.max_context_)"
    "lie_qwen_iq2_commit_context_allowed(&scope,prefix,rows,capacity)"
    "LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC"
    "scope{65536,262144}"
    "std::getenv(\"LIE_DIAG_IQ2_DIRECT_COMMIT\")"
    "lie_qwen_iq2_commit_enabled(qualified_default,"
    "constexpr bool qualified_default=true;"
    "scope{2048,262144}"
    "LIE_QWEN_IQ2_COMMIT_ENABLED"
    "return MoeExperts(l, x, out, n_tokens, error_msg, false, false,"
    "return RoutedGatedIQ2Gemm(l.ffn_gate_exps.data, l.ffn_up_exps.data")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "IQ2 shared-owner phase/fallback lost ${fragment}")
  endif()
endforeach()
if(NOT normal_code STREQUAL code)
  message(FATAL_ERROR "Diagnostic build switch changed normal shared-owner source")
endif()
string(REGEX MATCHALL "iq2_scope = nullptr" defaults "${declaration}")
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
file(READ "${REPOSITORY}/cmake/gufo-runtime/CMakeLists.txt" runtime)
foreach(fragment
    [=[if((LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151") OR]=]
    [=[LIE_QWEN_IQ2_COMMIT_ENABLED=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>]=]
    "LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC=1"
    "-O3 -ffast-math -fno-finite-math-only")
  string(FIND "${runtime}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "Automatic BN128 target/body/flags contract lost ${fragment}")
  endif()
endforeach()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_PACK_WAVE_MAX_DIAGNOSTIC OFF)
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "Iq2DirectCommitEnabled|lie_qwen_iq2_commit_select")
  message(FATAL_ERROR "Format-only caller acquired IQ2 numerical candidate")
endif()
message(STATUS "Shared C17 IQ2 caller/phase/refusal and unrelated-source isolation PASS; NOT-INFERENCE")
