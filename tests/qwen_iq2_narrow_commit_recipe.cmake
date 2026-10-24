# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(FATAL_ERROR "Pinned provider source required for BN64 caller qualification")
endif()
# Compose the real recipe directly. The established BN128 and HC contracts
# have separate tests; recursively running them here repeats unrelated work.
include("${REPOSITORY}/cmake/provider/Source.cmake")
set(executor src/models/qwen38_flash_next/kernels/rocm/executor.cpp)
set(header src/models/qwen38_flash_next/kernels/rocm/executor.hpp)
if(HC_MOE_SIGNATURE STREQUAL "native")
  set(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE ON)
  set(LIE_QWEN_MTP_NATIVE_CANDIDATE ON)
endif()
if(HC_MOE_SIGNATURE MATCHES "^(native|grouped|exact)$")
  set(LIE_QWEN_MTP_GROUPED_GATE_CANDIDATE ON)
endif()
if(HC_MOE_SIGNATURE MATCHES "^(native|exact)$")
  set(LIE_QWEN_MTP_EXACT_DOWN_CANDIDATE ON)
endif()
set(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC OFF)
set(LIE_QWEN_Q2_OPTIMIZED ON)
set(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC ON)
lie_variant_files(ON ON wide wide_changed)
set(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC ON)
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
foreach(fragment "std::getenv(\"LIE_DIAG_IQ2_NARROW_COMMIT\")"
    "narrow_choice.enabled=Iq2NarrowDirectCommitEnabled()"
    "lie_qwen_iq2_narrow_commit_select(&narrow_choice)"
    "lie_qwen_iq2_commit_select(&choice) || narrow"
    "? lie_hip_qwen_routed_iq2_narrow_commit(&request,&binding,stream_)"
    ": lie_hip_qwen_routed_iq2_direct_commit(&request,&binding,stream_)"
    "Accepted producer failure is sticky; never retry the native producer."
    "prefill_phase && !session.mtp_enabled_ && !speculative &&"
    "!session.LieSteeringActive() && MtpTracePosition()==UINT32_MAX &&"
    "session.VisionLayout().PrefixLength()==0")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "IQ2 BN64 shared phase/failure contract lost ${fragment}")
  endif()
endforeach()
string(JSON count LENGTH "${wide}")
math(EXPR last "${count}-1")
foreach(i RANGE 0 ${last})
  string(JSON name MEMBER "${wide}" ${i})
  string(JSON old GET "${wide}" "${name}")
  string(JSON new GET "${selected}" "${name}")
  if(NOT name STREQUAL executor AND NOT old STREQUAL new)
    message(FATAL_ERROR "BN64 recipe changed unrelated source ${name}")
  endif()
endforeach()
if(DEFINED OUTPUT_NARROW_EXECUTOR)
  file(WRITE "${OUTPUT_NARROW_EXECUTOR}" "${code}")
  string(JSON declaration GET "${changed}" "${header}")
  file(WRITE "${OUTPUT_NARROW_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "Iq2NarrowDirectCommitEnabled|lie_qwen_iq2_narrow_commit_select")
  message(FATAL_ERROR "Format-only caller acquired private BN64 producer")
endif()
message(STATUS "Separate BN64 caller, shared phase/refusal and unrelated-source isolation PASS; NOT-INFERENCE")
