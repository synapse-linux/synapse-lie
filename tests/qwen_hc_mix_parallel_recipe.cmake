# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT EXISTS "${REPOSITORY}/.deps/gufo-f783fedb")
  message(STATUS "SKIP optional pinned provider source; NOT-INFERENCE")
  return()
endif()
include("${REPOSITORY}/tests/qwen_hc_moe_next_recipe.cmake")
foreach(fragment
    "defined(LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC) && LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC"
    "lie_qwen_hmp_eligible(&projection_request,"
    "ordinary_prefill,parallel_deferred,parallel_q8"
    "reused_inject && !fused_inject && epilogue_route.inject_parts==3"
    "parallel_deferred?const_cast<float*>(res):s_.xn"
    "b.span[LIE_QWEN_HMP_LOW]={s_.hc_gate"
    "b.span[LIE_QWEN_HMP_SCALES]={deferred.scales"
    "b.span[LIE_QWEN_HMP_HALF]={s_.x_half"
    "lie_hip_qwen_hc_mix_parallel(&b,stream_)"
    "An accepted enqueue must never retry the native branch."
    "if (parallel_mix) {"
    "LIE_QWEN_STAGE_Q8_TILED,mixed,n_tokens,c.hidden_size"
    "} else if (epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_SCALAR_UP)")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC parallel caller lost ${fragment}")
  endif()
endforeach()
if(format_code MATCHES "parallel_mix|lie_qwen_hmp_eligible")
  message(FATAL_ERROR "Format-only caller acquired HC parallel specialization")
endif()
file(READ "${REPOSITORY}/cmake/gufo-runtime/CMakeLists.txt" runtime)
foreach(fragment "option(LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC"
    "qualified-component HC publication comparison\" OFF)"
    "if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL \"gfx1151\")")
  string(FIND "${runtime}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC diagnostic build isolation lost ${fragment}")
  endif()
endforeach()
message(STATUS "HC parallel ${HC_MOE_SIGNATURE} source/binding/stage/fallback contract PASS; NOT-INFERENCE")
