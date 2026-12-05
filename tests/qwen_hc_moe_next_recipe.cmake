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
lie_variant_files(ON ON selected changed)
string(JSON code GET "${changed}" "${executor}")
string(JSON declaration GET "${changed}" "${header}")
if(LIE_QWEN_MTP_CACHE_REPLAY_CANDIDATE)
  set(prompt_gate "prefill_phase && !session.mtp_enabled_ && !speculative")
else()
  set(prompt_gate "optimized_prompt")
  foreach(fragment
      "const bool share_mtp_prompt = session.mtp_enabled_ && share_prefill &&"
      "LazyMtpPrefill() && prefill_phase && !speculative && !correction_hidden"
      "n == 2048 && start_pos % 2048 == 0"
      "first_layer == 0 && end_layer == c.num_layers"
      "!session.LieSteeringActive() && session.VisionLayout().PrefixLength() == 0"
      "MtpTracePosition() == UINT32_MAX && lie_gufo::activation_observer == nullptr"
      "const bool optimized_prompt = prefill_phase && !speculative &&\n      (!session.mtp_enabled_ || share_mtp_prompt);")
    string(FIND "${code}" "${fragment}" at)
    if(at LESS 0)
      message(FATAL_ERROR "HC shared-prefill guard lost ${fragment}")
    endif()
  endforeach()
endif()
foreach(fragment
    "defined(LIE_QWEN_HC_MOE_NEXT_ENABLED) && LIE_QWEN_HC_MOE_NEXT_ENABLED"
    "lie_qwen_hc_deferred_inject_ticket deferred_inject{};"
    "il + 1 < end_layer && !c.IsPleLayer(il + 1)"
    "${prompt_gate},\n        adjacent, steering_ffn"
    "prepare_inject ? &layers[il + 1].hc_attn : nullptr, nullptr"
    "prepare_inject ? &deferred_inject : nullptr"
    "${prompt_gate}, &deferred_inject"
    "lie_hip_qwen_hc_moe_next_inject(&b,c.rms_eps,stream_)"
    "lie_qwen_hc_deferred_inject_publish(deferred_ticket,"
    "&hc_state_.deferred,next->inject.f32(),s_.inject)"
    "deferred_ticket, q4_norm.rows ? &q4_norm : &deferred"
    "ordinary_prefill && normed && epilogue_route.fused_inject"
    "(consume_deferred && epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_DEFERRED)"
    "epilogue_route.kind == LIE_QWEN_HC_EPILOGUE_DEFERRED"
    "epilogue_route.fused_inject && !reused_inject"
    "Enqueued producer: never fall back"
    "request.down.storage_type == 1"
    "request.up.storage_type == 1 && request.inject.storage_type == 0"
    "return !p || std::strcmp(p, \"0\") != 0;")
  string(FIND "${code}" "${fragment}" at)
  if(at LESS 0)
    message(FATAL_ERROR "HC deferred consumer contract lost ${fragment}")
  endif()
endforeach()
string(REGEX MATCHALL "deferred_ticket = nullptr" defaults "${declaration}")
list(LENGTH defaults default_count)
if(NOT default_count EQUAL 2)
  message(FATAL_ERROR "Existing batch/decode/MTP callers lost native defaults")
endif()
if(DEFINED OUTPUT_EXECUTOR)
  file(WRITE "${OUTPUT_EXECUTOR}" "${code}")
  file(WRITE "${OUTPUT_HEADER}" "${declaration}")
endif()
set(LIE_QWEN_Q2_OPTIMIZED OFF)
lie_variant_files(ON ON format format_changed)
string(JSON format_code GET "${format_changed}" "${executor}")
if(format_code MATCHES "moe_next_inject|deferred_inject_ticket")
  message(FATAL_ERROR "Format-only caller acquired HC optimization")
endif()
message(STATUS "HC deferred ${HC_MOE_SIGNATURE} source/state/phase and automatic-default isolation PASS; NOT-INFERENCE")

file(READ "${REPOSITORY}/cmake/gufo-runtime/CMakeLists.txt" runtime)
string(FIND "${runtime}" "LIE_QWEN_HC_MOE_NEXT_ENABLED=$<AND:$<BOOL:\${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:\${LIE_HIP_ARCHITECTURE},gfx1151>>" at)
if(at LESS 0 OR runtime MATCHES "LIE_QWEN_HC_MOE_NEXT_DIAGNOSTIC")
  message(FATAL_ERROR "HC automatic default lost optimized/gfx1151 build isolation")
endif()
