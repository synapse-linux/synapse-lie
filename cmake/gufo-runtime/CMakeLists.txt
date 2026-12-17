# SPDX-License-Identifier: MIT
# LIE-owned build scope, verified pinned source/variant. Not upstream release build.
cmake_minimum_required(VERSION 3.21)
include("${CMAKE_CURRENT_LIST_DIR}/../hip-target.cmake")
if(DEFINED CMAKE_HIP_ARCHITECTURES AND NOT CMAKE_HIP_ARCHITECTURES STREQUAL LIE_HIP_ARCHITECTURE)
  message(FATAL_ERROR "CMAKE_HIP_ARCHITECTURES must match LIE_HIP_ARCHITECTURE")
endif()
set(CMAKE_HIP_ARCHITECTURES "${LIE_HIP_ARCHITECTURE}" CACHE STRING "Explicit single HIP target")
project(lie_gufo_subset LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_C17_ROW_READER "Use owned C17 n-gram planning and row I/O" ON)
option(LIE_C17_SAMPLING "Use owned C17 sampling and byte/numeric/Unicode/vocabulary grammar runtimes" ON)
option(LIE_VISION_WEIGHT_DECODE "Decode F16/Q8 vision weights once into BF16" ON)
option(LIE_DIRECTIONAL_STEERING "Build owned directional activation operators" ON)
option(LIE_ATTENTION_DISPATCH_STATS "Record completed prefill attention dispatch" ON)
option(LIE_LONG_CONTEXT_WMMA "Enable sparse WMMA workspace through 1M tokens" ON)
option(LIE_QWEN_Q2_FORMATS "Enable original IQ2/Q2 Qwen storage support" ON)
option(LIE_QWEN_Q2_OPTIMIZED "Integrate the complete retained Q2 numerical provider" ON)
option(LIE_QWEN_F32_PREFILL_ATTENTION "Select the verified F32 prefill attention recipe" ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
include("${LIE_ROOT}/cmake/file-mapping.cmake")
include("${LIE_ROOT}/cmake/gguf-metadata.cmake")
include("${LIE_ROOT}/cmake/gguf-tensors.cmake")
include("${LIE_ROOT}/cmake/gguf-reader.cmake")
include("${LIE_ROOT}/cmake/qwen-gguf-catalog.cmake")
include("${LIE_ROOT}/cmake/session-storage.cmake")
include("${LIE_ROOT}/cmake/qwen-session-control.cmake")
include("${LIE_ROOT}/cmake/resource-slot.cmake")
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
if(NOT IS_DIRECTORY "${GUFO_SOURCE}/src/models/qwen38_flash_next")
  message(FATAL_ERROR "GUFO_SOURCE must be the verified pinned source directory")
endif()
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  f32_head_pair_binding REGEX "^#define LIE_GUFO_F32_HEAD_PAIR 1$")
if(LIE_QWEN_F32_HEAD_PAIR_ENABLED)
  if(NOT f32_head_pair_binding OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR NOT LIE_QWEN_F32_PREFILL_ATTENTION OR
     NOT LIE_QWEN_Q2_OPTIMIZED)
    message(FATAL_ERROR "F32 head-pair requires the composed optimized gfx1151 provider")
  endif()
elseif(f32_head_pair_binding)
  message(FATAL_ERROR "Composed F32 head-pair requires its verified build selection")
endif()
if(LIE_C17_ROW_READER)
  file(READ "${GUFO_SOURCE}/src/models/qwen38_flash_next/ngram.hpp" lie_ngram_header)
  if(NOT lie_ngram_header MATCHES "#define LIE_GUFO_ROW_READER_BINDING 1")
    message(FATAL_ERROR "C17 row reader requires the verified owned source variant")
  endif()
  unset(lie_ngram_header)
endif()
if(LIE_DIRECTIONAL_STEERING)
  file(READ "${GUFO_SOURCE}/src/models/qwen38_flash_next/engine.hpp" lie_engine_header)
  if(NOT lie_engine_header MATCHES "#define LIE_GUFO_DIRECTIONAL_STEERING 1")
    message(FATAL_ERROR "Directional steering requires the verified state-access variant")
  endif()
  unset(lie_engine_header)
endif()

if(LIE_LONG_CONTEXT_WMMA)
  file(READ "${GUFO_SOURCE}/src/models/qwen38_flash_next/engine.hpp" lie_engine_header)
  if(NOT lie_engine_header MATCHES "#define LIE_GUFO_LONG_CONTEXT_WMMA 1")
    message(FATAL_ERROR "Long-context WMMA requires the verified owned source variant")
  endif()
  unset(lie_engine_header)
endif()
if(LIE_QWEN_Q2_FORMATS)
  file(READ "${GUFO_SOURCE}/src/models/qwen38_flash_next/config.hpp" lie_config_header)
  if(NOT lie_config_header MATCHES "expert_down_input")
    message(FATAL_ERROR "Qwen Q2 formats require the verified owned source variant")
  endif()
  unset(lie_config_header)
endif()
if(LIE_QWEN_F32_PREFILL_ATTENTION)
  file(READ "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp" lie_attention_source)
  if(NOT lie_attention_source MATCHES "LIE F32 prefill attention policy")
    message(FATAL_ERROR "F32 prefill attention requires the verified owned source variant")
  endif()
  unset(lie_attention_source)
endif()
list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
find_package(hip REQUIRED)
find_package(hipblas REQUIRED)
find_package(hipblaslt REQUIRED)
find_package(rocblas REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(CURL REQUIRED)
find_package(Threads REQUIRED)
find_path(HIPCUB_INCLUDE_DIR hipcub/hipcub.hpp REQUIRED)
find_path(ROCPRIM_INCLUDE_DIR rocprim/rocprim.hpp REQUIRED)
# These required Qwen files do not use rocWMMA. No fabricated include path.
set(CORE
  src/core/image.cpp src/core/crypto/sha256.cpp src/core/gguf_reader.cpp
  src/core/gguf_identity.cpp src/core/json_constraint.cpp
  src/core/json_schema_lexeme.cpp src/core/json_schema_regex.cpp src/core/sampling.cpp
  src/core/quant/ggml_dequant.cpp src/core/hip/weight_upload.cpp
  src/core/hip/hipblaslt_plan_database.cpp src/core/speculative/speculative_verifier.cpp
  src/models/qwen/tokenizer.cpp src/models/qwen/chat_template.cpp
  src/models/qwen/vision/prompt.cpp src/models/qwen/vision/encoder.hip
  src/models/qwen/vision/device_input.hip
  src/models/qwen/hip/kernels/hipblaslt_gemm.hip
  src/models/qwen/hip/kernels/sample.hip)
list(TRANSFORM CORE PREPEND "${GUFO_SOURCE}/")
list(APPEND CORE "${LIE_ROOT}/src/dry.c" "${LIE_ROOT}/src/penalties.c" "${LIE_ROOT}/src/sampling.c" "${LIE_ROOT}/src/sampling_history.c" "${LIE_ROOT}/src/sampling_storage.c" "${LIE_ROOT}/src/request_sampler.c" "${LIE_ROOT}/src/sampling_distribution.c" "${LIE_ROOT}/src/grammar.c" "${LIE_ROOT}/src/grammar_builder.c" "${LIE_ROOT}/src/schema_transform.c" "${LIE_ROOT}/src/schema_values.c" "${LIE_ROOT}/src/grammar_cache.c" "${LIE_ROOT}/src/ordered_cache.c" "${LIE_ROOT}/src/grammar_composition.c" "${LIE_ROOT}/src/binary64.c" "${LIE_ROOT}/src/json_parse.c" "${LIE_ROOT}/src/json_value.c" "${LIE_ROOT}/src/json_store.c" "${LIE_ROOT}/src/schema_memo.c" "${LIE_ROOT}/src/schema_dispatch.c" "${LIE_ROOT}/src/schema_visit.c" "${LIE_ROOT}/src/schema_root.c" "${LIE_ROOT}/src/schema_compile.c" "${LIE_ROOT}/src/schema_compiler.c" "${LIE_ROOT}/src/schema_arena.c" "${LIE_ROOT}/src/schema_string.c" "${LIE_ROOT}/src/schema_frontend.c" "${LIE_ROOT}/src/schema_body.c" "${LIE_ROOT}/src/schema_number.c" "${LIE_ROOT}/src/schema_integer.c" "${LIE_ROOT}/src/schema_format.c" "${LIE_ROOT}/src/grammar_number.c" "${LIE_ROOT}/src/grammar_regex.c" "${LIE_ROOT}/src/grammar_string.c" "${LIE_ROOT}/src/grammar_lexeme.c" "${LIE_ROOT}/src/grammar_vocabulary.c" "${LIE_ROOT}/src/grammar_regex_compile.c" "${LIE_ROOT}/src/grammar_regex_parse.c" "${LIE_ROOT}/src/grammar_unicode.c")
list(APPEND CORE "${LIE_ROOT}/src/vision_image_decode.c")
list(APPEND CORE "${LIE_ROOT}/src/weight_decode.c" "${LIE_ROOT}/src/dispatch.c"
  "${LIE_ROOT}/src/tool_syntax.c" "${LIE_ROOT}/src/tool_format.c"
  "${LIE_ROOT}/src/row_reader.c" "${LIE_ROOT}/src/row_stage.c" "${LIE_ROOT}/src/models/qwen_ngram.c" "${LIE_ROOT}/src/models/qwen_preparation.c")
set_source_files_properties("${LIE_ROOT}/src/weight_decode.c" PROPERTIES
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
list(APPEND CORE "${LIE_ROOT}/src/steering_activation.c")
include("${LIE_ROOT}/cmake/qwen-matrix.cmake")
foreach(file IN LISTS LIE_QWEN_DENSE_POLICY_SOURCES)
  list(APPEND CORE "${LIE_ROOT}/${file}")
endforeach()
# Compile owned vision kernels beside the original encoder, preserving O2 and
# the same HIP definitions. Do not inherit the text target's fast-math options.
foreach(file IN LISTS LIE_QWEN_VISION_NUMERICAL_SOURCES)
  list(APPEND CORE "${LIE_ROOT}/${file}")
  set_source_files_properties("${LIE_ROOT}/${file}" PROPERTIES LANGUAGE HIP)
endforeach()
include("${LIE_ROOT}/cmake/release-plan.cmake")
include("${LIE_ROOT}/cmake/weight-upload.cmake")
if(LIE_QWEN_Q2_OPTIMIZED)
  list(REMOVE_ITEM CORE "${GUFO_SOURCE}/src/core/hip/weight_upload.cpp")
  list(APPEND CORE "${LIE_ROOT}/kernels/hip/weight_upload.cpp")
endif()
if(LIE_QWEN_Q2_OPTIMIZED)
  foreach(file IN LISTS LIE_SHARED_SAMPLING_NUMERICAL_SOURCES)
    list(APPEND CORE "${LIE_ROOT}/${file}")
    set_source_files_properties("${LIE_ROOT}/${file}" PROPERTIES LANGUAGE HIP)
  endforeach()
endif()
add_library(gufo_core STATIC ${CORE})
target_link_libraries(gufo_core PUBLIC lie_release_plan lie_resource_slot lie_weight_upload lie_gguf_reader lie_qwen_gguf_catalog lie_session_storage lie_qwen_session_control lie_qwen_mtp_batch)
target_include_directories(gufo_core PUBLIC "${GUFO_SOURCE}")
target_include_directories(gufo_core PUBLIC "${LIE_ROOT}/include")
include("${LIE_ROOT}/cmake/provider/Source.cmake")
lie_verify_binary64_vendor("${LIE_ROOT}")
target_include_directories(gufo_core PRIVATE "${LIE_ROOT}/adapters" "${LIE_ROOT}/third_party/ryu" "${LIE_ROOT}/kernels/hip")
target_include_directories(gufo_core SYSTEM PRIVATE ${HIPCUB_INCLUDE_DIR} ${ROCPRIM_INCLUDE_DIR})
target_compile_definitions(gufo_core PUBLIC ENGINE_ENABLE_HIP=1)
target_compile_definitions(gufo_core PUBLIC LIE_C17_ROW_READER=$<BOOL:${LIE_C17_ROW_READER}>)
target_compile_definitions(gufo_core PUBLIC LIE_C17_SAMPLING=$<BOOL:${LIE_C17_SAMPLING}>)
target_compile_definitions(gufo_core PUBLIC LIE_VISION_WEIGHT_DECODE=$<BOOL:${LIE_VISION_WEIGHT_DECODE}>)
target_compile_definitions(gufo_core PUBLIC LIE_DIRECTIONAL_STEERING=$<BOOL:${LIE_DIRECTIONAL_STEERING}>)
target_compile_definitions(gufo_core PUBLIC LIE_ATTENTION_DISPATCH_STATS=$<BOOL:${LIE_ATTENTION_DISPATCH_STATS}>)
target_compile_definitions(gufo_core PUBLIC LIE_LONG_CONTEXT_WMMA=$<BOOL:${LIE_LONG_CONTEXT_WMMA}>)
target_compile_definitions(gufo_core PUBLIC LIE_QWEN_Q2_FORMATS=$<BOOL:${LIE_QWEN_Q2_FORMATS}>)
target_compile_definitions(gufo_core PUBLIC LIE_QWEN_Q2_OPTIMIZED=$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>)
target_link_libraries(gufo_core PUBLIC ICU::uc ICU::i18n OpenSSL::Crypto PNG::PNG JPEG::JPEG CURL::libcurl
  Threads::Threads hip::host roc::hipblas roc::hipblaslt roc::rocblas m)
# Retain the upstream model target, file dialects, wave sizes and numerical flags.
set(PROJECT_SOURCE_DIR "${GUFO_SOURCE}")
add_subdirectory("${GUFO_SOURCE}/src/models/qwen38_flash_next" src/models/qwen38_flash_next)
target_include_directories(gufo_qwen38_flash_next_mmq PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip")
target_include_directories(gufo_qwen38_flash_next PRIVATE "${LIE_ROOT}/adapters")
target_include_directories(gufo_qwen38_flash_next PRIVATE "${LIE_ROOT}/kernels/hip")
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
  vector_filter_binding REGEX "^#define LIE_GUFO_VECTOR_FILTER 1$")
if(vector_filter_binding)
  if(NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "Vector draft confidence needs the guarded wave32 Halo provider")
  endif()
  set(score_kernel "${LIE_ROOT}/kernels/hip/qwen_flash/mtp_confidence/confidence.hip")
  target_sources(gufo_qwen38_flash_next PRIVATE "${score_kernel}")
  set_source_files_properties("${score_kernel}" TARGET_DIRECTORY gufo_qwen38_flash_next
    PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-fno-finite-math-only")
endif()
# Host table I/O is selected by the shared C17 policy for this verified target.
# Keep this definition on the owning TU, rather than an unused adapter target.
set_source_files_properties("${GUFO_SOURCE}/src/models/qwen38_flash_next/ngram.cpp"
  TARGET_DIRECTORY gufo_qwen38_flash_next PROPERTIES
  COMPILE_DEFINITIONS "LIE_HIP_ARCHITECTURE=\"${LIE_HIP_ARCHITECTURE}\"")

# Qualified R481 attention caller in normal gfx1151 builds. The isolated
# comparison retains its private switch; other targets keep the native TU.
option(LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC
  "Build the private qualified attention caller-surface comparison" OFF)
if(LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC AND
   (NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
      LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC OR
      LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC OR
      LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC OR LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC))
  message(FATAL_ERROR "Attention fixed-entry comparison requires isolated optimized gfx1151")
endif()
# Owned numerical ports inherit the exact original target's HIP dialect, wave
# size and arithmetic flags. They do not create a different precision profile.
option(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC
  "Build the private qualified original-Q8 SSM address comparison" OFF)
option(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC
  "Build the private qualified SSM LDS layout comparison" OFF)
include("${LIE_ROOT}/cmake/qwen-ssm-delivery.cmake")
lie_qwen_ssm_buffer_default(LIE_QWEN_SSM_Q8_BUFFER_ENABLED
  "${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}"
  "${LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC}"
  "${LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC}")
lie_qwen_ssm_layout_default(LIE_QWEN_SSM_LDS_COLOUR_ENABLED
  "${LIE_QWEN_SSM_Q8_BUFFER_ENABLED}"
  "${LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC}")
lie_qwen_ssm_grid4_default(LIE_QWEN_SSM_GRID4_FIXED_ENABLED
  "${LIE_QWEN_SSM_LDS_COLOUR_ENABLED}")
lie_qwen_ssm_grid4_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}"
  "${LIE_QWEN_SSM_GRID4_FIXED_ENABLED}")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_SSM_Q8_BUFFER_ENABLED=$<BOOL:${LIE_QWEN_SSM_Q8_BUFFER_ENABLED}>"
  "LIE_QWEN_SSM_LDS_COLOUR_ENABLED=$<BOOL:${LIE_QWEN_SSM_LDS_COLOUR_ENABLED}>"
  "LIE_QWEN_SSM_GRID4_FIXED_ENABLED=$<BOOL:${LIE_QWEN_SSM_GRID4_FIXED_ENABLED}>")
set_property(SOURCE "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_SSM_GRID4_FIXED_ENABLED=$<BOOL:${LIE_QWEN_SSM_GRID4_FIXED_ENABLED}>")
if(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_SSM_Q8_BUFFER_ENABLED)
    message(FATAL_ERROR "SSM LDS layout comparison requires isolated optimized gfx1151 buffer delivery")
  endif()
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
      LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC)
    message(FATAL_ERROR "SSM Q8 address comparison requires isolated optimized gfx1151")
  endif()
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=1")
endif()
foreach(file IN LISTS LIE_QWEN_NUMERICAL_SOURCES)
  if(((LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151") OR
       LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC) AND
      file STREQUAL "kernels/hip/qwen_flash/f16_projection.hip")
    # This TU includes the original in full; never link duplicate native exports.
    set(file "kernels/hip/qwen_flash/attention_fixed_surface.hip")
  endif()
  target_sources(gufo_qwen38_flash_next PRIVATE "${LIE_ROOT}/${file}")
  set_source_files_properties("${LIE_ROOT}/${file}" PROPERTIES LANGUAGE HIP)
endforeach()
if((LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151") OR
   LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=$<NOT:$<BOOL:${LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC}>>"
    "LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC=$<BOOL:${LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC}>")
endif()
if(LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" AND
   NOT LIE_QWEN_F32_PREFILL_ATTENTION AND NOT LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC AND
   NOT LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC AND NOT LIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC)
  set_property(SOURCE "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    LIE_QWEN_COMPACT_FINAL_NATIVE=1)
endif()
set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/small.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next PROPERTIES
  COMPILE_DEFINITIONS "LIE_HC_CACHE_PACKED_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next PROPERTIES
  COMPILE_DEFINITIONS "LIE_HC_WAVE_SCALE_GFX1151=$<AND:$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>,$<NOT:$<BOOL:${LIE_HC_WAVE_SCALE_NATIVE_CONTROL}>>>")
# Same single-use handoff for bench/server; automatic only on the measured
# gfx1151 build. Device arithmetic and unqualified-target fallbacks are retained.
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_ANTIREZ_AR_KEY_PREFETCH=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>"
  "LIE_HC_NEXT_INJECT_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/device_model.cpp"
  "${LIE_ROOT}/kernels/hip/qwen_flash/routed.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_Q4_WIDE_DOWN_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/moe_vector.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_MXFP4_ROWS4_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/moe_vector.hip"
                    "${LIE_ROOT}/kernels/hip/qwen_flash/moe_batch_wave64.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_Q4_GATE_ONE_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_cohort_gate.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_IQ2_COHORT_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/indexer.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_INDEXER_PARTITION_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/recurrent.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_GDN_PAIR_GFX1151=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>"
  "LIE_QWEN_GDN_PREFILL_FUSED_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>"
  "LIE_QWEN_GDN_LOCAL_QK_C1_GFX1151=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  point_f32_binding REGEX "^#include \"lie/qwen_point_attention.h\"$")
if(point_f32_binding)
  if(NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1150" OR NOT LIE_QWEN_F32_PREFILL_ATTENTION OR
     NOT LIE_QWEN_Q2_OPTIMIZED OR LIE_QWEN_F32_HEAD_PAIR_ENABLED)
    message(FATAL_ERROR "Point F32 prefill requires the optimized gfx1150 provider")
  endif()
  target_sources(gufo_qwen38_flash_next PRIVATE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_point.hip")
endif()
set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>")
# The C1 engine selects the first SSM panel using the same build capability.
set_property(SOURCE
  "${LIE_ROOT}/kernels/hip/qwen_flash/attention.hip"
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/engine.cpp"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_F32_HEAD_PAIR_ENABLED=$<BOOL:${LIE_QWEN_F32_HEAD_PAIR_ENABLED}>")
if(LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
  set(packed_v "${LIE_ROOT}/kernels/hip/qwen_flash/attention_packed_v.hip")
  target_sources(gufo_qwen38_flash_next PRIVATE "${packed_v}")
  set_source_files_properties("${packed_v}" PROPERTIES LANGUAGE HIP)
  set_property(SOURCE "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    LIE_QWEN_ATTENTION_PACKED_V_ENABLED=1)
endif()
option(LIE_QWEN_MXFP4_MMQ_DIAGNOSTIC "Build the Qwen Q4 MXFP4 prefill MMQ comparison" OFF)
if(LIE_QWEN_MXFP4_MMQ_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "Qwen Q4 MXFP4 MMQ comparison requires optimized gfx1151")
  endif()
  set(qwen_rocm "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm")
  set_property(SOURCE "${qwen_rocm}/executor.cpp"
    "${qwen_rocm}/mmq/qfn_mmq.hip.cpp" "${qwen_rocm}/mmq/quantize.hip.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    LIE_QWEN_MXFP4_MMQ_ENABLED=1)
endif()
# Exact HC producer epilogue, qualified on gfx1151 at ordinary2048-row prefill.
# Both front ends share this executor; other targets retain the native path.
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_HC_DOWN_CHAIN_ENABLED=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
option(LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC
  "Build the private exact HC half-only publication model comparison" OFF)
option(LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC
  "Build the private qualified HC fixed-entry shared model comparison" OFF)
if(LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC AND
   (NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
      LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC OR
      LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC OR LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC))
  message(FATAL_ERROR "HC fixed-entry comparison requires isolated optimized gfx1151")
endif()
if((LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" AND
    NOT LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC) OR
   LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC)
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_fixed_surface.hip")
  set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_fixed_surface.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_fixed_surface.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED=$<NOT:$<BOOL:${LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC}>>"
    "LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC=$<BOOL:${LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC}>"
    "LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC=$<BOOL:${LIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC}>")
endif()
if(LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "HC half-only model comparison requires optimized gfx1151")
  endif()
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_f16.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC=1")
endif()
option(LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC
  "Build the internal original-product Q8 K-cooperation comparison" OFF)
option(LIE_QWEN_Q8_FIXED6144_MODEL_SCREEN
  "Build the private ordinary-AR Q8 fixed6144 comparison" OFF)
if(LIE_QWEN_Q8_FIXED6144_MODEL_SCREEN)
  include("${LIE_ROOT}/cmake/qwen-q8-fixed6144-model.cmake")
  lie_qwen_q8_fixed6144_model_check("${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}")
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/vector.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q8_FIXED6144_DIAGNOSTIC=1")
  # Parse libstdc++ chrono/format before HIP's legacy __noinline__ macro.
  # The numerical HIP recipe already uses this include order.
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS
    "-include" "chrono")
endif()
option(LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC
  "Build the internal R501 clock-free HC MoE model comparison" OFF)
if(LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "HC issue-fence model qualification requires optimized gfx1151")
  endif()
endif()
option(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC
  "Build the private R325 HC normalized-row delivery model comparison" OFF)
# R501 complete operator, R508 full256K same-binary and R513 actual normal
# delivery qualify the prefill producer. Internal comparisons retain their
# original control; no environment/public switch changes normal policy.
include("${LIE_ROOT}/cmake/qwen-hc-delivery.cmake")
lie_qwen_hc_moe_issue_fence_default(hc_moe_issue_fence_default_enabled
  "${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}"
  "${LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC}"
  "${LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC}")
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED=$<BOOL:${hc_moe_issue_fence_default_enabled}>"
  "LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC=$<BOOL:${LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC}>")
# HC normalized-row caller eligibility.
option(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC
  "Build the private qualified HC balanced-producer model comparison" OFF)
if(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
      LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC OR LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC)
    message(FATAL_ERROR "HC balanced model qualification requires isolated optimized gfx1151")
  endif()
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC=1")
endif()
# HC balanced model qualification end.
if((LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151") OR
    LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "HC register-even model qualification requires optimized gfx1151")
  endif()
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_HC_REGISTER_EVEN_ENABLED=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>"
    "LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC=$<BOOL:${LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC}>")
endif()
# R197/R199/R200 qualify the deferred MoE-to-next-injection handoff only
# for gfx1151 ordinary2048-row prefill. The shared owner enforces the row,
# phase, storage and adjacent-consumer contract; other targets stay native.
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_HC_MOE_NEXT_ENABLED=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>")
option(LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC
  "Build the internal original Q2 global32 prefill comparison" OFF)
option(LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC
  "Build the internal qualified reuse-aware Q2 prefill comparison" OFF)
option(LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC
  "Build the internal qualified IQ2 header-reuse prefill comparison" OFF)
option(LIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC
  "Build the internal qualified compact-tag QK model comparison" OFF)
option(LIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC
  "Build the internal qualified late-V attention staging comparison" OFF)
option(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC
  "Build the internal ordinary-prefill fixed Q2 caller-surface comparison" OFF)
option(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC
  "Build the internal ordinary-prefill Q2 live activation-store comparison" OFF)
option(LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC
  "Build the internal qualified-component HC publication comparison" OFF)
option(LIE_QWEN_HC_Q8_NORM_VIEW_DIAGNOSTIC
  "Build the internal exact HC normalized-view model comparison" OFF)
option(LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC
  "Build the private R352 HC Q8 register-delivery model comparison" OFF)
# R352/R355/R357 bind the exact Q8 producer to ordinary PP2048 through256K.
# Both products use this executor; C17 retains phase/context/span eligibility.
if((LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151") OR
    LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "HC Q8 register-delivery comparison requires optimized gfx1151")
  endif()
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_HC_Q8_REGISTER_EVEN_ENABLED=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>"
    "LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC=$<BOOL:${LIE_QWEN_HC_Q8_REGISTER_EVEN_DIAGNOSTIC}>")
endif()
option(LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC
  "Build the internal exact IQ2 direct-group commit comparison" OFF)
option(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC
  "Build the separately qualified BN64 IQ2 component for model comparison" OFF)
option(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
  "Build the separately qualified paired-wave BN64 model comparison" OFF)
option(LIE_QWEN_Q2_PACK_WAVE_MAX_DIAGNOSTIC
  "Build the private context-selected Q2 activation pack comparison" OFF)
if(LIE_QWEN_Q2_PACK_WAVE_MAX_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "Q2 wave-maximum pack requires optimized gfx1151")
  endif()
  set_property(SOURCE
    "${LIE_ROOT}/kernels/hip/qwen_flash/routed.hip"
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q2_PACK_WAVE_MAX_ENABLED=1")
endif()
option(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC
  "Build the private wider-feature IQ2 model comparison" OFF)
option(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC
  "Build the private qualified original-IQ2 global32 address comparison" OFF)
include("${LIE_ROOT}/cmake/qwen-iq2-weight-delivery.cmake")
lie_qwen_iq2_weight_global32_check("${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}")
option(LIE_QWEN_IQ2_FEATURE_CONTEXT_DIAGNOSTIC
  "Build the private late-context IQ2 comparison preserving the normal early envelope" OFF)
if(LIE_QWEN_IQ2_FEATURE_CONTEXT_DIAGNOSTIC AND
   (NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
    LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC OR LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC OR
    LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC OR LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC))
  message(FATAL_ERROR "IQ2 feature-context comparison requires normal optimized gfx1151 and one context selector")
endif()
set(LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS 128 CACHE STRING
  "Separately qualified token width for the private IQ2 feature comparison")
if(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC AND
   (NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
    LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC OR LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC OR
    NOT LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS MATCHES "^(64|128)$"))
  message(FATAL_ERROR "IQ2 feature-wide comparison requires optimized gfx1151 and one valid producer")
endif()
if(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC AND
   (NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
    LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC))
  message(FATAL_ERROR "Paired-wave comparison requires optimized gfx1151 and a single BN64 producer")
endif()
if(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC AND NOT LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC)
  message(FATAL_ERROR "BN64 IQ2 comparison requires the shared internal IQ2 caller")
endif()
option(LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC
  "Qualify the private IQ2 context interval; no normal admission" OFF)
if(LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC AND NOT LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC)
  message(FATAL_ERROR "IQ2 context qualifier requires the internal IQ2 candidate")
endif()
if((LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151") OR
    LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "IQ2 commit comparison requires optimized gfx1151")
  endif()
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_direct_commit.hip")
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_direct_commit.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    # Historical name selects the exact R251/R320/R323 numerical body.
    # Do not drop this definition when enabling normal shared-owner delivery.
    "LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC=1")
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_direct_commit.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS
    -O3 -ffast-math -fno-finite-math-only)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_IQ2_COMMIT_ENABLED=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>"
    "LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC=$<BOOL:${LIE_QWEN_IQ2_COMMIT_DIAGNOSTIC}>"
    "LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC=$<BOOL:${LIE_QWEN_IQ2_COMMIT_CONTEXT_DIAGNOSTIC}>")
  if(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC)
    target_sources(gufo_qwen38_flash_next PRIVATE
      "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_narrow_commit.hip")
    set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_narrow_commit.hip"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
      "LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC=1"
      "LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC=1")
    set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_narrow_commit.hip"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS
      -O3 -ffast-math -fno-finite-math-only)
    set_property(SOURCE
      "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
      "LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC=1")
  endif()
  if(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC)
    target_sources(gufo_qwen38_flash_next PRIVATE
      "${LIE_ROOT}/tools/qualification/iq2-paired-wave-probe.hip")
    set_property(SOURCE "${LIE_ROOT}/tools/qualification/iq2-paired-wave-probe.hip"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
      "LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC=1"
      "LIE_IQ2_PAIRED_WAVE_TILE_ROWS=64")
    set_property(SOURCE "${LIE_ROOT}/tools/qualification/iq2-paired-wave-probe.hip"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS
      -O3 -ffast-math -fno-finite-math-only)
    set_property(SOURCE
      "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
      "LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC=1")
  endif()
  # Normal BN128 retains the C17 early 2K..8K envelope. R589 qualifies global32
  # inside that same envelope; private context studies do not extend its default.
  # Private alternate producers suppress the automatic instance; C17 owns context.
  set(feature_default_enabled OFF)
  if(LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" AND
      NOT LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC AND
      NOT LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC AND
      NOT LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
    set(feature_default_enabled ON)
  endif()
  if(feature_default_enabled OR LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
    lie_qwen_iq2_weight_global32_default(global32_default_enabled
      "${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}")
    set(feature_tile_rows 128)
    if(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
      set(feature_tile_rows "${LIE_QWEN_IQ2_FEATURE_WIDE_TILE_ROWS}")
    endif()
    target_sources(gufo_qwen38_flash_next PRIVATE
      "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_feature_wide.hip")
    if(global32_default_enabled OR LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC)
      target_sources(gufo_qwen38_flash_next PRIVATE
        "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_weight_global32.hip")
      set_property(SOURCE
        "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_feature_wide.hip"
        "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_weight_global32.hip"
        TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
        "LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED=$<BOOL:${global32_default_enabled}>"
        "LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC=$<BOOL:${LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC}>")
      set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_weight_global32.hip"
        TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
        "LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=1"
        "LIE_IQ2_FEATURE_WIDE_TILE_ROWS=128")
      set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_weight_global32.hip"
        TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS
        -O3 -ffast-math -fno-finite-math-only)
    endif()
    set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_feature_wide.hip"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
      # Historical numerical compilation guard, independent of model admission.
      "LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=1"
      "LIE_IQ2_FEATURE_WIDE_TILE_ROWS=${feature_tile_rows}")
    set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_feature_wide.hip"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS
      -O3 -ffast-math -fno-finite-math-only)
    set_property(SOURCE
      "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
      TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
      "LIE_QWEN_IQ2_FEATURE_WIDE_ENABLED=$<BOOL:${feature_default_enabled}>"
      "LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=$<BOOL:${LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC}>")
  endif()
endif()
option(LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC
  "Build the internal context-selected exact indexer model comparison" OFF)
option(LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC
  "Build the internal exact indexer register-carry model comparison" OFF)
option(LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC
  "Build the private same-module four/eight-query indexer comparison" OFF)
option(LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC
  "Build the private four-query/native-versus-word mark model comparison" OFF)
if(LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC AND
    (LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC OR LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC OR
     LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC))
  message(FATAL_ERROR "Word mark comparison requires the selected four-query caller")
endif()
if((LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC AND LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC) OR
    (LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC AND
      (LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC OR LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC)))
  message(FATAL_ERROR "Select only one diagnostic indexer instance")
endif()
if(LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC OR LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC OR
    LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC OR LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "Indexer pair comparison requires optimized gfx1151")
  endif()
endif()
set(indexer_carry_default_enabled OFF)
if(LIE_QWEN_Q2_OPTIMIZED AND LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" AND
    NOT LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC AND
    NOT LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC AND
    NOT LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC AND
    NOT LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC)
  set(indexer_carry_default_enabled ON)
endif()
if(LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC)
  # The full original model caller is shared by bench/server. No interception
  # of HIP launches, numerical body copying or normal default change.
  set(indexer_instance indexer_word_model.hip)
  set(indexer_definition LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1
    LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC=0 LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC=1)
  set(LIE_QWEN_INDEXER_WORD_OBJECT "" CACHE FILEPATH "Qualified private word-mark object")
  set(LIE_QWEN_INDEXER_WORD_OBJECT_SHA256 "" CACHE STRING "Qualified word-mark object digest")
  if(NOT IS_ABSOLUTE "${LIE_QWEN_INDEXER_WORD_OBJECT}" OR
      NOT EXISTS "${LIE_QWEN_INDEXER_WORD_OBJECT}" OR
      NOT LIE_QWEN_INDEXER_WORD_OBJECT_SHA256 MATCHES "^[0-9a-f]+$")
    message(FATAL_ERROR "Word mark comparison requires the qualified object and SHA256")
  endif()
  string(LENGTH "${LIE_QWEN_INDEXER_WORD_OBJECT_SHA256}" word_hash_length)
  file(SHA256 "${LIE_QWEN_INDEXER_WORD_OBJECT}" word_object_hash)
  if(NOT word_hash_length EQUAL 64 OR
      NOT word_object_hash STREQUAL LIE_QWEN_INDEXER_WORD_OBJECT_SHA256 OR
      NOT word_object_hash STREQUAL "84c5b5d0a3846cbe910390e81837c12c02473bbc869418ebf18c56628d4e5458")
    message(FATAL_ERROR "Qualified word-mark object digest differs")
  endif()
  set_source_files_properties("${LIE_QWEN_INDEXER_WORD_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
  target_sources(gufo_qwen38_flash_next PRIVATE "${LIE_QWEN_INDEXER_WORD_OBJECT}")
elseif(LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC)
  set(indexer_instance indexer_reuse_compare.hip)
  # The original shared caller/context gate remains automatic in both arms.
  set(indexer_definition LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1
    LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC=0)
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/indexer_reuse_compare.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC=1")
elseif(indexer_carry_default_enabled)
  # Same qualified numerical bodies and original shared caller as R518.
  # Normal clients have no private runtime override; C17 retains four/native
  # fallbacks outside the qualified subcall/ordinary-prefill envelope.
  set(indexer_instance indexer_reuse_compare.hip)
  set(indexer_definition LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=1
    LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC=0)
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/indexer_reuse_compare.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_INDEXER_REUSE8_NORMAL=1")
elseif(LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC)
  set(indexer_instance indexer_float_carry.hip)
  set(indexer_definition
    "LIE_QWEN_INDEXER_FLOAT_CARRY_ENABLED=$<BOOL:${indexer_carry_default_enabled}>"
    "LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC=$<BOOL:${LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC}>")
elseif(LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC)
  set(indexer_instance indexer_query_pair.hip)
  set(indexer_definition LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC=1)
endif()
if(indexer_carry_default_enabled OR LIE_QWEN_INDEXER_PAIR_DIAGNOSTIC OR
    LIE_QWEN_INDEXER_FLOAT_CARRY_DIAGNOSTIC OR LIE_QWEN_INDEXER_REUSE8_MODEL_DIAGNOSTIC OR
    LIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC)
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash/${indexer_instance}")
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "${indexer_definition}")
endif()
if(LIE_QWEN_INDEXER_PACKED_F16_SCREEN)
  if(NOT indexer_carry_default_enabled)
    message(FATAL_ERROR "Packed F16 indexer screen requires the normal optimized gfx1151 carry provider")
  endif()
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash/indexer_packed_f16.hip")
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/indexer_packed_f16.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS
    -fno-fast-math -ffp-contract=off)
endif()
# The shared C17 owner still validates the exact ordinary-prefill shape,
# half-stage identity and borrowed lifetime. No separate bench/server switch.
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_HC_Q8_NORM_VIEW_ENABLED=$<AND:$<BOOL:${LIE_QWEN_Q2_OPTIMIZED}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>")
if(LIE_QWEN_HC_Q8_NORM_VIEW_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "HC normalized view requires optimized gfx1151")
  endif()
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_HC_Q8_NORM_VIEW_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "HC publication comparison requires optimized gfx1151")
  endif()
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_HC_MIX_PARALLEL_DIAGNOSTIC=1")
endif()
include("${LIE_ROOT}/cmake/qwen-attention-tagged-model.cmake")
lie_qwen_attention_tagged_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")
include("${LIE_ROOT}/cmake/qwen-q8-cu-mode.cmake")
lie_qwen_q8_cu_mode_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")
if(LIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC)
  include("${LIE_ROOT}/cmake/qwen-attention-wave-model.cmake")
  lie_qwen_attention_wave_model_check("${LIE_QWEN_Q2_OPTIMIZED}"
    "${LIE_HIP_ARCHITECTURE}" "${LIE_QWEN_F32_PREFILL_ATTENTION}")
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/tools/qualification/attention-wave-staging.hip"
    "${LIE_ROOT}/tools/qualification/attention-query-group-plan.c"
    "${LIE_ROOT}/src/models/qwen_attention_wave_submit.c"
    "${LIE_ROOT}/kernels/hip/qwen_flash/attention_wave_residency.hip")
  set_source_files_properties(
    "${LIE_ROOT}/tools/qualification/attention-wave-staging.hip"
    "${LIE_ROOT}/kernels/hip/qwen_flash/attention_wave_residency.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/attention_wave_residency.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS --offload-host-only)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/src/models/qwen_attention_wave_submit.c"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_ATTENTION_WAVE_STAGING_MODEL_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC)
  include("${LIE_ROOT}/cmake/qwen-iq2-header-reuse-model.cmake")
  lie_qwen_iq2_header_reuse_model_check("${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}")
  lie_qwen_iq2_header_reuse_model_object_check()
  set_source_files_properties("${LIE_QWEN_IQ2_HEADER_REUSE_QUALIFIED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_QWEN_IQ2_HEADER_REUSE_QUALIFIED_OBJECT}"
    "${LIE_ROOT}/src/models/qwen_iq2_header_reuse_submit.c"
    "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_header_reuse_residency.hip")
  set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/iq2_header_reuse_residency.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_header_reuse_residency.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS --offload-host-only)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/src/models/qwen_iq2_header_reuse_submit.c"
    "${LIE_ROOT}/kernels/hip/qwen_flash/iq2_header_reuse_residency.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_IQ2_HEADER_REUSE_MODEL_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC)
  include("${LIE_ROOT}/cmake/qwen-q2-reuse4-model.cmake")
  lie_qwen_q2_reuse4_model_check("${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}")
  lie_qwen_q2_reuse4_model_object_check()
  set(reuse4_generated "${CMAKE_CURRENT_BINARY_DIR}/lie-q2-reuse4")
  file(MAKE_DIRECTORY "${reuse4_generated}")
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/q2-reuse4-compose.py"
    --canonical "${LIE_ROOT}/kernels/hip/qwen_flash/routed.hpp"
    --output "${reuse4_generated}/q2-reuse4-generated.hpp"
    COMMAND_ERROR_IS_FATAL ANY)
  set_source_files_properties("${LIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_QWEN_Q2_REUSE4_QUALIFIED_OBJECT}"
    "${LIE_ROOT}/src/models/qwen_q2_reuse4_submit.c"
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_reuse4_residency.hip")
  target_include_directories(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/tools/qualification" "${LIE_ROOT}/kernels/hip/qwen_flash"
    "${reuse4_generated}")
  set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/q2_reuse4_residency.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE "${LIE_ROOT}/kernels/hip/qwen_flash/q2_reuse4_residency.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_OPTIONS --offload-host-only)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/src/models/qwen_q2_reuse4_submit.c"
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_reuse4_residency.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q2_REUSE4_MODEL_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151" OR
      LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC OR LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC)
    message(FATAL_ERROR "Q2 code-address model comparison requires isolated optimized gfx1151")
  endif()
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_code_address.hip")
  target_include_directories(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash")
  set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/q2_code_address.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_code_address.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q2_CODE_ADDRESS_DIAGNOSTIC=1"
    "LIE_QWEN_Q2_CODE_ADDRESS_MODE=1"
    "LIE_QWEN_Q2_CODE_ADDRESS_MODEL_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC)
  if(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC OR NOT LIE_QWEN_Q2_OPTIMIZED OR
     NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "Fixed Q2 surface requires isolated optimized gfx1151")
  endif()
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_fixed_surface.hip")
  set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/q2_fixed_surface.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_fixed_surface.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC=1")
endif()
if(LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "Q2 live activation-store comparison requires optimized gfx1151")
  endif()
  target_sources(gufo_qwen38_flash_next PRIVATE
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_live_act.hip")
  set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/q2_live_act.hip"
    PROPERTIES LANGUAGE HIP)
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    "${LIE_ROOT}/kernels/hip/qwen_flash/q2_live_act.hip"
    TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC=1")
endif()
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  "${LIE_ROOT}/kernels/hip/qwen_flash/vector.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC=$<AND:$<BOOL:${LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC}>,$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>>")
# Automatic only on the qualified architecture. The shared C17/session gate
# retains native prefill,MTP,other shapes and batched callers.
set_property(SOURCE
  "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
  "${LIE_ROOT}/kernels/hip/qwen_flash/vector.hip"
  TARGET_DIRECTORY gufo_qwen38_flash_next APPEND PROPERTY COMPILE_DEFINITIONS
  "LIE_QWEN_Q8_K_COOPERATIVE_ENABLED=$<STREQUAL:${LIE_HIP_ARCHITECTURE},gfx1151>")
# Internal matched-build diagnostic: retain the native HC dispatch while
# compiling the same device variants. This is not a user-facing runtime switch.
foreach(file IN LISTS LIE_QWEN_VENDOR_SOURCES)
  target_sources(gufo_qwen38_flash_next PRIVATE "${LIE_ROOT}/${file}")
endforeach()
foreach(file IN LISTS LIE_QWEN_WAVE64_NUMERICAL_SOURCES)
  set_source_files_properties("${LIE_ROOT}/${file}" TARGET_DIRECTORY gufo_qwen38_flash_next
    PROPERTIES COMPILE_OPTIONS "-mwavefrontsize64")
endforeach()
if(LIE_DIRECTIONAL_STEERING)
  target_sources(gufo_qwen38_flash_next PRIVATE "${LIE_ROOT}/adapters/hip/steering.hip")
  # Preserve float reduction/update arithmetic even though the inherited
  # provider uses fast-math for other numerical kernels.
  set_source_files_properties("${LIE_ROOT}/adapters/hip/steering.hip" PROPERTIES
    LANGUAGE HIP COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
endif()

# R644 operator, R646 short and R647 complete-context qualification share the
# same lossless numerical bodies. Normal bench/server use one C17 model owner.
include("${LIE_ROOT}/cmake/qwen-hc-up-panel-delivery.cmake")
lie_qwen_hc_up_panel_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")

option(LIE_QWEN_HC_DOWN_TILE12_MODEL_SCREEN
  "Build the private AR C1 HC-down tile12 comparison" OFF)
# The composed source is the authority for internal executor ABI changes.
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
  hc_down_tile12_binding REGEX "bool LiePrepareHcDownTile12\\(")
if(LIE_QWEN_HC_DOWN_TILE12_MODEL_SCREEN AND NOT hc_down_tile12_binding)
  message(FATAL_ERROR "HC-down tile12 comparison requires its composed provider")
endif()
if(hc_down_tile12_binding)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "HC-down tile12 binding requires the optimized gfx1151 provider")
  endif()
  target_compile_definitions(gufo_qwen38_flash_next PUBLIC
    LIE_QWEN_HC_DOWN_TILE12_ENABLED=1
    "LIE_QWEN_HC_DOWN_TILE12_MODEL_SCREEN=$<BOOL:${LIE_QWEN_HC_DOWN_TILE12_MODEL_SCREEN}>")
  set(hc_down_tile12 "${LIE_ROOT}/kernels/hip/qwen_flash/hc_down_tile12.hip")
  target_sources(gufo_qwen38_flash_next PRIVATE "${hc_down_tile12}")
  set_source_files_properties("${hc_down_tile12}" TARGET_DIRECTORY gufo_qwen38_flash_next PROPERTIES LANGUAGE HIP)
endif()

option(LIE_QWEN_HC_UP_TILE12_MODEL_SCREEN
  "Build the private AR C1 HC-up tile12 comparison" OFF)
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/device_model.hpp"
  hc_up_tile12_binding REGEX "bool LiePrepareHcUpTile12\\(")
if(LIE_QWEN_HC_UP_TILE12_MODEL_SCREEN AND NOT hc_up_tile12_binding)
  message(FATAL_ERROR "HC-up tile12 comparison requires its composed gfx1151 provider")
endif()
if(hc_up_tile12_binding)
  if(NOT hc_down_tile12_binding)
    message(FATAL_ERROR "HC-up tile12 requires the shared gfx1151 mirror binding")
  endif()
  target_compile_definitions(gufo_qwen38_flash_next PUBLIC
    LIE_QWEN_HC_UP_TILE12_ENABLED=1
    "LIE_QWEN_HC_UP_TILE12_MODEL_SCREEN=$<BOOL:${LIE_QWEN_HC_UP_TILE12_MODEL_SCREEN}>")
  set(hc_up_tile12 "${LIE_ROOT}/kernels/hip/qwen_flash/hc_up_tile12.hip")
  target_sources(gufo_qwen38_flash_next PRIVATE "${hc_up_tile12}")
  set_source_files_properties("${hc_up_tile12}" TARGET_DIRECTORY gufo_qwen38_flash_next PROPERTIES LANGUAGE HIP)
endif()

option(LIE_QWEN_C1_F16_STACK_SCREEN "Build the private AR C1 F16 stack comparison" OFF)
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
  c1_f16_stack_binding REGEX "bool lie_c1_f16_stack")
if(LIE_QWEN_C1_F16_STACK_SCREEN AND NOT c1_f16_stack_binding)
  message(FATAL_ERROR "AR C1 F16 stack comparison requires its composed gfx1151 provider")
endif()
if(c1_f16_stack_binding)
  if(NOT LIE_QWEN_Q2_OPTIMIZED OR NOT LIE_HIP_ARCHITECTURE STREQUAL "gfx1151")
    message(FATAL_ERROR "AR C1 F16 stack binding requires the optimized gfx1151 provider")
  endif()
  target_compile_definitions(gufo_qwen38_flash_next PUBLIC
    LIE_QWEN_C1_F16_STACK_ENABLED=1
    "LIE_QWEN_C1_F16_STACK_SCREEN=$<BOOL:${LIE_QWEN_C1_F16_STACK_SCREEN}>")
endif()

option(LIE_QWEN_C1_FUSED_ROUTER "Enable exact fused F16 router selection on gfx1151" OFF)
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/engine.hpp"
  fused_router_binding REGEX "^#define LIE_GUFO_FUSED_ROUTER_C1 1$")
if(LIE_QWEN_C1_FUSED_ROUTER)
  if(NOT fused_router_binding OR NOT c1_f16_stack_binding)
    message(FATAL_ERROR "Exact fused F16 router requires its composed gfx1151 provider")
  endif()
  set(fused_router "${LIE_ROOT}/kernels/hip/qwen_flash/router_fused.hip")
  target_sources(gufo_qwen38_flash_next PRIVATE "${fused_router}")
  set_source_files_properties("${fused_router}" TARGET_DIRECTORY gufo_qwen38_flash_next
    PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only")
elseif(fused_router_binding)
  message(FATAL_ERROR "Composed fused router requires LIE_QWEN_C1_FUSED_ROUTER")
endif()

option(LIE_QWEN_C1_MOE_Q8_REUSE "Share exact Q8_1 MoE activations on gfx1151" OFF)
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/engine.hpp"
  moe_q8_reuse_binding REGEX "^#define LIE_GUFO_MOE_Q8_REUSE_C1 1$")
if(LIE_QWEN_C1_MOE_Q8_REUSE)
  if(NOT moe_q8_reuse_binding OR NOT c1_f16_stack_binding)
    message(FATAL_ERROR "Exact Q8_1 MoE reuse requires its composed gfx1151 provider")
  endif()
elseif(moe_q8_reuse_binding)
  message(FATAL_ERROR "Composed Q8_1 MoE reuse requires LIE_QWEN_C1_MOE_Q8_REUSE")
endif()

option(LIE_QWEN_C1_GREEDY_VOCABULARY "Enable exact greedy Q8 vocabulary selection on gfx1151" OFF)
file(STRINGS "${GUFO_SOURCE}/src/models/qwen38_flash_next/engine.hpp"
  greedy_vocabulary_binding REGEX "^#define LIE_GUFO_GREEDY_VOCABULARY 1$")
if(LIE_QWEN_C1_GREEDY_VOCABULARY)
  if(NOT greedy_vocabulary_binding OR NOT hc_down_tile12_binding OR NOT LIE_C17_SAMPLING)
    message(FATAL_ERROR "Exact greedy vocabulary requires its composed gfx1151 provider")
  endif()
  set(greedy_vocabulary "${LIE_ROOT}/kernels/hip/qwen_flash/greedy_vocabulary.hip")
  target_sources(gufo_qwen38_flash_next PRIVATE "${greedy_vocabulary}")
  set_source_files_properties("${greedy_vocabulary}" TARGET_DIRECTORY gufo_qwen38_flash_next
    PROPERTIES LANGUAGE HIP COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only")
elseif(greedy_vocabulary_binding)
  message(FATAL_ERROR "Composed greedy vocabulary requires LIE_QWEN_C1_GREEDY_VOCABULARY")
endif()

# This screen imports the exact qualified leaf and the current normal owner;
# it does not disable unrelated automatic SSM/HC defaults in the parent.
option(LIE_QWEN_OUTPUT_COMPLETE_TILE_MODEL_SCREEN
  "Build the internal qualified complete-tile output model comparison" OFF)
include("${LIE_ROOT}/cmake/qwen-output-complete-tile-model.cmake")
lie_qwen_output_complete_tile_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")

# Same shared C17 SSM model entry for all clients; private qualified screen.
option(LIE_QWEN_SSM_GROUP8_MODEL_SCREEN
  "Build the internal qualified group8 SSM model comparison" OFF)
include("${LIE_ROOT}/cmake/qwen-ssm-group8-model.cmake")
lie_qwen_ssm_group8_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")
