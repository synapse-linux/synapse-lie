# SPDX-License-Identifier: MIT
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/qwen-isolated-build.cmake")
# R743/R745/R746 qualify the CU leaf; R861/R869/R870 qualify its weight hint.
# Original Q8 K2560/M16384 or13312, singleton ordinary AR only.
# Session/shape gates remain in the common C17 caller. No new user-facing option.
function(lie_qwen_q8_cu_mode_default output optimized architecture)
  set(enabled OFF)
  if(optimized AND architecture STREQUAL "gfx1151")
    set(enabled ON)
    lie_qwen_isolated_build(isolated ON)
    if(isolated)
      set(enabled OFF)
    endif()
  endif()
  set(${output} "${enabled}" PARENT_SCOPE)
endfunction()

function(lie_qwen_q8_cu_mode_bind_target target root)
  lie_qwen_q8_cu_mode_default(enabled "${LIE_QWEN_Q2_OPTIMIZED}" "${LIE_HIP_ARCHITECTURE}")
  set_property(SOURCE
    "${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q8_CU_MODE_ENABLED=$<BOOL:${enabled}>")
  # Always link the pure capability from this provider, even when CU is off.
  # Adapter and numerical caller query this same definition; neither guesses
  # from independently configured frontend flags.
  target_sources(${target} PRIVATE "${root}/src/models/qwen_q8_cu_policy.c")
  set_property(SOURCE "${root}/src/models/qwen_q8_cu_policy.c"
    TARGET_DIRECTORY ${target} APPEND PROPERTY INCLUDE_DIRECTORIES "${root}/include")
  set_property(SOURCE "${root}/src/models/qwen_q8_cu_policy.c"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_DEFINITIONS
    "LIE_QWEN_Q8_CU_MODE_ENABLED=$<BOOL:${enabled}>"
    "LIE_QWEN_Q8_WEIGHT_HINT_ENABLED=$<BOOL:${enabled}>")
  if(NOT enabled)
    return()
  endif()
  if(NOT ENGINE_ENABLE_HIP)
    message(FATAL_ERROR "Q8 CU-mode delivery requires HIP")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  find_program(LIE_Q8_CU_OBJCOPY NAMES objcopy llvm-objcopy REQUIRED)
  set(directory "${CMAKE_CURRENT_BINARY_DIR}/lie-q8-cu-mode")
  file(MAKE_DIRECTORY "${directory}")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B
    "${root}/tools/qualification/q8-weight-cache-hint-compose.py"
    "${root}/kernels/hip/qwen_flash/q8_k_cooperative_body.inc"
    "${root}/kernels/hip/qwen_flash/vector.hip" "${directory}"
    RESULT_VARIABLE composed)
  if(NOT composed EQUAL 0)
    message(FATAL_ERROR "The qualified Q8 CU-mode weight-hint materializer differs")
  endif()
  add_library(lie_qwen_q8_cu_numeric OBJECT "${root}/tools/qualification/q8-weight-cache-hint-probe.hip")
  set_target_properties(lie_qwen_q8_cu_numeric PROPERTIES HIP_STANDARD 20
    HIP_STANDARD_REQUIRED TRUE HIP_EXTENSIONS OFF HIP_ARCHITECTURES gfx1151)
  target_include_directories(lie_qwen_q8_cu_numeric PRIVATE "${root}/include" "${directory}")
  target_compile_options(lie_qwen_q8_cu_numeric PRIVATE
    -O3 -g -ffast-math -fno-finite-math-only -include chrono -mcumode)
  set(bound "${directory}/q8-cu-mode-bound.o")
  add_custom_command(OUTPUT "${bound}" COMMAND "${LIE_Q8_CU_OBJCOPY}"
    --redefine-sym "_ZN3lie8qwen_hip6vectorL28mul_mat_vec_q8_k_weight_hintEPKNS_11hip_formats10block_q8_0EPKNS2_10block_q8_1EPf=lie_qwen_q8_cu_mode_host_key"
    --globalize-symbol=lie_qwen_q8_cu_mode_host_key
    --redefine-sym "lie_qualify_q8_weight_cache_hint=lie_hip_qwen_q8_cu_mode_enqueue"
    "$<TARGET_OBJECTS:lie_qwen_q8_cu_numeric>" "${bound}"
    DEPENDS lie_qwen_q8_cu_numeric "$<TARGET_OBJECTS:lie_qwen_q8_cu_numeric>" VERBATIM)
  add_custom_target(lie_qwen_q8_cu_bound DEPENDS "${bound}")
  add_dependencies(${target} lie_qwen_q8_cu_bound)
  set_source_files_properties("${bound}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
  target_sources(${target} PRIVATE "${bound}" "${root}/src/models/qwen_q8_cu_submit.c"
    "${root}/kernels/hip/qwen_flash/q8_cu_residency.hip")
  add_library(lie_qwen_q8_cu_ssm_conv OBJECT "${root}/kernels/hip/qwen_flash/ssm_project_conv_c1.hip")
  set_target_properties(lie_qwen_q8_cu_ssm_conv PROPERTIES HIP_STANDARD 20
    HIP_STANDARD_REQUIRED TRUE HIP_EXTENSIONS OFF HIP_ARCHITECTURES gfx1151)
  target_include_directories(lie_qwen_q8_cu_ssm_conv PRIVATE "${root}/include" "${directory}"
    "${root}/tools/qualification" "${root}/kernels/hip/qwen_flash")
  target_compile_options(lie_qwen_q8_cu_ssm_conv PRIVATE
    -O3 -g -ffast-math -fno-finite-math-only -include chrono -mcumode)
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:lie_qwen_q8_cu_ssm_conv>)
  set_property(SOURCE "${root}/src/models/qwen_q8_cu_submit.c" TARGET_DIRECTORY ${target}
    APPEND PROPERTY INCLUDE_DIRECTORIES "${root}/tools/qualification")
  set_property(SOURCE "${root}/src/models/qwen_q8_cu_submit.c" TARGET_DIRECTORY ${target}
    APPEND PROPERTY COMPILE_DEFINITIONS LIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1)
  set_property(SOURCE "${root}/kernels/hip/qwen_flash/q8_cu_residency.hip"
    TARGET_DIRECTORY ${target} APPEND PROPERTY COMPILE_OPTIONS --offload-host-only)
endfunction()
