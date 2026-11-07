# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private Q8 weight hints require gfx1151")
endif()
project(lie_q8_weight_cache_hint LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT IS_ABSOLUTE "${LIE_Q8_HINT_SELECTED_CONTROL_IMAGE}" OR
   NOT EXISTS "${LIE_Q8_HINT_SELECTED_CONTROL_IMAGE}")
  message(FATAL_ERROR "The exact retained selected-CU image is required for extraction-neutrality")
endif()
file(SHA256 "${LIE_Q8_HINT_SELECTED_CONTROL_IMAGE}" selected_control_sha256)
if(NOT selected_control_sha256 STREQUAL
   "d7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c")
  message(FATAL_ERROR "Selected-CU reference image differs from the retained control")
endif()
find_program(LIE_Q8_HINT_READELF NAMES llvm-readelf HINTS /opt/rocm/llvm/bin REQUIRED)
find_program(LIE_Q8_HINT_OBJDUMP NAMES llvm-objdump HINTS /opt/rocm/llvm/bin REQUIRED)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/q8-weight-cache-hint-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/q8_k_cooperative_body.inc"
  "${LIE_ROOT}/kernels/hip/qwen_flash/vector.hip"
  "${CMAKE_CURRENT_BINARY_DIR}/generated" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Original Q8 body/materializer did not compose exactly")
endif()
# Object preparation only: no model registration, GPU client, or admission.
# The control retains the selected CU execution mode, not the old WGP mode.
foreach(role IN ITEMS control hint)
  set(source "${LIE_ROOT}/tools/qualification/q8-cu-mode-probe.hip")
  if(role STREQUAL "hint")
    set(source "${LIE_ROOT}/tools/qualification/q8-weight-cache-hint-probe.hip")
  endif()
  add_library(q8_weight_${role}_numeric OBJECT "${source}")
  target_include_directories(q8_weight_${role}_numeric PRIVATE
    "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
  target_compile_options(q8_weight_${role}_numeric PRIVATE
    -O3 -g -ffast-math -fno-finite-math-only -include chrono -mcumode)
endforeach()
# Qualification uses a fresh build directory. The immutable machine-audit
# output prevents an incremental rebuild from silently replacing old evidence.
add_dependencies(q8_weight_hint_numeric q8_weight_control_numeric)
set(machine_audit "${CMAKE_CURRENT_BINARY_DIR}/machine-audit")
# Ninja creates parents of declared outputs before running the command. Keep
# its stamp outside the auditor's exclusively created evidence directory.
set(machine_audit_stamp "${CMAKE_CURRENT_BINARY_DIR}/q8-weight-hint-machine-audit.stamp")
add_custom_command(OUTPUT "${machine_audit_stamp}"
  COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/q8-weight-cache-hint-audit.py"
    --reference "${LIE_Q8_HINT_SELECTED_CONTROL_IMAGE}"
    --control-object $<TARGET_OBJECTS:q8_weight_control_numeric>
    --candidate-object $<TARGET_OBJECTS:q8_weight_hint_numeric>
    --readelf "${LIE_Q8_HINT_READELF}" --objdump "${LIE_Q8_HINT_OBJDUMP}"
    --output "${machine_audit}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${machine_audit_stamp}"
  DEPENDS q8_weight_control_numeric q8_weight_hint_numeric
    $<TARGET_OBJECTS:q8_weight_control_numeric> $<TARGET_OBJECTS:q8_weight_hint_numeric>
    "${LIE_Q8_HINT_SELECTED_CONTROL_IMAGE}"
    "${LIE_ROOT}/tools/qualification/q8-weight-cache-hint-audit.py"
    "${LIE_ROOT}/tools/qualification/amdgpu_function_isa.py"
    "${LIE_ROOT}/tools/qualification/amdgpu_metadata.py"
    "${LIE_ROOT}/tools/qualification/hip_codeobjects.py"
  COMMAND_EXPAND_LISTS VERBATIM)
add_custom_target(q8_weight_hint_machine_audit ALL DEPENDS "${machine_audit_stamp}")
include(CTest)
foreach(mode IN ITEMS normal sanitized)
  foreach(hint IN ITEMS 0 1)
    set(name "q8-weight-hint-loads-${hint}-${mode}")
    add_executable(${name}
      "${LIE_ROOT}/tools/qualification/test-q8-weight-cache-hint-loads.c"
      "${LIE_ROOT}/tools/qualification/q8-weight-cache-hint-host-adapter.c")
    target_compile_definitions(${name} PRIVATE LIE_Q8_WEIGHT_CACHE_HINT_ENABLED=${hint})
    target_compile_options(${name} PRIVATE -O3 -Wall -Wextra -Werror -Wpedantic)
    if(mode STREQUAL "sanitized")
      target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
      target_link_options(${name} PRIVATE -fsanitize=address,undefined)
    endif()
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES TIMEOUT 90 ENVIRONMENT
      "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1;ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
  endforeach()
  set(name "q8-weight-hint-entry-${mode}")
  add_executable(${name}
    "${LIE_ROOT}/tests/test_qwen_q8_compact_scale_binding.cpp"
    "${LIE_ROOT}/src/models/qwen_vector.c")
  target_include_directories(${name} PRIVATE
    "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification")
  target_compile_definitions(${name} PRIVATE
    LIE_Q8_SCALE_ENTRY=lie_qualify_q8_weight_cache_hint
    LIE_Q8_SCALE_KERNEL=mul_mat_vec_q8_k_weight_hint)
  target_compile_options(${name} PRIVATE -O3 -UNDEBUG -Wall -Wextra -Werror
    -include "${LIE_ROOT}/tools/qualification/q8-weight-cache-hint-probe.h")
  if(mode STREQUAL "sanitized")
    target_compile_options(${name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(${name} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES TIMEOUT 90 ENVIRONMENT
    "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1;ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
