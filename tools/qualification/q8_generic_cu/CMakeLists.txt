# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Generic Q8 CU preparation requires gfx1151")
endif()
project(lie_q8_generic_cu LANGUAGES C CXX HIP)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
if(NOT IS_ABSOLUTE "${LIE_Q8_NATIVE_CUSTODY}" OR NOT EXISTS "${LIE_Q8_NATIVE_CUSTODY}")
  message(FATAL_ERROR "The qualified original native compile-custody record is required")
endif()
file(SHA256 "${LIE_Q8_NATIVE_CUSTODY}" native_custody_sha)
if(NOT native_custody_sha STREQUAL LIE_Q8_NATIVE_CUSTODY_SHA256)
  message(FATAL_ERROR "Original native compile-custody record digest differs")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/q8-generic-cu-compose.py"
  "${LIE_ROOT}/kernels/hip/qwen_flash/vector.hip"
  "${LIE_ROOT}/kernels/hip/qwen_flash/q8_vector_body.inc"
  "${CMAKE_CURRENT_BINARY_DIR}" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Canonical generic Q8 source changed")
endif()
add_library(q8_generic_cu OBJECT ../q8-generic-cu-probe.hip)
add_library(q8_generic_wgp OBJECT ../q8-generic-cu-probe.hip)
set(flag_gate "${CMAKE_CURRENT_BINARY_DIR}/generic-cu-compile-contract.json")
add_custom_command(OUTPUT "${flag_gate}"
  COMMAND "${Python3_EXECUTABLE}" -B "${LIE_ROOT}/tools/qualification/check-q8-generic-cu-compile.py"
    --compile-db "${CMAKE_CURRENT_BINARY_DIR}/compile_commands.json"
    --native-custody "${LIE_Q8_NATIVE_CUSTODY}" --native-sha256 "${LIE_Q8_NATIVE_CUSTODY_SHA256}"
    --root "${LIE_ROOT}" --build "${CMAKE_CURRENT_BINARY_DIR}" --output "${flag_gate}"
  DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/compile_commands.json" "${LIE_Q8_NATIVE_CUSTODY}"
    "${LIE_ROOT}/tools/qualification/check-q8-generic-cu-compile.py"
  VERBATIM)
set_source_files_properties(../q8-generic-cu-probe.hip PROPERTIES OBJECT_DEPENDS "${flag_gate}")
include("${CMAKE_CURRENT_LIST_DIR}/../q8-generic-cu-native-options.cmake")
foreach(target q8_generic_cu q8_generic_wgp)
  target_include_directories(${target} PRIVATE "${LIE_ROOT}/include"
    "${LIE_ROOT}/kernels/hip/qwen_flash" "${CMAKE_CURRENT_BINARY_DIR}")
  target_compile_definitions(${target} PRIVATE ${LIE_GENERIC_Q8_NATIVE_DEFINITIONS})
  target_compile_options(${target} PRIVATE ${LIE_GENERIC_Q8_NATIVE_OPTIONS} -Wall -Wextra -Werror)
endforeach()
target_compile_options(q8_generic_cu PRIVATE -mcumode)
target_compile_options(q8_generic_wgp PRIVATE -mno-cumode)
target_compile_definitions(q8_generic_wgp PRIVATE LIE_GENERIC_Q8_EXPECT_CUMODE=0)
enable_testing()
add_test(NAME q8-generic-cu-build-driver COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-q8-generic-cu-build.py")
add_test(NAME amdgpu-function-descriptor-reader COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-amdgpu-function-isa.py")
add_test(NAME q8-generic-cu-image-contracts COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-q8-generic-cu-images.py")
add_test(NAME q8-generic-cu-native-custody COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-q8-native-vector-custody.py" "${LIE_Q8_NATIVE_CUSTODY}")
add_test(NAME q8-generic-cu-command-contracts COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-q8-generic-cu-compile.py" "${LIE_Q8_NATIVE_CUSTODY}")
add_test(NAME q8-generic-cu-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-q8-generic-cu-compose.py")
foreach(mode plain sanitized)
  add_library(q8_generic_cu_plan_${mode} STATIC
    "${LIE_ROOT}/src/models/qwen_vector.c" "${LIE_ROOT}/src/models/qwen_q8_planar.c")
  target_include_directories(q8_generic_cu_plan_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_generic_cu_plan_${mode} PRIVATE -Wall -Wextra -Werror)
  add_executable(q8_generic_cu_entry_${mode} ../test-q8-generic-cu-entry.cpp)
  target_include_directories(q8_generic_cu_entry_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_generic_cu_entry_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(q8_generic_cu_entry_${mode} PRIVATE q8_generic_cu_plan_${mode})
  if(mode STREQUAL "sanitized")
    foreach(target q8_generic_cu_plan_${mode} q8_generic_cu_entry_${mode})
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    endforeach()
    target_link_options(q8_generic_cu_entry_${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME q8-generic-cu-entry-${mode} COMMAND q8_generic_cu_entry_${mode})
  add_executable(q8_generic_cu_reference_${mode} ../test-q8-encoded-reference.c)
  target_include_directories(q8_generic_cu_reference_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_generic_cu_reference_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(q8_generic_cu_reference_${mode} PRIVATE q8_generic_cu_plan_${mode} m)
  if(mode STREQUAL "sanitized")
    target_compile_options(q8_generic_cu_reference_${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(q8_generic_cu_reference_${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME q8-generic-cu-reference-${mode} COMMAND q8_generic_cu_reference_${mode})
  add_executable(q8_generic_cu_data_${mode} ../test-q8-generic-operator-data.c)
  target_include_directories(q8_generic_cu_data_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8_generic_cu_data_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  target_link_libraries(q8_generic_cu_data_${mode} PRIVATE q8_generic_cu_plan_${mode} m)
  if(mode STREQUAL "sanitized")
    target_compile_options(q8_generic_cu_data_${mode} PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(q8_generic_cu_data_${mode} PRIVATE -fsanitize=address,undefined)
  endif()
  add_test(NAME q8-generic-cu-data-${mode} COMMAND q8_generic_cu_data_${mode})
endforeach()
