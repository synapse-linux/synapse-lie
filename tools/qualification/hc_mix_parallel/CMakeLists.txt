# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC mix qualification requires gfx1151")
endif()
project(lie_hc_mix_parallel LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
if(NOT IS_ABSOLUTE "${LIE_HC_OBJECT}" OR NOT EXISTS "${LIE_HC_OBJECT}")
  message(FATAL_ERROR "Audited native and candidate numerical object required")
endif()
get_filename_component(OBJECT_DIR "${LIE_HC_OBJECT}" DIRECTORY)
set(objects "${LIE_HC_OBJECT}" "${OBJECT_DIR}/parent-activations.o"
  "${OBJECT_DIR}/parent-q8_stage.o")
set_source_files_properties(${objects} PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-hc-mix-parallel-qualify ../hc-mix-parallel-gpu.cpp ${objects}
  "${LIE_ROOT}/src/models/qwen_hc.c"
  "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../hc-mix-parallel-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_include_directories(lie-hc-mix-parallel-qualify PRIVATE "${LIE_ROOT}/include")
target_link_libraries(lie-hc-mix-parallel-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-hc-mix-parallel-qualify PRIVATE -no-pie)
if(LIE_HMP_STEADY_TIMING)
  target_compile_definitions(lie-hc-mix-parallel-qualify PRIVATE LIE_HMP_STEADY_TIMING=1)
endif()
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME hc_mix_review COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-mix-parallel-review.py")
foreach(mode IN ITEMS normal sanitized)
  add_executable(hc_mix_binding_${mode} ../test-hc-mix-parallel-binding.c)
  target_include_directories(hc_mix_binding_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(hc_mix_binding_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc_mix_binding_${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc_mix_binding_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc_mix_binding_${mode} COMMAND hc_mix_binding_${mode})
endforeach()
