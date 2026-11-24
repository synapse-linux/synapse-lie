# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC Q8 view qualification requires gfx1151")
endif()
project(lie_hc_q8_norm_view LANGUAGES C CXX HIP)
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
add_executable(lie-hc-q8-norm-view-qualify ../hc-q8-norm-view-gpu.cpp ${objects}
  "${LIE_ROOT}/src/models/qwen_hc.c"
  "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../hc-q8-norm-view-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_include_directories(lie-hc-q8-norm-view-qualify PRIVATE "${LIE_ROOT}/include")
target_link_libraries(lie-hc-q8-norm-view-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-hc-q8-norm-view-qualify PRIVATE -no-pie)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME hc_q8_norm_view_review COMMAND "${Python3_EXECUTABLE}" -B
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-q8-norm-view-review.py")
foreach(mode IN ITEMS normal sanitized)
  add_executable(hc_q8_norm_view_binding_${mode} ../test-hc-q8-norm-view-binding.c
    "${LIE_ROOT}/src/models/qwen_stage.c" "${LIE_ROOT}/src/models/qwen_hc.c"
    "${LIE_ROOT}/src/models/qwen_token_ops.c")
  target_include_directories(hc_q8_norm_view_binding_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(hc_q8_norm_view_binding_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc_q8_norm_view_binding_${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc_q8_norm_view_binding_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc_q8_norm_view_binding_${mode} COMMAND hc_q8_norm_view_binding_${mode})
endforeach()
