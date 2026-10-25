# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM wave partition qualification requires gfx1151")
endif()
project(lie_ssm_wave_partition LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
if(NOT DEFINED LIE_SSM_OBJECT OR NOT IS_ABSOLUTE "${LIE_SSM_OBJECT}" OR
   NOT EXISTS "${LIE_SSM_OBJECT}")
  message(FATAL_ERROR "The audited native plus wave-partition object is required")
endif()
foreach(role IN ITEMS NATIVE CANDIDATE)
  if(NOT LIE_SSM_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
    message(FATAL_ERROR "Exact audited ${role} function symbol is required")
  endif()
endforeach()
configure_file(symbols.h.in ssm-wave-partition-symbols.h @ONLY)
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-ssm-wave-partition-qualify ../ssm-wave16-gpu.cpp
  "${LIE_SSM_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_stage.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../ssm-wave16-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_compile_definitions(lie-ssm-wave-partition-qualify PRIVATE
  LIE_QWEN_SSM_WAVE_PARTITION_DIAGNOSTIC=1)
target_include_directories(lie-ssm-wave-partition-qualify PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(lie-ssm-wave-partition-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-ssm-wave-partition-qualify PRIVATE -no-pie)
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME ssm_review_dispatch COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-reviewer-dispatch.py")
  add_test(NAME ssm_stage_reader_regression COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-stages.py")
  foreach(probe IN ITEMS register-a row-serial token-reuse wave-partition)
    string(REPLACE "-" "_" tag "${probe}")
    foreach(mode IN ITEMS normal sanitized)
      add_executable(ssm_${tag}_binding_${mode}
        ../test-ssm-${probe}-binding.c
        "${LIE_ROOT}/src/models/qwen_f16_projection.c")
      target_include_directories(ssm_${tag}_binding_${mode} PRIVATE "${LIE_ROOT}/include")
      target_compile_options(ssm_${tag}_binding_${mode} PRIVATE
        -UNDEBUG -Wall -Wextra -Werror)
      if(mode STREQUAL "sanitized")
        target_compile_options(ssm_${tag}_binding_${mode} PRIVATE
          -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
        target_link_options(ssm_${tag}_binding_${mode} PRIVATE
          -fsanitize=address,undefined -no-pie)
      endif()
      add_test(NAME ssm_${tag}_binding_${mode} COMMAND ssm_${tag}_binding_${mode})
    endforeach()
  endforeach()
endif()
