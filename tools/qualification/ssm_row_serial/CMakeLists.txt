# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM row-fragment qualification requires gfx1151")
endif()
project(lie_ssm_row_serial LANGUAGES C CXX HIP)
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
  message(FATAL_ERROR "The audited native plus row-fragment diagnostic object is required")
endif()
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-ssm-row-serial-qualify ../ssm-wave16-gpu.cpp "${LIE_SSM_OBJECT}"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c"
  "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
  "${LIE_ROOT}/src/models/qwen_q8_planar.c")
set_source_files_properties(../ssm-wave16-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_compile_definitions(lie-ssm-row-serial-qualify PRIVATE LIE_QWEN_SSM_ROW_SERIAL_DIAGNOSTIC=1)
target_include_directories(lie-ssm-row-serial-qualify PRIVATE "${LIE_ROOT}/include")
target_link_libraries(lie-ssm-row-serial-qualify PRIVATE ZLIB::ZLIB)
target_link_options(lie-ssm-row-serial-qualify PRIVATE -no-pie)

include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME ssm_review_dispatch COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-reviewer-dispatch.py")
  add_test(NAME ssm_stage_reader_regression COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_LIST_DIR}/../test-ssm-stages.py")
  foreach(mode IN ITEMS normal sanitized)
    add_executable(ssm_binding_${mode} ../test-ssm-row-serial-binding.c
      "${LIE_ROOT}/src/models/qwen_f16_projection.c")
    target_include_directories(ssm_binding_${mode} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(ssm_binding_${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL "sanitized")
      target_compile_options(ssm_binding_${mode} PRIVATE
        -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(ssm_binding_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ssm_binding_${mode} COMMAND ssm_binding_${mode})
  endforeach()
endif()
