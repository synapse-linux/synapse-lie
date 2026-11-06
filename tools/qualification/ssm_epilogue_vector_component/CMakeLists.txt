# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "SSM epilogue component qualification requires gfx1151")
endif()
project(lie_ssm_epilogue_vector_component LANGUAGES C CXX HIP)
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
foreach(role IN ITEMS OBJECT NATIVE_ARCHIVE MATRIX_ARCHIVE)
  if(NOT IS_ABSOLUTE "${LIE_SSM_${role}}" OR NOT EXISTS "${LIE_SSM_${role}}")
    message(FATAL_ERROR "The exact audited ${role} is required")
  endif()
  file(SHA256 "${LIE_SSM_${role}}" actual_digest)
  if(NOT actual_digest STREQUAL LIE_SSM_${role}_SHA256)
    message(FATAL_ERROR "The exact audited ${role} digest differs")
  endif()
endforeach()
foreach(role IN ITEMS NATIVE CANDIDATE BOUNDARY CANDIDATE_BOUNDARY)
  if(NOT LIE_SSM_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
    message(FATAL_ERROR "The exact audited ${role} symbol is required")
  endif()
endforeach()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/ssm-epilogue-vector-qualification-compose.py"
  "${CMAKE_CURRENT_BINARY_DIR}" RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "The complete SSM qualifier source anchors changed")
endif()
# Reuse the full four-symbol argument frame; only actual symbol values vary.
configure_file(../ssm_stage32_component/symbols.h.in
  "${CMAKE_CURRENT_BINARY_DIR}/ssm-full-tokens-symbols.h" @ONLY)
find_package(ZLIB REQUIRED)
find_path(LIE_HSA_INCLUDE hsa/hsa.h PATHS /opt/rocm/include REQUIRED)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-ssm-epilogue-vector-qualify
  "${CMAKE_CURRENT_BINARY_DIR}/ssm-epilogue-vector-gpu.cpp"
  ../capture-loaded-main.cpp "${LIE_SSM_OBJECT}")
target_compile_definitions(lie-ssm-epilogue-vector-qualify PRIVATE
  LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC=1 LIE_SSM_EPILOGUE_VECTOR_COMPARISON=1)
target_include_directories(lie-ssm-epilogue-vector-qualify PRIVATE
  "${LIE_ROOT}/include" "${CMAKE_CURRENT_LIST_DIR}/.."
  "${CMAKE_CURRENT_BINARY_DIR}" "${LIE_HSA_INCLUDE}")
target_link_libraries(lie-ssm-epilogue-vector-qualify PRIVATE
  -Wl,--start-group "${LIE_SSM_NATIVE_ARCHIVE}" "${LIE_SSM_MATRIX_ARCHIVE}"
  -Wl,--end-group ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(lie-ssm-epilogue-vector-qualify PRIVATE -no-pie -Wl,--wrap=main
  "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/qualification-link.map")
set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/ssm-epilogue-vector-gpu.cpp"
  ../capture-loaded-main.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
enable_testing()
add_test(NAME ssm-epilogue-vector-qualification-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-ssm-epilogue-vector-qualification.py")
add_test(NAME ssm-epilogue-vector-audit-controls COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-ssm-epilogue-vector-audit.py")
