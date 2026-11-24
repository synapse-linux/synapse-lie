# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Private SSM weight-stream qualification requires gfx1151")
endif()
project(lie_ssm_weight_stream_component LANGUAGES C CXX HIP)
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
set(Q "${LIE_ROOT}/tools/qualification")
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
# Refuse a link based only on filenames or manually supplied symbol strings.
# The separately produced, pinned full-module intake must bind this object and
# every function; actual loaded-image and numerical checks remain later gates.
if(NOT IS_ABSOLUTE "${LIE_SSM_INTAKE_FILE}" OR NOT EXISTS "${LIE_SSM_INTAKE_FILE}")
  message(FATAL_ERROR "The exact full WGP/sentinel/cache-policy intake is required")
endif()
file(SHA256 "${LIE_SSM_INTAKE_FILE}" intake_digest)
if(NOT intake_digest STREQUAL LIE_SSM_INTAKE_SHA256)
  message(FATAL_ERROR "The full SSM intake receipt digest differs")
endif()
file(READ "${LIE_SSM_INTAKE_FILE}" intake)
foreach(key IN ITEMS passed extraction_sentinel_function_and_metadata_exact
    unchanged_boundary_function candidate_full_ABI_and_numerical_controls_exact)
  string(JSON kind TYPE "${intake}" ${key})
  string(JSON value GET "${intake}" ${key})
  if(NOT kind STREQUAL "BOOLEAN" OR NOT value)
    message(FATAL_ERROR "The full SSM intake did not establish ${key}")
  endif()
endforeach()
foreach(key IN ITEMS GPU_used numerical_GPU_qualified performance_measured normal_default_changed future_grant)
  string(JSON kind TYPE "${intake}" ${key})
  string(JSON value GET "${intake}" ${key})
  if(NOT kind STREQUAL "BOOLEAN" OR value)
    message(FATAL_ERROR "The static SSM intake makes an unexpected ${key} claim")
  endif()
endforeach()
string(JSON candidate_digest GET "${intake}" roles candidate object_sha256)
if(NOT candidate_digest STREQUAL LIE_SSM_OBJECT_SHA256)
  message(FATAL_ERROR "The linked SSM object differs from the full audited object")
endif()
set(symbol_roles NATIVE native projection CANDIDATE candidate projection
  BOUNDARY native boundary CANDIDATE_BOUNDARY candidate boundary)
while(symbol_roles)
  list(POP_FRONT symbol_roles role arm part)
  string(JSON symbol GET "${intake}" roles ${arm} kernels ${part} full_metadata .name)
  if(NOT symbol STREQUAL LIE_SSM_${role}_SYMBOL)
    message(FATAL_ERROR "The linked SSM ${role} symbol differs from the full audited function")
  endif()
endwhile()
foreach(arm IN ITEMS native candidate)
  string(JSON kind TYPE "${intake}" cache_policy aux ${arm})
  string(JSON aux GET "${intake}" cache_policy aux ${arm})
  if(NOT kind STREQUAL "NUMBER" OR
     (arm STREQUAL "native" AND NOT aux STREQUAL "0") OR
     (arm STREQUAL "candidate" AND NOT aux STREQUAL "2"))
    message(FATAL_ERROR "The audited SSM cache policy differs")
  endif()
endforeach()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND "${Python3_EXECUTABLE}" -B
  "${Q}/ssm-weight-stream-qualification-compose.py" "${CMAKE_CURRENT_BINARY_DIR}"
  RESULT_VARIABLE composed)
if(NOT composed EQUAL 0)
  message(FATAL_ERROR "Complete SSM output/graph/timing oracle anchors changed")
endif()
configure_file("${Q}/ssm_cu_mode_component/symbols.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/ssm-full-tokens-symbols.h" @ONLY)
find_package(ZLIB REQUIRED)
find_path(LIE_HSA_INCLUDE hsa/hsa.h PATHS /opt/rocm/include REQUIRED)
find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
set_source_files_properties("${LIE_SSM_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-ssm-weight-stream-qualify
  "${CMAKE_CURRENT_BINARY_DIR}/ssm-weight-stream-gpu.cpp"
  ../capture-loaded-main.cpp "${LIE_SSM_OBJECT}")
target_compile_definitions(lie-ssm-weight-stream-qualify PRIVATE
  LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC=1 LIE_SSM_WEIGHT_STREAM_COMPARISON=1)
target_include_directories(lie-ssm-weight-stream-qualify PRIVATE
  "${LIE_ROOT}/include" "${Q}" "${CMAKE_CURRENT_BINARY_DIR}" "${LIE_HSA_INCLUDE}")
target_link_libraries(lie-ssm-weight-stream-qualify PRIVATE
  -Wl,--start-group "${LIE_SSM_NATIVE_ARCHIVE}" "${LIE_SSM_MATRIX_ARCHIVE}"
  -Wl,--end-group ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
target_link_options(lie-ssm-weight-stream-qualify PRIVATE -no-pie -Wl,--wrap=main
  "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/qualification-link.map")
set_source_files_properties("${CMAKE_CURRENT_BINARY_DIR}/ssm-weight-stream-gpu.cpp"
  ../capture-loaded-main.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
enable_testing()
add_test(NAME ssm-weight-stream-qualification-controls COMMAND "${Python3_EXECUTABLE}" -B
  "${Q}/test-ssm-weight-stream-qualification.py")
add_test(NAME ssm-weight-stream-audit-controls COMMAND "${Python3_EXECUTABLE}" -B
  "${Q}/test-ssm-weight-stream-audit.py")
