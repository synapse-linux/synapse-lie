# SPDX-License-Identifier: MIT
# Shared, private qualifier link contract. Numerical objects are never rebuilt.
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "IQ2 mixed qualification requires gfx1151")
endif()
enable_language(HIP)
function(lie_iq2_add_same_feature_qualifier target source variant_define)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  get_filename_component(root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../.." ABSOLUTE)
  foreach(role IN ITEMS ROUTED WIDE CANDIDATE)
    if(NOT IS_ABSOLUTE "${LIE_IQ2_${role}_OBJECT}" OR NOT EXISTS "${LIE_IQ2_${role}_OBJECT}")
      message(FATAL_ERROR "An audited ${role} numerical object is required")
    endif()
    file(SHA256 "${LIE_IQ2_${role}_OBJECT}" actual_sha)
    if(NOT actual_sha STREQUAL "${LIE_IQ2_${role}_OBJECT_SHA256}")
      message(FATAL_ERROR "The ${role} numerical object digest differs")
    endif()
    set_source_files_properties("${LIE_IQ2_${role}_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
  endforeach()
  foreach(role IN ITEMS NATIVE64 CONTROL CANDIDATE)
    if(NOT LIE_IQ2_${role}_SYMBOL MATCHES "^_Z[A-Za-z0-9_]+$")
      message(FATAL_ERROR "The exact audited ${role} symbol is required")
    endif()
  endforeach()
  if(NOT IS_ABSOLUTE "${LIE_REAL_ROUTE_HEADER}" OR NOT EXISTS "${LIE_REAL_ROUTE_HEADER}")
    message(FATAL_ERROR "The validated captured-route header is required")
  endif()
  configure_file("${LIE_REAL_ROUTE_HEADER}" iq2-real-route-data.h COPYONLY)
  find_package(ZLIB REQUIRED)
  find_library(LIE_HSA_RUNTIME NAMES hsa-runtime64 PATHS /opt/rocm/lib REQUIRED)
  add_executable(${target} "${source}"
    "${root}/tools/qualification/iq2-real-route-fixture.c"
    "${LIE_IQ2_ROUTED_OBJECT}" "${LIE_IQ2_WIDE_OBJECT}" "${LIE_IQ2_CANDIDATE_OBJECT}"
    "${root}/src/models/qwen_routed.c" "${root}/src/models/qwen_iq2_commit.c"
    "${root}/src/models/qwen_route.c")
  set_source_files_properties("${source}" PROPERTIES LANGUAGE HIP
    COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
  target_compile_definitions(${target} PRIVATE
    LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC=1 ${variant_define}=1
    LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS=128
    LIE_IQ2_FEATURE_NATIVE64_SYMBOL="${LIE_IQ2_NATIVE64_SYMBOL}"
    LIE_REAL_WIDE_SYMBOL="${LIE_IQ2_CONTROL_SYMBOL}"
    LIE_IQ2_FEATURE_CANDIDATE_SYMBOL="${LIE_IQ2_CANDIDATE_SYMBOL}")
  target_include_directories(${target} PRIVATE
    "${root}/include" "${CMAKE_CURRENT_BINARY_DIR}" /opt/rocm/include)
  target_link_libraries(${target} PRIVATE ZLIB::ZLIB dl "${LIE_HSA_RUNTIME}")
  target_link_options(${target} PRIVATE -no-pie)
endfunction()
