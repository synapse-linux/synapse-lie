# SPDX-License-Identifier: MIT
# Evaluate only the provider's source-list declarations, with no HIP discovery,
# build, device access or model forward. Catch paths hidden from host fixtures.
file(READ "${SOURCE}/cmake/gufo-runtime/CMakeLists.txt" recipe)
string(FIND "${recipe}" "set(CORE\n" begin)
string(FIND "${recipe}" "add_library(gufo_core STATIC" end)
if(begin LESS 0 OR end LESS begin)
  message(FATAL_ERROR "Provider source-list section missing")
endif()
math(EXPR length "${end}-${begin}")
string(SUBSTRING "${recipe}" ${begin} ${length} declarations)
# This fixture validates source declarations only. The release plan's
# find_package(Threads) is a compiler/platform probe and is outside that
# contract, so leave it for the actual C/CXX provider build.
string(REGEX REPLACE "include\\(\"[^\"]*release-plan\\.cmake\"\\)" "" declarations "${declarations}")
string(REGEX REPLACE "include\\(\"[^\"]*weight-upload\\.cmake\"\\)" "" declarations "${declarations}")
file(MAKE_DIRECTORY "${OUTPUT}")
file(WRITE "${OUTPUT}/source-list.cmake" "${declarations}")
# Source properties are configure-time commands. Evaluate the declarations in
# a language-free project, so existing properties are accepted without probing
# a compiler or GPU and without weakening the source-path assertions.
file(WRITE "${OUTPUT}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.21)
project(lie_provider_source_paths LANGUAGES NONE)
# The source-list assertion deliberately avoids compiler discovery. The
# release-plan target only needs this interface dependency to be present.
add_library(Threads::Threads INTERFACE IMPORTED)
set(GUFO_SOURCE "${LIE_ROOT}/.deps/gufo-f783fedb")
set(OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}")
include("${OUTPUT}/source-list.cmake")
set(checked 0)
foreach(path IN LISTS CORE)
  # A default CPU checkout need not fetch the optional upstream provider.
  cmake_path(IS_PREFIX GUFO_SOURCE "${path}" NORMALIZE upstream)
  if(upstream AND NOT EXISTS "${GUFO_SOURCE}")
    continue()
  endif()
  if(NOT IS_ABSOLUTE "${path}" OR NOT EXISTS "${path}" OR IS_DIRECTORY "${path}")
    message(FATAL_ERROR "Provider source path missing: ${path}")
  endif()
  math(EXPR checked "${checked}+1")
endforeach()
message(STATUS "Validated ${checked} provider source paths; HOST-NO-GPU-BUILD")
]=])
execute_process(COMMAND "${CMAKE_COMMAND}" -S "${OUTPUT}" -B "${OUTPUT}/build"
  "-DLIE_ROOT=${SOURCE}" RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE errors)
if(NOT code EQUAL 0)
  message(FATAL_ERROR "Provider source-path configuration failed (${code}):\n${output}${errors}")
endif()
message(STATUS "${output}")
