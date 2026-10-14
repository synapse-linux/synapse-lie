# SPDX-License-Identifier: MIT
# Target checks only: never initialize a GPU or run a target executable.
set(LIE_TARGET_PLATFORM "portable" CACHE STRING "Build profile: portable or dgx-spark (preparation only)")
set_property(CACHE LIE_TARGET_PLATFORM PROPERTY STRINGS portable dgx-spark)
if(NOT LIE_TARGET_PLATFORM MATCHES "^(portable|dgx-spark)$")
  message(FATAL_ERROR "Unknown LIE_TARGET_PLATFORM; expected portable or dgx-spark")
endif()

include(CheckCSourceCompiles)
if(LIE_TARGET_PLATFORM STREQUAL "dgx-spark")
  if(LIE_GUFO_RUNTIME OR LIE_GUFO_HEADER_CHECK)
    message(FATAL_ERROR "DGX Spark cannot use the pinned gfx1151 Gufo HIP provider; select the native CUDA profile instead")
  endif()
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$" OR
     NOT CMAKE_SIZEOF_VOID_P EQUAL 8 OR
     NOT CMAKE_C_BYTE_ORDER STREQUAL "LITTLE_ENDIAN")
    message(FATAL_ERROR "The dgx-spark profile requires a Linux AArch64 little-endian 64-bit target; use portable for host fixtures")
  endif()
  # A toolchain file's processor label alone does not prove an ARM compiler.
  unset(LIE_COMPILER_IS_AARCH64_LINUX CACHE)
  check_c_source_compiles("
#if !defined(__aarch64__) || !defined(__linux__)
#error Expected an AArch64 Linux compiler
#endif
#include <stdint.h>
_Static_assert(sizeof(void *) == 8, \"64-bit pointers required\");
_Static_assert(sizeof(long) == 8, \"LP64 required\");
int main(void) { return 0; }
" LIE_COMPILER_IS_AARCH64_LINUX)
  if(NOT LIE_COMPILER_IS_AARCH64_LINUX)
    message(FATAL_ERROR "The selected compiler does not target AArch64 Linux LP64")
  endif()
  if(LIE_CUDA_KERNELS)
    message(STATUS "DGX Spark target selected: native CUDA executor (SM 12.1), headless profile")
  else()
    message(STATUS "DGX Spark C17 headless profile; enable LIE_CUDA_KERNELS for the CUDA executor")
  endif()
endif()

if(LIE_GUFO_RUNTIME)
  # Fail before dependency/archive discovery instead of mixing host archives.
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    message(FATAL_ERROR "The pinned Gufo HIP runtime requires Linux x86-64/gfx1151; it is not an ARM64/CUDA provider")
  endif()
  unset(LIE_COMPILER_IS_X86_64_LINUX CACHE)
  check_c_source_compiles("
#if !defined(__x86_64__) || !defined(__linux__)
#error Expected an x86-64 Linux compiler
#endif
int main(void) { return 0; }
" LIE_COMPILER_IS_X86_64_LINUX)
  if(NOT LIE_COMPILER_IS_X86_64_LINUX)
    message(FATAL_ERROR "The selected compiler does not target the pinned x86-64 Linux provider")
  endif()
endif()
