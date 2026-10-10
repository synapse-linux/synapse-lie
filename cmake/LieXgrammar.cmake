# SPDX-License-Identifier: MIT
# Source-identical original C++ library only. Upstream cmake/config.cmake sets
# Python bindings ON as a normal variable; a cache OFF does not override it.
# Keep frozen vendor bytes unchanged and select the original non-FFI source
# set explicitly, without fetching/building optional TVM/python/gtest/trace.
set(LIE_XGRAMMAR_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/xgrammar-97787376fa")
file(GLOB_RECURSE lie_xgrammar_sources CONFIGURE_DEPENDS "${LIE_XGRAMMAR_SOURCE}/cpp/*.cc")
list(FILTER lie_xgrammar_sources EXCLUDE REGEX "/cpp/tvm_ffi/.*\\.cc$")
add_library(xgrammar STATIC ${lie_xgrammar_sources})
set_target_properties(xgrammar PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES POSITION_INDEPENDENT_CODE ON)
target_include_directories(xgrammar PUBLIC "${LIE_XGRAMMAR_SOURCE}/include")
target_include_directories(xgrammar SYSTEM PUBLIC "${LIE_XGRAMMAR_SOURCE}/3rdparty/picojson" "${LIE_XGRAMMAR_SOURCE}/3rdparty/dlpack/include")
target_compile_definitions(xgrammar PUBLIC XGRAMMAR_ENABLE_CPPTRACE=0 XGRAMMAR_ENABLE_INTERNAL_CHECK=0)
target_compile_options(xgrammar PRIVATE -Wall -Wextra -Werror -Wno-pedantic -Wno-unused-parameter -Woverloaded-virtual
  $<$<NOT:$<CONFIG:Debug>>:-O3>)
# Preserve upstream GNU/Clang non-Debug LTO selection. SDK/target compiler
# qualification remains a later gate; source import is not binary acceptance.
if(NOT CMAKE_SYSTEM_PROCESSOR STREQUAL "riscv64")
  target_compile_options(xgrammar PRIVATE $<$<NOT:$<CONFIG:Debug>>:-flto=auto>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(xgrammar PRIVATE -Wno-error=free-nonheap-object)
endif()
