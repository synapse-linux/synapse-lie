# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT DEFINED OUTPUT OR NOT DEFINED CXX)
  message(FATAL_ERROR "OUTPUT and CXX are required for the CPU selector fixture")
endif()
file(MAKE_DIRECTORY "${OUTPUT}")
file(READ "${REPOSITORY}/adapters/gufo-state/qwen-hc-down-fixed-surface-candidate-edits.json" recipe)
string(JSON selector GET "${recipe}" edits 0 new)
set(prologue [=[
#include <cstdlib>
#include "lie/kernel_plan.h"
#include "lie/hip_qwen_matrix.h"
static int native_calls=0,fixed_calls=0;
static bool successful=true;
extern "C" bool lie_hip_qwen_hc_down_silu_half(
    const lie_qwen_hc_down_chain_bindings*,void*) {
  ++native_calls;return successful;
}
extern "C" bool lie_hip_qwen_hc_down_fixed_surface(
    const lie_qwen_hc_down_chain_bindings*,void*) {
  ++fixed_calls;return successful;
}
static bool invoke() {
  const lie_qwen_hc_down_chain_bindings binding{};
  void* stream_=nullptr;
]=])
set(epilogue [=[
    return false;
  }
  return true;
}
int main(int argc,char**argv) {
  if(argc!=3)return 7;
  const bool want_fixed=argv[1][0]=='1';successful=argv[2][0]=='1';
  const bool result=invoke();
  return result==successful&&fixed_calls==int(want_fixed)&&
      native_calls==int(!want_fixed)?0:1;
}
]=])
file(WRITE "${OUTPUT}/selection.cpp" "// SPDX-License-Identifier: MIT\n${prologue}${selector}\n${epilogue}")
set(asan_options "detect_leaks=1:halt_on_error=1")
if(NOT "$ENV{ASAN_OPTIONS}" STREQUAL "")
  string(APPEND asan_options ":$ENV{ASAN_OPTIONS}:halt_on_error=1")
endif()
set(cases 0)
foreach(mode IN ITEMS normal diagnostic native)
  set(enabled 0)
  set(diagnostic 0)
  if(mode STREQUAL "normal")
    set(enabled 1)
  elseif(mode STREQUAL "diagnostic")
    set(diagnostic 1)
  endif()
  foreach(sanitized IN ITEMS OFF ON)
    set(flags "")
    if(sanitized)
      set(flags -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
    endif()
    set(binary "${OUTPUT}/${mode}-${sanitized}")
    execute_process(COMMAND "${CXX}" -std=c++20 -O2 -g -Wall -Wextra -Werror
      "-I${REPOSITORY}/include" -DLIE_QWEN_HC_DOWN_CHAIN_ENABLED=1
      "-DLIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED=${enabled}"
      "-DLIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC=${diagnostic}"
      "-DLIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC=${diagnostic}"
      ${flags} "${OUTPUT}/selection.cpp" -o "${binary}"
      RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE error)
    if(NOT code EQUAL 0)
      message(FATAL_ERROR "HC selector compilation failed: ${error}")
    endif()
    # Independent witness: diagnostic must contain the actual environment key;
    # normal/native must compile that branch out, regardless of expected values.
    file(STRINGS "${binary}" diagnostic_key REGEX "LIE_DIAG_HC_DOWN_FIXED_SURFACE")
    if((mode STREQUAL "diagnostic" AND diagnostic_key STREQUAL "") OR
       (NOT mode STREQUAL "diagnostic" AND NOT diagnostic_key STREQUAL ""))
      message(FATAL_ERROR "Wrong compiled diagnostic branch for ${mode}")
    endif()
    foreach(value IN ITEMS absent 0 1 01 invalid)
      set(override "--unset=LIE_DIAG_HC_DOWN_FIXED_SURFACE")
      if(NOT value STREQUAL "absent")
        set(override "LIE_DIAG_HC_DOWN_FIXED_SURFACE=${value}")
      endif()
      set(want 0)
      if(mode STREQUAL "normal" OR (mode STREQUAL "diagnostic" AND value STREQUAL "1"))
        set(want 1)
      endif()
      foreach(success IN ITEMS 0 1)
        execute_process(COMMAND "${CMAKE_COMMAND}" -E env "${override}"
          "ASAN_OPTIONS=${asan_options}"
          "UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1"
          "${binary}" "${want}" "${success}"
          RESULT_VARIABLE code OUTPUT_VARIABLE output ERROR_VARIABLE error)
        if(NOT code EQUAL 0)
          message(FATAL_ERROR "HC selector ${mode}/${sanitized}/${value}/${success} failed: ${error}")
        endif()
        math(EXPR cases "${cases}+1")
      endforeach()
    endforeach()
  endforeach()
endforeach()
if(NOT cases EQUAL 60)
  message(FATAL_ERROR "Incomplete HC selector coverage")
endif()
message(STATUS "HC fixed selector: 60 normal/diagnostic/native cases and failure forwarding, C++20/ASan/UBSan; CPU ONLY, NOT-INFERENCE")
