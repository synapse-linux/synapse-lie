# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
file(READ "${REPOSITORY}/cmake/gufo-runtime/CMakeLists.txt" runtime)
string(FIND "${runtime}" "# Qualified R481 attention caller in normal gfx1151 builds." start)
string(FIND "${runtime}" "set_source_files_properties(\"\${LIE_ROOT}/kernels/hip/qwen_flash/small.hip\"" finish)
if(start LESS 0 OR finish LESS start)
  message(FATAL_ERROR "Missing production attention build block")
endif()
math(EXPR length "${finish}-${start}")
string(SUBSTRING "${runtime}" ${start} ${length} block)
file(MAKE_DIRECTORY "${OUTPUT}/source")
file(WRITE "${OUTPUT}/source/CMakeLists.txt" "# SPDX-License-Identifier: MIT\ncmake_minimum_required(VERSION 3.21)\nproject(attention_recipe_fixture LANGUAGES NONE)\nset(LIE_ROOT \"${REPOSITORY}\")\nset(GUFO_SOURCE \"\${CMAKE_CURRENT_BINARY_DIR}/stub\")\nset(LIE_QWEN_NUMERICAL_SOURCES kernels/hip/qwen_flash/f16_projection.hip kernels/hip/qwen_flash/small.hip)\nadd_custom_target(gufo_qwen38_flash_next)\n# The fixture has no compiler. Product include directories are irrelevant here.\nfunction(target_include_directories target)\n  if(NOT target STREQUAL \"gufo_qwen38_flash_next\")\n    message(FATAL_ERROR \"Unexpected fixture target\")\n  endif()\nendfunction()\n${block}\nget_source_file_property(defs \"\${GUFO_SOURCE}/src/models/qwen38_flash_next/kernels/rocm/executor.cpp\" TARGET_DIRECTORY gufo_qwen38_flash_next COMPILE_DEFINITIONS)\nif(NOT defs)\n set(defs \"\")\nendif()\nfile(GENERATE OUTPUT \"\${CMAKE_CURRENT_BINARY_DIR}/definitions.txt\" CONTENT \"$<TARGET_GENEX_EVAL:gufo_qwen38_flash_next,\${defs}>\")\nget_target_property(sources gufo_qwen38_flash_next SOURCES)\nfile(WRITE \"\${CMAKE_CURRENT_BINARY_DIR}/sources.txt\" \"\${sources}\")\n")
foreach(mode normal f32 diagnostic other-target format-only bad-target bad-format bad-hc bad-half bad-q2fixed bad-q2live)
  set(architecture gfx1151)
  set(optimized ON)
  set(private_comparison OFF)
  set(f32 OFF)
  set(hc OFF)
  set(half OFF)
  set(q2fixed OFF)
  set(q2live OFF)
  if(mode STREQUAL "f32")
    set(f32 ON)
  endif()
  if(mode MATCHES "target$")
    set(architecture gfx1150)
  elseif(mode MATCHES format)
    set(optimized OFF)
  elseif(mode STREQUAL "bad-hc")
    set(hc ON)
  elseif(mode STREQUAL "bad-half")
    set(half ON)
  elseif(mode STREQUAL "bad-q2fixed")
    set(q2fixed ON)
  elseif(mode STREQUAL "bad-q2live")
    set(q2live ON)
  endif()
  if(mode STREQUAL "diagnostic" OR mode MATCHES "^bad-")
    set(private_comparison ON)
  endif()
  set(build "${OUTPUT}/${mode}")
  execute_process(COMMAND "${CMAKE_COMMAND}" -S "${OUTPUT}/source" -B "${build}"
    "-DLIE_HIP_ARCHITECTURE=${architecture}" "-DLIE_QWEN_Q2_OPTIMIZED=${optimized}"
    "-DLIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC=${private_comparison}"
    "-DLIE_QWEN_F32_PREFILL_ATTENTION=${f32}"
    "-DLIE_QWEN_HC_DOWN_FIXED_SURFACE_MODEL_DIAGNOSTIC=${hc}"
    "-DLIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC=${half}"
    "-DLIE_QWEN_Q2_FIXED_SURFACE_DIAGNOSTIC=${q2fixed}"
    "-DLIE_QWEN_Q2_LIVE_ACT_DIAGNOSTIC=${q2live}"
    RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE error)
  if(mode MATCHES "^bad-")
    if(NOT result EQUAL 1 OR NOT error MATCHES "Attention fixed-entry comparison requires isolated optimized gfx1151")
      message(FATAL_ERROR "Production attention build refusal failed for ${mode}: ${error}")
    endif()
  else()
    if(NOT result EQUAL 0)
      message(FATAL_ERROR "Attention production block configure failed for ${mode}: ${error}")
    endif()
    file(READ "${build}/definitions.txt" defs)
    file(READ "${build}/sources.txt" sources)
    if(mode STREQUAL "diagnostic")
      if(NOT defs MATCHES "LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=0" OR
         NOT defs MATCHES "LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC=1" OR
         defs MATCHES "LIE_QWEN_COMPACT_FINAL_NATIVE" OR
         NOT sources MATCHES attention_fixed_surface.hip OR sources MATCHES f16_projection.hip)
        message(FATAL_ERROR "Private attention TU missing or native exports duplicated")
      endif()
    elseif(mode STREQUAL "normal" OR mode STREQUAL "f32")
      if(NOT defs MATCHES "LIE_QWEN_ATTENTION_FIXED_SURFACE_ENABLED=1" OR
         NOT defs MATCHES "LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC=0" OR
         NOT sources MATCHES attention_fixed_surface.hip OR sources MATCHES f16_projection.hip)
        message(FATAL_ERROR "Normal attention kernel/compile selector missing")
      endif()
      if((mode STREQUAL "normal" AND NOT defs MATCHES "LIE_QWEN_COMPACT_FINAL_NATIVE=1") OR
         (mode STREQUAL "f32" AND defs MATCHES "LIE_QWEN_COMPACT_FINAL_NATIVE"))
        message(FATAL_ERROR "Compact Q4 final layer must follow the WMMA build policy")
      endif()
    elseif(defs MATCHES "LIE_QWEN_(ATTENTION_FIXED_SURFACE|COMPACT_FINAL_NATIVE)" OR
           sources MATCHES attention_fixed_surface.hip OR
           NOT sources MATCHES f16_projection.hip)
      message(FATAL_ERROR "Normal/fallback build acquired private attention: ${mode}")
    endif()
  endif()
endforeach()
message(STATUS "Actual attention CMake block: four selection/fallback modes and six scope refusals; no HIP compile or inference")
