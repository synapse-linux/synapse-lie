# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_half_only_model_host LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS model consumer original)
    if(kind STREQUAL "model")
      set(source "${CMAKE_CURRENT_LIST_DIR}/../test-hc-half-only-model.c")
    elseif(kind STREQUAL "consumer")
      set(source "${CMAKE_CURRENT_LIST_DIR}/../test-hc-down-half-only.c")
    else()
      set(source "${LIE_ROOT}/tests/test_qwen_hc.c")
    endif()
    set(target hc_half_model_${kind}_${mode})
    add_executable(${target} "${source}" "${LIE_ROOT}/src/models/qwen_hc.c"
      "${LIE_ROOT}/src/models/qwen_hc_half_only.c"
      "${LIE_ROOT}/src/models/qwen_hc_state.c" "${LIE_ROOT}/src/models/qwen_token_ops.c")
    target_include_directories(${target} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(${target} PRIVATE -UNDEBUG -O2 -Wall -Wextra -Werror)
    target_link_libraries(${target} PRIVATE m)
    if(mode STREQUAL "sanitized")
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined
        -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${target} COMMAND ${target})
  endforeach()
endforeach()
add_test(NAME hc_half_only_source_contract COMMAND "${CMAKE_COMMAND}"
  -DREPOSITORY=${LIE_ROOT} -DHC_MOE_SIGNATURE=native
  -DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/model-candidate.cpp
  -DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/model-candidate.hpp
  -P "${LIE_ROOT}/tests/qwen_hc_half_only_recipe.cmake")
set_tests_properties(hc_half_only_source_contract PROPERTIES TIMEOUT 180)
