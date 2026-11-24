# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_q8_register_even_model_host LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_executable(hc_q8_binding_${mode} ../test-hc-q8-norm-view-binding.c
    "${LIE_ROOT}/src/models/qwen_hc.c"
    "${LIE_ROOT}/src/models/qwen_stage.c"
    "${LIE_ROOT}/src/models/qwen_token_ops.c"
    "${LIE_ROOT}/src/models/qwen_f16_projection.c"
    "${LIE_ROOT}/src/models/qwen_ssm_operand.c"
    "${LIE_ROOT}/src/models/qwen_q8_planar.c")
  target_include_directories(hc_q8_binding_${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(hc_q8_binding_${mode} PRIVATE -UNDEBUG -O2 -Wall -Wextra -Werror)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc_q8_binding_${mode} PRIVATE -fsanitize=address,undefined
      -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc_q8_binding_${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc_q8_binding_${mode} COMMAND hc_q8_binding_${mode})
endforeach()
foreach(kind IN ITEMS native)
  add_test(NAME hc_q8_register_even_source_${kind} COMMAND "${CMAKE_COMMAND}"
    -DREPOSITORY=${LIE_ROOT} -DHC_MOE_SIGNATURE=${kind}
    -DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/model-${kind}.cpp
    -DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/model-${kind}.hpp
    -P "${LIE_ROOT}/tests/qwen_hc_q8_register_even_recipe.cmake")
  set_tests_properties(hc_q8_register_even_source_${kind} PROPERTIES TIMEOUT 180)
endforeach()
