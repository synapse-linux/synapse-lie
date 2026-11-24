# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
if(NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "HC register-even qualification requires gfx1151")
endif()
project(lie_hc_moe_register_even LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ZLIB REQUIRED)
if(NOT DEFINED LIE_HC_OBJECT OR NOT IS_ABSOLUTE "${LIE_HC_OBJECT}" OR NOT EXISTS "${LIE_HC_OBJECT}")
  message(FATAL_ERROR "Audited native and private HC object required")
endif()
set_source_files_properties("${LIE_HC_OBJECT}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(lie-hc-moe-register-even-qualify
  ../hc-moe-register-even-gpu.cpp ../capture-loaded-main.cpp "${LIE_HC_OBJECT}")
set_source_files_properties(../hc-moe-register-even-gpu.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS "-fno-fast-math;-ffp-contract=off")
target_include_directories(lie-hc-moe-register-even-qualify PRIVATE
  "${LIE_ROOT}/include" /opt/rocm/include)
target_link_libraries(lie-hc-moe-register-even-qualify PRIVATE ZLIB::ZLIB hsa-runtime64)
target_link_options(lie-hc-moe-register-even-qualify PRIVATE -no-pie -Wl,--wrap=main)
include(CTest)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME hc_register_even_review COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-moe-register-even-review.py")
add_test(NAME hc_original_review COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/../test-hc-moe-next-review.py")
add_test(NAME hc_register_even_ISA_parser COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_LIST_DIR}/../test-amdgpu-function-isa.py")
foreach(mode IN ITEMS normal sanitized)
  foreach(kind IN ITEMS map binding model_policy iq2_scope)
    if(kind STREQUAL "map")
      set(test_source ../test-hc-moe-register-even-map.c)
    elseif(kind STREQUAL "model_policy")
      set(test_source "${LIE_ROOT}/tests/test_qwen_hc_moe_register_even.c")
    elseif(kind STREQUAL "iq2_scope")
      set(test_source "${LIE_ROOT}/tests/test_qwen_iq2_commit.c"
        "${LIE_ROOT}/src/models/qwen_iq2_commit.c"
        "${LIE_ROOT}/src/models/qwen_routed.c")
    else()
      set(test_source ../test-hc-moe-next-binding.c)
    endif()
    set(test_name hc_register_even_${kind}_${mode})
    add_executable(${test_name} ${test_source})
    target_include_directories(${test_name} PRIVATE "${LIE_ROOT}/include")
    target_compile_options(${test_name} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL "sanitized")
      target_compile_options(${test_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${test_name} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
    add_test(NAME ${test_name} COMMAND ${test_name})
  endforeach()
endforeach()
add_test(NAME hc_register_even_model_recipe COMMAND "${CMAKE_COMMAND}"
  -DREPOSITORY=${LIE_ROOT}
  -DOUTPUT_EXECUTOR=${CMAKE_CURRENT_BINARY_DIR}/model-executor.cpp
  -DOUTPUT_HEADER=${CMAKE_CURRENT_BINARY_DIR}/model-executor.hpp
  -P "${LIE_ROOT}/tests/qwen_hc_moe_register_even_recipe.cmake")
set_tests_properties(hc_register_even_model_recipe PROPERTIES TIMEOUT 180)
add_test(NAME hc_register_even_iq2_recipe COMMAND "${CMAKE_COMMAND}"
  -DREPOSITORY=${LIE_ROOT}
  -DHC_MOE_SIGNATURE=native
  -P "${LIE_ROOT}/tests/qwen_iq2_commit_recipe.cmake")
set_tests_properties(hc_register_even_iq2_recipe PROPERTIES TIMEOUT 180)
