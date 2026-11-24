# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q8_generic_cu_model_contract LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Threads REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
foreach(role IN ITEMS BOUND RESIDENCY)
  if(NOT IS_ABSOLUTE "${LIE_Q8_GENERIC_${role}}" OR NOT EXISTS "${LIE_Q8_GENERIC_${role}}")
    message(FATAL_ERROR "Actual imported Q8 ${role} object required")
  endif()
  file(SHA256 "${LIE_Q8_GENERIC_${role}}" actual)
  if(NOT actual STREQUAL LIE_Q8_GENERIC_${role}_SHA256)
    message(FATAL_ERROR "Imported Q8 ${role} digest differs")
  endif()
  set_source_files_properties("${LIE_Q8_GENERIC_${role}}" PROPERTIES EXTERNAL_OBJECT TRUE)
endforeach()
enable_testing()
foreach(mode IN ITEMS normal sanitized)
  add_library(q8_context_${mode} STATIC
    "${LIE_ROOT}/src/gpu_graphs.c"
    "${LIE_ROOT}/src/models/qwen_q8_generic_cu.c"
    "${LIE_ROOT}/src/models/qwen_kernel_plan.c"
    "${LIE_ROOT}/src/models/qwen_dense.c"
    "${LIE_ROOT}/src/models/qwen_q8_planar.c")
  target_include_directories(q8_context_${mode} PUBLIC "${LIE_ROOT}/include")
  target_link_libraries(q8_context_${mode} PUBLIC Threads::Threads)
  add_executable(q8_context_test_${mode}
    "${LIE_ROOT}/tests/test_qwen_q8_generic_cu_context.c"
    "${LIE_ROOT}/src/models/qwen_q8_generic_cu_submit.c")
  target_link_libraries(q8_context_test_${mode} PRIVATE q8_context_${mode})
  add_executable(q8_graph_test_${mode} "${LIE_ROOT}/tests/test_gpu_graphs.cpp")
  target_link_libraries(q8_graph_test_${mode} PRIVATE q8_context_${mode})
  add_executable(q8_matrix_test_${mode} "${LIE_ROOT}/tests/test_qwen_matrix.c"
    "${LIE_ROOT}/src/models/qwen_matrix.c" "${LIE_ROOT}/src/gguf.c"
    "${LIE_ROOT}/src/gguf_geometry.c" "${LIE_ROOT}/src/file_mapping.c")
  target_link_libraries(q8_matrix_test_${mode} PRIVATE q8_context_${mode} m)
  target_compile_options(q8_matrix_test_${mode} PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(q8_matrix_test_${mode} PRIVATE -Wl,--gc-sections)
  foreach(target IN ITEMS q8_context_${mode} q8_context_test_${mode}
      q8_graph_test_${mode} q8_matrix_test_${mode})
    target_compile_options(${target} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
    if(mode STREQUAL sanitized)
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined
        -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    endif()
  endforeach()
  add_test(NAME q8-context-${mode} COMMAND q8_context_test_${mode})
  add_test(NAME q8-context-sticky-${mode} COMMAND q8_context_test_${mode} failed-residency)
  add_test(NAME q8-graph-original-${mode} COMMAND q8_graph_test_${mode})
  add_test(NAME q8-matrix-original-${mode} COMMAND q8_matrix_test_${mode})
  if(mode STREQUAL sanitized)
    set(seam_flags --sanitized)
  else()
    set(seam_flags)
  endif()
  add_test(NAME q8-semantic-seams-${mode} COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tools/qualification/check-q8-generic-cu-semantic-seams.py"
    --output "${CMAKE_CURRENT_BINARY_DIR}/semantic-seams-${mode}" ${seam_flags})
  set_tests_properties(q8-semantic-seams-${mode} PROPERTIES
    ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1"
    TIMEOUT 180)
endforeach()
find_library(LIE_HIP_RUNTIME NAMES amdhip64 HINTS /opt/rocm/lib REQUIRED)
add_executable(q8_generic_actual_key ../test-q8-generic-cu-model-key.cpp
  "${LIE_Q8_GENERIC_BOUND}" "${LIE_Q8_GENERIC_RESIDENCY}"
  "${LIE_ROOT}/src/models/qwen_vector.c" "${LIE_ROOT}/src/models/qwen_q8_planar.c")
target_include_directories(q8_generic_actual_key PRIVATE "${LIE_ROOT}/include")
target_include_directories(q8_generic_actual_key SYSTEM PRIVATE /opt/rocm/include)
target_compile_definitions(q8_generic_actual_key PRIVATE __HIP_PLATFORM_AMD__=1)
target_compile_options(q8_generic_actual_key PRIVATE -UNDEBUG -Wall -Wextra -Werror)
target_link_libraries(q8_generic_actual_key PRIVATE "${LIE_HIP_RUNTIME}")
add_test(NAME q8-generic-actual-key COMMAND q8_generic_actual_key)
add_test(NAME q8-generic-model-composition COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/test-q8-generic-cu-model-compose.py")
add_test(NAME q8-retained-executor-ABI COMMAND "${Python3_EXECUTABLE}" -B
  "${LIE_ROOT}/tools/qualification/check-q8-generic-cu-ABI.py"
  --original-archive "${LIE_ROOT}/inputs/libgufo_qwen38_flash_next.a"
  --output "${CMAKE_CURRENT_BINARY_DIR}/retained-executor-ABI")
set_tests_properties(q8-retained-executor-ABI PROPERTIES
  ENVIRONMENT "HIP_VISIBLE_DEVICES=-1;ROCR_VISIBLE_DEVICES=-1;CUDA_VISIBLE_DEVICES=-1"
  TIMEOUT 180)
