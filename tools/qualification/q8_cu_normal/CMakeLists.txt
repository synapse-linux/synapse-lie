# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_q8_cu_normal_contract LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Threads REQUIRED)
foreach(role IN ITEMS BOUND RESIDENCY)
  if(NOT IS_ABSOLUTE "${LIE_Q8_CU_${role}}" OR NOT EXISTS "${LIE_Q8_CU_${role}}")
    message(FATAL_ERROR "Actual public normal ${role} object required")
  endif()
  file(SHA256 "${LIE_Q8_CU_${role}}" actual)
  if(NOT actual STREQUAL LIE_Q8_CU_${role}_SHA256)
    message(FATAL_ERROR "Actual public normal ${role} object differs")
  endif()
  set_source_files_properties("${LIE_Q8_CU_${role}}" PROPERTIES EXTERNAL_OBJECT TRUE)
endforeach()
add_executable(q8-cu-normal-key ../test-q8-cu-mode-model-key.cpp
  "${LIE_Q8_CU_BOUND}" "${LIE_Q8_CU_RESIDENCY}" "${LIE_ROOT}/src/models/qwen_vector.c")
set_source_files_properties(../test-q8-cu-mode-model-key.cpp PROPERTIES LANGUAGE HIP
  COMPILE_OPTIONS --offload-host-only)
target_compile_definitions(q8-cu-normal-key PRIVATE
  lie_q8_cu_mode_host_key=lie_qwen_q8_cu_mode_host_key
  lie_q8_cu_mode_model_resident=lie_hip_qwen_q8_cu_mode_resident)
target_compile_options(q8-cu-normal-key PRIVATE -UNDEBUG)
target_include_directories(q8-cu-normal-key PRIVATE "${LIE_ROOT}/include")
enable_testing()
add_test(NAME q8-cu-normal-actual-key COMMAND q8-cu-normal-key)
foreach(mode IN ITEMS normal sanitized)
  add_executable(q8-cu-normal-${mode} "${LIE_ROOT}/tests/test_qwen_q8_cu_automatic.c"
    "${LIE_ROOT}/src/models/qwen_q8_cu_submit.c" "${LIE_ROOT}/src/models/qwen_vector.c")
  target_compile_definitions(q8-cu-normal-${mode} PRIVATE LIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1)
  target_include_directories(q8-cu-normal-${mode} PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/tools/qualification")
  target_link_libraries(q8-cu-normal-${mode} PRIVATE Threads::Threads)
  target_compile_options(q8-cu-normal-${mode} PRIVATE -UNDEBUG -Wall -Wextra -Werror)
  add_executable(q8-cu-matrix-${mode} "${LIE_ROOT}/tests/test_qwen_matrix.c"
    "${LIE_ROOT}/src/models/qwen_matrix.c" "${LIE_ROOT}/src/models/qwen_dense.c"
    "${LIE_ROOT}/src/models/qwen_kernel_plan.c" "${LIE_ROOT}/src/models/qwen_q8_planar.c"
    "${LIE_ROOT}/src/gguf.c" "${LIE_ROOT}/src/gguf_geometry.c" "${LIE_ROOT}/src/file_mapping.c")
  target_include_directories(q8-cu-matrix-${mode} PRIVATE "${LIE_ROOT}/include")
  target_compile_options(q8-cu-matrix-${mode} PRIVATE -UNDEBUG -ffunction-sections -fdata-sections)
  target_link_options(q8-cu-matrix-${mode} PRIVATE -Wl,--gc-sections)
  target_link_libraries(q8-cu-matrix-${mode} PRIVATE m Threads::Threads)
  if(mode STREQUAL sanitized)
    foreach(target IN ITEMS q8-cu-normal-${mode} q8-cu-matrix-${mode})
      target_compile_options(${target} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
      target_link_options(${target} PRIVATE -fsanitize=address,undefined -no-pie)
    endforeach()
  endif()
  foreach(setting IN ITEMS unset 0 1 invalid)
    if(setting STREQUAL unset)
      set(environment --unset=LIE_DIAG_Q8_CU_MODE)
    else()
      set(environment "LIE_DIAG_Q8_CU_MODE=${setting}")
    endif()
    foreach(state IN ITEMS ready failed)
      set(arguments)
      if(state STREQUAL failed)
        set(arguments failed-residency)
      endif()
      add_test(NAME q8-cu-${mode}-${setting}-${state} COMMAND "${CMAKE_COMMAND}" -E env
        ${environment} "$<TARGET_FILE:q8-cu-normal-${mode}>" ${arguments})
    endforeach()
  endforeach()
  add_test(NAME q8-cu-matrix-${mode} COMMAND q8-cu-matrix-${mode})
endforeach()
add_test(NAME q8-cu-policy COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${LIE_ROOT}"
  -P "${LIE_ROOT}/tests/qwen_q8_cu_default.cmake")
foreach(signature IN ITEMS ON OFF)
  add_test(NAME q8-cu-caller-${signature} COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${LIE_ROOT}"
    "-DQ8_NATIVE_SIGNATURE=${signature}" -DLIE_HIP_ARCHITECTURE=gfx1151
    -DLIE_QWEN_F32_PREFILL_ATTENTION=OFF -P "${LIE_ROOT}/tests/qwen_q8_k_cooperative_recipe.cmake")
endforeach()
add_test(NAME q8-cu-caller-REPLAY COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${LIE_ROOT}"
  -DQ8_REPLAY_SIGNATURE=ON -DLIE_HIP_ARCHITECTURE=gfx1151
  -DLIE_QWEN_F32_PREFILL_ATTENTION=OFF -P "${LIE_ROOT}/tests/qwen_q8_k_cooperative_recipe.cmake")
add_test(NAME q8-cu-caller-GROUPED COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${LIE_ROOT}"
  -DQ8_GROUPED_SIGNATURE=ON -DLIE_HIP_ARCHITECTURE=gfx1151
  -DLIE_QWEN_F32_PREFILL_ATTENTION=OFF -P "${LIE_ROOT}/tests/qwen_q8_k_cooperative_recipe.cmake")
add_test(NAME q8-cu-attention-policy COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${LIE_ROOT}"
  -P "${LIE_ROOT}/tests/qwen_attention_tagged_default.cmake")
add_test(NAME q8-cu-attention-caller COMMAND "${CMAKE_COMMAND}" "-DREPOSITORY=${LIE_ROOT}"
  -P "${LIE_ROOT}/tests/qwen_attention_tagged_model_recipe.cmake")
get_property(tests DIRECTORY PROPERTY TESTS)
set_tests_properties(${tests} PROPERTIES TIMEOUT 240
  ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
