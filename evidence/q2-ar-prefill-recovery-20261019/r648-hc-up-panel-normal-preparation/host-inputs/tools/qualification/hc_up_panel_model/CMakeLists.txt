# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_hc_up_panel_model LANGUAGES C CXX)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(Threads REQUIRED)
enable_testing()
foreach(mode normal sanitized)
  add_executable(hc-up-panel-model-${mode}
    "${LIE_ROOT}/tests/test_qwen_hc_up_panel_model.c"
    "${LIE_ROOT}/src/gpu_weight_mirror_owner.c"
    "${LIE_ROOT}/src/gpu_weight_mirror_budget.c"
    "${LIE_ROOT}/src/models/qwen_hc_up_panel_model.c"
    "${LIE_ROOT}/src/gpu_resources.c" "${LIE_ROOT}/src/memory_live.c")
  target_include_directories(hc-up-panel-model-${mode} PRIVATE
    "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip")
  target_compile_options(hc-up-panel-model-${mode} PRIVATE -Wall -Wextra -Werror -Wpedantic -UNDEBUG)
  target_link_libraries(hc-up-panel-model-${mode} PRIVATE Threads::Threads m)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc-up-panel-model-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc-up-panel-model-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc-up-panel-model-${mode} COMMAND hc-up-panel-model-${mode})
  set_tests_properties(hc-up-panel-model-${mode} PROPERTIES TIMEOUT 30
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()

foreach(mode normal sanitized)
  add_executable(hc-up-panel-automatic-${mode}
    "${LIE_ROOT}/tests/test_qwen_hc_up_panel_adapter.cpp"
    "${LIE_ROOT}/src/gpu_weight_mirror_owner.c"
    "${LIE_ROOT}/src/gpu_weight_mirror_budget.c"
    "${LIE_ROOT}/src/models/qwen_hc_up_panel_model.c"
    "${LIE_ROOT}/src/models/qwen_stage.c"
    "${LIE_ROOT}/src/gpu_resources.c" "${LIE_ROOT}/src/memory_live.c")
  target_include_directories(hc-up-panel-automatic-${mode} PRIVATE
    "${LIE_ROOT}/include" "${LIE_ROOT}/adapters" "${LIE_ROOT}/tools/qualification"
    "${LIE_ROOT}/kernels/hip/qwen_flash")
  target_compile_features(hc-up-panel-automatic-${mode} PRIVATE cxx_std_20)
  target_compile_definitions(hc-up-panel-automatic-${mode} PRIVATE
    LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC=0 LIE_QWEN_HC_UP_PANEL_MODEL_DEFAULT=1)
  target_compile_options(hc-up-panel-automatic-${mode} PRIVATE -Wall -Wextra -Werror
    -Wpedantic -Wno-misleading-indentation -UNDEBUG)
  target_link_libraries(hc-up-panel-automatic-${mode} PRIVATE Threads::Threads m)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc-up-panel-automatic-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc-up-panel-automatic-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc-up-panel-automatic-${mode} COMMAND hc-up-panel-automatic-${mode})
  set_tests_properties(hc-up-panel-automatic-${mode} PROPERTIES TIMEOUT 30
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()

add_test(NAME hc-up-panel-delivery-build-policy COMMAND ${CMAKE_COMMAND}
  -DLIE_ROOT=${LIE_ROOT} -P "${LIE_ROOT}/tests/qwen_hc_up_panel_delivery_policy.cmake")

foreach(mode normal sanitized)
  add_executable(hc-up-panel-adapter-${mode}
    "${LIE_ROOT}/tests/test_qwen_hc_up_panel_adapter.cpp"
    "${LIE_ROOT}/src/gpu_weight_mirror_owner.c"
    "${LIE_ROOT}/src/gpu_weight_mirror_budget.c"
    "${LIE_ROOT}/src/models/qwen_hc_up_panel_model.c"
    "${LIE_ROOT}/src/models/qwen_stage.c"
    "${LIE_ROOT}/src/gpu_resources.c" "${LIE_ROOT}/src/memory_live.c")
  target_include_directories(hc-up-panel-adapter-${mode} PRIVATE
    "${LIE_ROOT}/include" "${LIE_ROOT}/adapters" "${LIE_ROOT}/tools/qualification"
    "${LIE_ROOT}/kernels/hip/qwen_flash")
  target_compile_features(hc-up-panel-adapter-${mode} PRIVATE cxx_std_20)
  target_compile_options(hc-up-panel-adapter-${mode} PRIVATE -Wall -Wextra -Werror -Wpedantic -Wno-misleading-indentation -UNDEBUG)
  target_link_libraries(hc-up-panel-adapter-${mode} PRIVATE Threads::Threads m)
  if(mode STREQUAL "sanitized")
    target_compile_options(hc-up-panel-adapter-${mode} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie)
    target_link_options(hc-up-panel-adapter-${mode} PRIVATE -fsanitize=address,undefined -no-pie)
  endif()
  add_test(NAME hc-up-panel-adapter-${mode} COMMAND hc-up-panel-adapter-${mode})
  set_tests_properties(hc-up-panel-adapter-${mode} PROPERTIES TIMEOUT 30
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:abort_on_error=1;UBSAN_OPTIONS=halt_on_error=1")
endforeach()
