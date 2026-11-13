# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_saved_DRY_history LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
find_package(ICU REQUIRED COMPONENTS uc)
find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONC REQUIRED IMPORTED_TARGET json-c)
add_executable(lie-dry-history ../dry-history.c
  "${LIE_ROOT}/src/dry.c" "${LIE_ROOT}/src/gguf.c"
  "${LIE_ROOT}/src/gguf_metadata.c" "${LIE_ROOT}/src/gguf_geometry.c"
  "${LIE_ROOT}/src/file_mapping.c" "${LIE_ROOT}/src/models/qwen_tokenizer.c"
  "${LIE_ROOT}/src/models/byte_bpe.c" "${LIE_ROOT}/src/models/qwen35_split.c"
  "${LIE_ROOT}/src/prompt.c" "${LIE_ROOT}/src/text.c"
  "${LIE_ROOT}/src/reasoning.c" "${LIE_ROOT}/src/reasoning_format.c")
target_include_directories(lie-dry-history PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/src/models")
target_link_libraries(lie-dry-history PRIVATE PkgConfig::JSONC ICU::uc m)
target_compile_options(lie-dry-history PRIVATE -Wall -Wextra -Werror -ffunction-sections -fdata-sections)
target_link_options(lie-dry-history PRIVATE -Wl,--gc-sections)
option(LIE_TEST_SANITIZERS "Sanitize the complete metadata/DRY tool" OFF)
if(LIE_TEST_SANITIZERS)
  target_compile_options(lie-dry-history PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(lie-dry-history PRIVATE -fsanitize=address,undefined)
endif()
if(DEFINED LIE_DRY_HISTORY_TEST_DRIVER)
  include(CTest)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME saved-Dry-history-metadata-only
    COMMAND "${Python3_EXECUTABLE}" -B "${LIE_DRY_HISTORY_TEST_DRIVER}" $<TARGET_FILE:lie-dry-history>)
  set_tests_properties(saved-Dry-history-metadata-only PROPERTIES TIMEOUT 120)
endif()
