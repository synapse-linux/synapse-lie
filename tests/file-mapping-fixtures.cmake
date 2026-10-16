# SPDX-License-Identifier: MIT
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  adapters/gufo-state/file-mapping-owned-edits.json adapters/gufo-state/gguf-metadata-owned-edits.json adapters/gufo-state/gguf-tensors-owned-edits.json adapters/gufo-state/gguf-reader-owned-edits.json tools/prepare-file-mapping-fixtures.py)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/third_party/gufo-source.json" lie_mapping_pristine)
foreach(name IN ITEMS src/core/quant/ggml_dequant.cpp src/core/quant/ggml_dequant.hpp src/core/model_config.hpp)
  string(JSON expected GET "${lie_mapping_pristine}" files "${name}")
  file(SHA256 "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb/${name}" actual)
  if(NOT expected STREQUAL actual)
    message(FATAL_ERROR "Mapping fixture pristine source drift: ${name}")
  endif()
endforeach()
unset(lie_mapping_pristine)
set(lie_mapping_fixture_root "${CMAKE_CURRENT_BINARY_DIR}/generated-test/file-mapping")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare-file-mapping-fixtures.py"
  --output "${lie_mapping_fixture_root}" RESULT_VARIABLE lie_mapping_fixture_result)
if(NOT lie_mapping_fixture_result EQUAL 0)
  message(FATAL_ERROR "Cannot extract selected GGUF mapping fixture")
endif()
add_executable(test-file-mapping tests/test_file_mapping.cpp
  "${lie_mapping_fixture_root}/src/core/gguf_reader.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb/src/core/quant/ggml_dequant.cpp")
target_compile_features(test-file-mapping PRIVATE cxx_std_20)
target_compile_options(test-file-mapping PRIVATE -UNDEBUG -fno-fast-math -ffp-contract=off)
target_include_directories(test-file-mapping BEFORE PRIVATE
  "${lie_mapping_fixture_root}" "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb")
target_link_libraries(test-file-mapping PRIVATE lie_gguf lie_gguf_reader)
target_link_options(test-file-mapping PRIVATE -Wl,--wrap=mmap,--wrap=munmap,--wrap=close,--wrap=madvise)
add_test(NAME shared-C17-Qwen-GLM-file-mapping-retirement COMMAND test-file-mapping)
set_tests_properties(shared-C17-Qwen-GLM-file-mapping-retirement PROPERTIES TIMEOUT 60)
unset(lie_mapping_fixture_root)
unset(lie_mapping_fixture_result)
