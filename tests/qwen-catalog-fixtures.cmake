# SPDX-License-Identifier: MIT
include(cmake/qwen-gguf-catalog.cmake)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  adapters/gufo-state/qwen-catalog-owned-edits.json adapters/gufo-state/gguf-reader-owned-edits.json tools/prepare-qwen-catalog-fixtures.py)
set(lie_catalog_fixture_root "${CMAKE_CURRENT_BINARY_DIR}/generated-test/qwen-catalog")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare-qwen-catalog-fixtures.py"
  --output "${lie_catalog_fixture_root}" RESULT_VARIABLE lie_catalog_fixture_result)
if(NOT lie_catalog_fixture_result EQUAL 0)
  message(FATAL_ERROR "Cannot extract selected Qwen metadata catalogue fixtures")
endif()
foreach(flavor IN ITEMS reference candidate)
  set(lie_catalog_source_root "${lie_catalog_fixture_root}/${flavor}")
  # Candidate uses the exact retained reader implementation with the new header
  # hook; source is supplied by the preceding reader manifest below.
  if(flavor STREQUAL "candidate")
    configure_file("${lie_catalog_fixture_root}/reference/src/core/gguf_reader.cpp"
      "${lie_catalog_source_root}/src/core/gguf_reader.cpp" COPYONLY)
  endif()
  add_executable(test-qwen-catalog-${flavor} tests/test_qwen_catalog.cpp
    "${lie_catalog_source_root}/src/core/gguf_reader.cpp"
    "${lie_catalog_source_root}/src/models/qwen38_flash_next/config.cpp"
    "${lie_catalog_source_root}/src/models/qwen38_flash_next/weights.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb/src/core/quant/ggml_dequant.cpp")
  target_compile_features(test-qwen-catalog-${flavor} PRIVATE cxx_std_20)
  target_compile_options(test-qwen-catalog-${flavor} PRIVATE -UNDEBUG -fno-fast-math -ffp-contract=off)
  target_include_directories(test-qwen-catalog-${flavor} BEFORE PRIVATE
    "${lie_catalog_source_root}" "${lie_catalog_fixture_root}"
    "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb")
  target_link_libraries(test-qwen-catalog-${flavor} PRIVATE lie_qwen_gguf_catalog)
  target_link_options(test-qwen-catalog-${flavor} PRIVATE -Wl,--wrap=calloc)
  add_test(NAME C17-qwen-${flavor}-config-and-catalogue-compatibility COMMAND test-qwen-catalog-${flavor})
  set_tests_properties(C17-qwen-${flavor}-config-and-catalogue-compatibility PROPERTIES TIMEOUT 90)
endforeach()
unset(lie_catalog_fixture_root)
unset(lie_catalog_fixture_result)
unset(lie_catalog_source_root)
