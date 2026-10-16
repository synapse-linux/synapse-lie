# SPDX-License-Identifier: MIT
include(cmake/gguf-reader.cmake)
foreach(flavor IN ITEMS reference candidate)
  if(flavor STREQUAL "reference")
    set(lie_reader_test_root "${CMAKE_CURRENT_BINARY_DIR}/generated-test/metadata-reference")
  else()
    set(lie_reader_test_root "${CMAKE_CURRENT_BINARY_DIR}/generated-test/file-mapping")
  endif()
  add_executable(test-gguf-reader-${flavor} tests/test_gguf_reader.cpp
    "${lie_reader_test_root}/src/core/gguf_reader.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb/src/core/quant/ggml_dequant.cpp")
  target_compile_features(test-gguf-reader-${flavor} PRIVATE cxx_std_20)
  target_compile_options(test-gguf-reader-${flavor} PRIVATE -UNDEBUG -fno-fast-math -ffp-contract=off)
  target_include_directories(test-gguf-reader-${flavor} BEFORE PRIVATE
    "${lie_reader_test_root}" "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb")
  target_link_libraries(test-gguf-reader-${flavor} PRIVATE lie_gguf_reader)
  target_link_options(test-gguf-reader-${flavor} PRIVATE -Wl,--wrap=malloc,--wrap=calloc,--wrap=free,--wrap=mmap,--wrap=munmap,--wrap=close)
  add_test(NAME C17-reader-${flavor}-Qwen-root-compatibility COMMAND test-gguf-reader-${flavor})
  set_tests_properties(C17-reader-${flavor}-Qwen-root-compatibility PROPERTIES TIMEOUT 60)
endforeach()
unset(lie_reader_test_root)
