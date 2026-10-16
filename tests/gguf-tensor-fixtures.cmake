# SPDX-License-Identifier: MIT
include(cmake/gguf-tensors.cmake)
foreach(flavor IN ITEMS reference candidate)
  if(flavor STREQUAL "reference")
    set(lie_tensor_test_root "${CMAKE_CURRENT_BINARY_DIR}/generated-test/metadata-reference")
  else()
    set(lie_tensor_test_root "${CMAKE_CURRENT_BINARY_DIR}/generated-test/file-mapping")
  endif()
  add_executable(test-gguf-tensors-${flavor} tests/test_gguf_tensors.cpp
    "${lie_tensor_test_root}/src/core/gguf_reader.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb/src/core/quant/ggml_dequant.cpp")
  target_compile_features(test-gguf-tensors-${flavor} PRIVATE cxx_std_20)
  target_compile_options(test-gguf-tensors-${flavor} PRIVATE -UNDEBUG -fno-fast-math -ffp-contract=off)
  target_include_directories(test-gguf-tensors-${flavor} BEFORE PRIVATE
    "${lie_tensor_test_root}" "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb")
  target_link_libraries(test-gguf-tensors-${flavor} PRIVATE lie_gguf_tensors lie_file_mapping)
  target_link_options(test-gguf-tensors-${flavor} PRIVATE -Wl,--wrap=calloc)
  add_test(NAME C17-tensors-${flavor}-Qwen-reader-compatibility COMMAND test-gguf-tensors-${flavor})
  set_tests_properties(C17-tensors-${flavor}-Qwen-reader-compatibility PROPERTIES TIMEOUT 60)
endforeach()
unset(lie_tensor_test_root)

# Compile the remaining private descriptor consumers as CPU syntax/object
# fixtures. They are not linked/executed as a CPU inference backend.
set(lie_tensor_consumer_root "${CMAKE_CURRENT_BINARY_DIR}/generated-test/tensor-consumers")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/prepare-file-mapping-fixtures.py"
  --all --output "${lie_tensor_consumer_root}" RESULT_VARIABLE lie_tensor_consumer_result)
if(NOT lie_tensor_consumer_result EQUAL 0)
  message(FATAL_ERROR "Cannot extract private tensor-view consumers")
endif()
add_library(test-gguf-tensor-consumers OBJECT
  "${lie_tensor_consumer_root}/src/models/qwen/weights.cpp"
  "${lie_tensor_consumer_root}/src/models/qwen/dflash_weights.cpp"
  "${lie_tensor_consumer_root}/src/models/qwen/mtp_reference.cpp")
target_compile_features(test-gguf-tensor-consumers PRIVATE cxx_std_20)
target_include_directories(test-gguf-tensor-consumers BEFORE PRIVATE
  "${lie_tensor_consumer_root}" "${CMAKE_CURRENT_SOURCE_DIR}/.deps/gufo-f783fedb")
target_link_libraries(test-gguf-tensor-consumers PRIVATE lie_gguf_tensors)
unset(lie_tensor_consumer_root)
unset(lie_tensor_consumer_result)
