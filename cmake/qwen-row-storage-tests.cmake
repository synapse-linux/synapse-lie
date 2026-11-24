# SPDX-License-Identifier: MIT
# Caller provides the shared model and row libraries; no model/GPU fixtures.
add_executable(test-qwen-row-storage "${LIE_ROW_STORAGE_SOURCE_ROOT}/tests/test_qwen_row_storage.c")
target_compile_options(test-qwen-row-storage PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic -Werror)
target_link_libraries(test-qwen-row-storage PRIVATE lie_qwen_ngram)
target_link_options(test-qwen-row-storage PRIVATE
  -Wl,--wrap=lie_qwen_row_backing_open,--wrap=lie_row_reader_create,--wrap=lie_backing_close)
foreach(storage_case selected reuse unavailable busy limit deadline stale invalid io
    reader-failure partial-reader close-failure bad-abi occupied null)
  add_test(NAME qwen-row-storage-${storage_case} COMMAND test-qwen-row-storage ${storage_case})
  set_tests_properties(qwen-row-storage-${storage_case} PROPERTIES TIMEOUT 30)
endforeach()
