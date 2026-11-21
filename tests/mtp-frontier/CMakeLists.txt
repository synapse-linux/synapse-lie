# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.25)
project(lie_mtp_frontier_fixture C)
set(LIE_CORE_ONLY ON CACHE BOOL "" FORCE)
set(LIE_C17_ROW_READER OFF CACHE BOOL "" FORCE)
set(LIE_MTP ON CACHE BOOL "" FORCE)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
add_subdirectory("${LIE_ROOT}" core EXCLUDE_FROM_ALL)
find_package(PkgConfig REQUIRED)
pkg_check_modules(FRONTIER_JSON REQUIRED IMPORTED_TARGET json-c)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_executable(frontier-fixture
  "${LIE_ROOT}/tools/qualification/mtp-frontier-capture.c"
  "${LIE_ROOT}/tests/fake_executor.c" observer.c)
add_executable(frontier-gdn-boundary gdn-boundary.c "${LIE_ROOT}/src/state_layout.c")
target_include_directories(frontier-gdn-boundary PRIVATE "${LIE_ROOT}/include")
target_compile_features(frontier-gdn-boundary PRIVATE c_std_17)
target_compile_options(frontier-gdn-boundary PRIVATE -Wall -Wextra -Werror
  -Wno-misleading-indentation -ffunction-sections -fdata-sections)
target_link_libraries(frontier-gdn-boundary PRIVATE PkgConfig::FRONTIER_JSON OpenSSL::Crypto m)
target_link_options(frontier-gdn-boundary PRIVATE -Wl,--gc-sections)
target_compile_features(frontier-fixture PRIVATE c_std_17)
target_compile_options(frontier-fixture PRIVATE -Wall -Wextra -Werror -Wno-misleading-indentation)
target_link_libraries(frontier-fixture PRIVATE lie_core PkgConfig::FRONTIER_JSON OpenSSL::Crypto m)
target_link_options(frontier-fixture PRIVATE -Wl,--wrap=lie_sequence_logits -Wl,--wrap=lie_state_restore -Wl,--wrap=lie_sequence_force_next_token -Wl,--wrap=lie_sequence_create -Wl,--wrap=lie_sequence_configure)
if(LIE_SANITIZERS)
  target_compile_options(frontier-fixture PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(frontier-fixture PRIVATE -fsanitize=address,undefined)
  target_compile_options(frontier-gdn-boundary PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  target_link_options(frontier-gdn-boundary PRIVATE -fsanitize=address,undefined)
endif()
enable_testing()
add_test(NAME mtp-frontier-gdn-boundary COMMAND frontier-gdn-boundary)
add_test(NAME mtp-frontier-gdn-boundary-review
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/gdn-boundary-review.py")
add_test(NAME mtp-frontier-capture-contract
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_LIST_DIR}/contract.py" $<TARGET_FILE:frontier-fixture>)
set_tests_properties(mtp-frontier-capture-contract PROPERTIES TIMEOUT 60)
add_test(NAME mtp-independent-prefix-review
  COMMAND "${Python3_EXECUTABLE}" -B
    "${LIE_ROOT}/tests/test_mtp_independent_review.py"
    --fixture $<TARGET_FILE:frontier-fixture>)
set_tests_properties(mtp-independent-prefix-review PROPERTIES TIMEOUT 60)
