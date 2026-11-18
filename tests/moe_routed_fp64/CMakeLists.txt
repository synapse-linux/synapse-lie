# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_moe_routed_fp64_host C)
get_filename_component(REPO "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "ASan/UBSan/default LSan" OFF)
add_executable(moe-routed-fp64-owner
 "${REPO}/tools/qualification/moe_routed_fp64.c"
 "${REPO}/tools/qualification/test-moe-routed-fp64.c"
 "${REPO}/src/gpu_resources.c" "${REPO}/src/gpu_transfers.c")
target_include_directories(moe-routed-fp64-owner PRIVATE "${REPO}/include")
target_compile_definitions(moe-routed-fp64-owner PRIVATE LIE_QUAL_MR_HOST_FIXTURE=1)
target_compile_options(moe-routed-fp64-owner PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
target_link_libraries(moe-routed-fp64-owner PRIVATE m pthread)
add_executable(moe-routed-fp64-inputs
 "${REPO}/tools/qualification/moe-routed-fp64-reference.c"
 "${REPO}/tools/qualification/moe_routed_fp64.c"
 "${REPO}/tools/qualification/test-moe-routed-fp64.c"
 "${REPO}/src/gpu_resources.c" "${REPO}/src/gpu_transfers.c")
target_include_directories(moe-routed-fp64-inputs PRIVATE "${REPO}/include")
target_compile_definitions(moe-routed-fp64-inputs PRIVATE LIE_QUAL_MR_STUBS_ONLY=1)
target_compile_options(moe-routed-fp64-inputs PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
target_link_libraries(moe-routed-fp64-inputs PRIVATE m pthread)
if(LIE_SANITIZERS)
 foreach(t moe-routed-fp64-owner moe-routed-fp64-inputs)
  target_compile_options(${t} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(${t} PRIVATE -fsanitize=address,undefined)
 endforeach()
endif()
include(CTest)
add_test(NAME moe-routed-fp64-owner COMMAND moe-routed-fp64-owner)
set_tests_properties(moe-routed-fp64-owner PROPERTIES TIMEOUT 60)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
add_test(NAME moe-routed-fp64-inputs COMMAND "${Python3_EXECUTABLE}" -B
 "${CMAKE_CURRENT_LIST_DIR}/input_controls.py" "$<TARGET_FILE:moe-routed-fp64-inputs>")
set_tests_properties(moe-routed-fp64-inputs PROPERTIES TIMEOUT 60)
