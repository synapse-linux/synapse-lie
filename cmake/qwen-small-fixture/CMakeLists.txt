# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
set(CMAKE_HIP_ARCHITECTURES gfx1151)
project(lie_qwen_small_fixture LANGUAGES C CXX HIP)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
if(NOT LIE_CONTROL_PROVIDER)
  message(FATAL_ERROR "LIE_CONTROL_PROVIDER must name the immutable qualified control build")
endif()
file(READ "${LIE_CONTROL_PROVIDER}/BUILD-RECEIPT.json" receipt)
string(JSON GUFO_SOURCE GET "${receipt}" source)
string(JSON pin GET "${receipt}" source_pin)
string(JSON arch GET "${receipt}" hip_architecture)
string(JSON optimized GET "${receipt}" qwen_q2_optimized)
string(JSON f32_attention GET "${receipt}" qwen_f32_prefill_attention)
if(NOT pin STREQUAL "f783fedb9bea2ec7de941f6da4e02f4a4596b29e" OR
   NOT arch STREQUAL "gfx1151" OR NOT optimized OR f32_attention)
  message(FATAL_ERROR "Control does not match the selected numerical profile")
endif()
# Verify the immutable control directly against its original receipt. Current
# provider dispatch files legitimately differ and must not rewrite that receipt.
set(archives libgufo_core.a
  src/models/qwen38_flash_next/libgufo_qwen38_flash_next.a
  src/models/qwen38_flash_next/libgufo_qwen38_flash_next_mmq.a)
foreach(file IN LISTS archives)
  string(JSON expected GET "${receipt}" libraries "${file}")
  file(SHA256 "${LIE_CONTROL_PROVIDER}/${file}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Immutable control archive mismatch: ${file}")
  endif()
endforeach()
foreach(file src/models/qwen38_flash_next/kernels/rocm/kernels.hpp
             src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp
             src/models/qwen38_flash_next/kernels/rocm/w8a8_wave64.hip
             src/models/qwen/hip/kernels/prefill_quant_gemm.hpp
             src/models/qwen/hip/quant_ops.hpp)
  string(JSON expected GET "${receipt}" variant_files "${file}")
  file(SHA256 "${GUFO_SOURCE}/${file}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Immutable control source mismatch: ${file}")
  endif()
endforeach()
list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
find_package(hip REQUIRED)
find_package(hipblas REQUIRED)
find_package(hipblaslt REQUIRED)
find_package(rocblas REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
find_package(CURL REQUIRED)
find_package(Threads REQUIRED)
function(lie_qwen_extraction_fixture target host_source numerical_source)
add_executable(${target} "${LIE_ROOT}/${host_source}" "${LIE_ROOT}/${numerical_source}")
set_source_files_properties("${LIE_ROOT}/${numerical_source}" PROPERTIES LANGUAGE HIP)
# The port uses the exact selected original numerical flags; the test's host
# comparison is deliberately not fast-math, so nonfinite checks remain valid.
target_compile_options(${target} PRIVATE
  $<$<COMPILE_LANGUAGE:HIP>:-O3;-ffast-math;-fno-finite-math-only>)
target_include_directories(${target} PRIVATE "${LIE_ROOT}/include" "${GUFO_SOURCE}")
target_compile_definitions(${target} PRIVATE __HIP_PLATFORM_AMD__=1 ENGINE_ENABLE_HIP=1)
target_link_libraries(${target} PRIVATE -Wl,--start-group
  "${LIE_CONTROL_PROVIDER}/src/models/qwen38_flash_next/libgufo_qwen38_flash_next.a"
  "${LIE_CONTROL_PROVIDER}/src/models/qwen38_flash_next/libgufo_qwen38_flash_next_mmq.a"
  "${LIE_CONTROL_PROVIDER}/libgufo_core.a" -Wl,--end-group
  hip::host roc::hipblas roc::hipblaslt roc::rocblas ICU::uc ICU::i18n
  OpenSSL::Crypto PNG::PNG JPEG::JPEG CURL::libcurl Threads::Threads m)
endfunction()
lie_qwen_extraction_fixture(qwen-small-fixture tests/hip/qwen_small_fixture.cpp kernels/hip/qwen_flash/small.hip)
lie_qwen_extraction_fixture(qwen-activations-fixture tests/hip/qwen_activations_fixture.cpp kernels/hip/qwen_flash/activations.hip)
lie_qwen_extraction_fixture(qwen-q8-stage-fixture tests/hip/qwen_q8_stage_fixture.cpp kernels/hip/qwen_flash/q8_stage.hip)
target_sources(qwen-q8-stage-fixture PRIVATE "${LIE_ROOT}/src/models/qwen_stage.c")

lie_qwen_extraction_fixture(qwen-q8-gemm-fixture tests/hip/qwen_q8_gemm_fixture.cpp kernels/hip/qwen_flash/q8_gemm.hip)
target_sources(qwen-q8-gemm-fixture PRIVATE "${LIE_ROOT}/src/models/qwen_gemm.c"
  "${LIE_ROOT}/src/models/qwen_stage.c" "${LIE_ROOT}/kernels/hip/qwen_flash/q8_wave64.hip")
set_source_files_properties("${LIE_ROOT}/kernels/hip/qwen_flash/q8_wave64.hip" PROPERTIES
  LANGUAGE HIP COMPILE_OPTIONS "-mwavefrontsize64")
lie_qwen_extraction_fixture(qwen-f16-projection-fixture tests/hip/qwen_f16_projection_fixture.cpp kernels/hip/qwen_flash/f16_projection.hip)
target_sources(qwen-f16-projection-fixture PRIVATE "${LIE_ROOT}/src/models/qwen_f16_projection.c" "${LIE_ROOT}/src/models/qwen_stage.c")
lie_qwen_extraction_fixture(qwen-matrix-runtime-fixture tests/hip/qwen_matrix_runtime_fixture.cpp kernels/hip/qwen_flash/hc_down_f16.hip)
target_sources(qwen-matrix-runtime-fixture PRIVATE "${LIE_ROOT}/src/matrix_runtime.c"
  "${LIE_ROOT}/src/models/qwen_blas.c" "${LIE_ROOT}/kernels/hip/qwen_flash/matrix_runtime.cpp"
  "${LIE_ROOT}/src/models/qwen_f16_projection.c" "${LIE_ROOT}/kernels/hip/qwen_flash/f16_projection.hip")
lie_qwen_extraction_fixture(qwen-vector-fixture tests/hip/qwen_vector_fixture.cpp kernels/hip/qwen_flash/vector.hip)
target_sources(qwen-vector-fixture PRIVATE "${LIE_ROOT}/src/models/qwen_vector.c" "${LIE_ROOT}/tests/hip/qwen_vector_reference.hip")
set_source_files_properties("${LIE_ROOT}/tests/hip/qwen_vector_reference.hip" PROPERTIES LANGUAGE HIP)

lie_qwen_extraction_fixture(qwen-hc-fixture tests/hip/qwen_hc_fixture.cpp kernels/hip/qwen_flash/hc.hip)
target_sources(qwen-hc-fixture PRIVATE "${LIE_ROOT}/src/models/qwen_hc.c"
  "${LIE_ROOT}/src/models/qwen_token_ops.c"
  "${LIE_ROOT}/src/models/qwen_stage.c" "${LIE_ROOT}/kernels/hip/qwen_flash/activations.hip"
  "${LIE_ROOT}/kernels/hip/qwen_flash/q8_stage.hip")
