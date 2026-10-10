# SPDX-License-Identifier: MIT
# Compile the retained existing first-party benchmark without altering its
# workload, timing, reactive core, reports or qualified source snapshot.
set(glm_bench_core "${LIE_ROOT}/.deps/glm53-lie-bench-core")
file(READ "${LIE_ROOT}/config/glm53-lie-bench-source.json" glm_bench_manifest)
string(JSON glm_bench_count LENGTH "${glm_bench_manifest}" files)
math(EXPR glm_bench_last "${glm_bench_count}-1")
foreach(i RANGE 0 ${glm_bench_last})
  string(JSON name MEMBER "${glm_bench_manifest}" files ${i})
  string(JSON expected GET "${glm_bench_manifest}" files "${name}")
  file(SHA256 "${glm_bench_core}/${name}" actual)
  if(NOT actual STREQUAL expected)
    message(FATAL_ERROR "Frozen existing LIE benchmark source differs: ${name}")
  endif()
endforeach()
include("${CMAKE_CURRENT_LIST_DIR}/PatchFrozenBenchChunk.cmake")
set(glm_bench_main_source "${CMAKE_CURRENT_BINARY_DIR}/generated/lie-bench-chunk.c")
lie_glm53_patch_frozen_bench_chunk(
  "${glm_bench_core}/tools/lie-bench.c" "${glm_bench_main_source}")
set(glm_bench_core_source "${CMAKE_CURRENT_BINARY_DIR}/generated/core-bench-chunk.c")
lie_glm53_patch_frozen_core_chunk(
  "${glm_bench_core}/tools/core-bench.c" "${glm_bench_core_source}")
set(glm_bench_worker_source "${CMAKE_CURRENT_BINARY_DIR}/generated/core-worker-chunk.c")
lie_glm53_patch_frozen_worker_chunk(
  "${glm_bench_core}/src/worker.c" "${glm_bench_worker_source}")
set(LIE_CORE_ONLY ON CACHE BOOL "" FORCE)
set(LIE_GUFO_RUNTIME OFF CACHE BOOL "" FORCE)
set(LIE_GUFO_HEADER_CHECK OFF CACHE BOOL "" FORCE)
# Both the frozen CLI and shared worker gate admission with LIE_MTP. The
# provider's implemented ABI is unreachable if only its archive is linked.
# Enabling support still requires --model-mtp at runtime; AR remains AR.
set(LIE_MTP "${LIE_GLM53_MTP}" CACHE BOOL "" FORCE)
set(LIE_VISION OFF CACHE BOOL "" FORCE)
set(LIE_KVC_INTERCHANGE OFF CACHE BOOL "" FORCE)
set(LIE_DS4_RUNTIME_CACHE OFF CACHE BOOL "" FORCE)
set(LIE_BUILD_ID glm53-owned-existing-bench CACHE STRING "" FORCE)
if(LIE_GLM53_QWEN_PROJECTIONS)
  set(LIE_BUILD_ID glm53-qwen-q8_1-projection-candidate CACHE STRING "" FORCE)
endif()
if(LIE_GLM53_GPU_SCOPES)
  set(LIE_BUILD_ID glm53-gpu-scope-candidate CACHE STRING "" FORCE)
endif()
if(LIE_GLM53_BATCH_PREFILL)
  set(LIE_BUILD_ID glm53-qwen-mmq-layer-prefill-candidate CACHE STRING "" FORCE)
endif()
if(LIE_GLM53_KYOJIN_KDA)
  set(LIE_BUILD_ID glm53-kyojin-kda-chunk-candidate CACHE STRING "" FORCE)
endif()
if(LIE_GLM53_BF16_MATRIX)
  set(LIE_BUILD_ID glm53-bf16-matrix-prefill-candidate CACHE STRING "" FORCE)
endif()
if(LIE_GLM53_ROUTER_MATRIX)
  set(LIE_BUILD_ID glm53-f32-router-matrix-prefill-candidate CACHE STRING "" FORCE)
endif()
if(LIE_GLM53_INDEX_WMMA)
  set(LIE_BUILD_ID glm53-index-wmma16-prefill-candidate CACHE STRING "" FORCE)
endif()
if(LIE_GLM53_GREEDY_DECODE)
  set(LIE_BUILD_ID glm53-gpu-greedy-decode-candidate CACHE STRING "" FORCE)
endif()
set(glm_bench_saved_testing "${BUILD_TESTING}")
set(BUILD_TESTING OFF)
add_subdirectory("${glm_bench_core}" existing-core EXCLUDE_FROM_ALL)
get_target_property(glm_core_sources lie_core SOURCES)
set(glm_core_sources_without_worker)
set(glm_worker_source_replaced OFF)
foreach(glm_core_source IN LISTS glm_core_sources)
  if(glm_core_source STREQUAL "src/worker.c" OR glm_core_source MATCHES "/src/worker.c$")
    set(glm_worker_source_replaced ON)
  else()
    list(APPEND glm_core_sources_without_worker "${glm_core_source}")
  endif()
endforeach()
if(NOT glm_worker_source_replaced)
  message(FATAL_ERROR "Frozen lie_core worker source target entry no longer matches")
endif()
list(APPEND glm_core_sources_without_worker "${glm_bench_worker_source}")
set_property(TARGET lie_core PROPERTY SOURCES "${glm_core_sources_without_worker}")
target_include_directories(lie_core PRIVATE "${glm_bench_core}/src")
target_compile_definitions(lie_core PRIVATE
  LIE_GLM53_PREFILL_CHUNK4096=$<BOOL:${LIE_GLM53_PREFILL_CHUNK4096}>)
set(BUILD_TESTING "${glm_bench_saved_testing}")
pkg_check_modules(GLM_BENCH_JSON REQUIRED IMPORTED_TARGET json-c)
pkg_check_modules(GLM_BENCH_CURL REQUIRED IMPORTED_TARGET libcurl)
find_package(PNG REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
add_library(lie_glm53_provider STATIC "${LIE_ROOT}/src/models/glm53/executor.c"
  "${LIE_ROOT}/src/models/glm53/capabilities.c")
target_include_directories(lie_glm53_provider PRIVATE "${glm_bench_core}/include")
target_link_libraries(lie_glm53_provider PUBLIC lie_glm53_executor)
add_library(lie_glm53_bench_native STATIC
  "${glm_bench_core}/tools/native/common.c"
  "${glm_bench_core}/tools/native/http_transport.c"
  "${glm_bench_core}/tools/native/http_bench.c"
  "${glm_bench_core}/tools/native/ssd_bench.c"
  "${glm_bench_core}/tools/native/report.c"
  "${glm_bench_core}/tools/native/plot.c")
target_include_directories(lie_glm53_bench_native PUBLIC "${glm_bench_core}/tools/native")
target_compile_definitions(lie_glm53_bench_native PRIVATE _POSIX_C_SOURCE=200809L)
target_link_libraries(lie_glm53_bench_native PUBLIC PkgConfig::GLM_BENCH_JSON
  PkgConfig::GLM_BENCH_CURL OpenSSL::Crypto PNG::PNG Threads::Threads m)
set_source_files_properties("${glm_bench_main_source}" PROPERTIES
  COMPILE_DEFINITIONS main=lie_glm53_frozen_bench_main)
add_executable(synapse-lie-bench "${LIE_ROOT}/tools/glm53_bench_quality.c"
  "${glm_bench_main_source}"
  "${glm_bench_core_source}" "${glm_bench_core}/tools/state-bench.c")
target_include_directories(synapse-lie-bench PRIVATE "${glm_bench_core}/tools")
target_compile_definitions(synapse-lie-bench PRIVATE _POSIX_C_SOURCE=200809L
  LIE_BUILD_ID="${LIE_BUILD_ID}" LIE_MTP=$<BOOL:${LIE_GLM53_MTP}> LIE_VISION=0
  LIE_GLM53_PREFILL_CHUNK4096=$<BOOL:${LIE_GLM53_PREFILL_CHUNK4096}>)
target_link_libraries(synapse-lie-bench PRIVATE lie_core lie_glm53_provider
  lie_glm53_bench_native)
