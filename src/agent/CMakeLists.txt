# SPDX-License-Identifier: MIT
find_package(PkgConfig REQUIRED)
pkg_check_modules(AGENT_JSON REQUIRED IMPORTED_TARGET json-c>=0.16)
pkg_check_modules(AGENT_SQLITE REQUIRED IMPORTED_TARGET sqlite3>=3.35)
pkg_check_modules(AGENT_CURL REQUIRED IMPORTED_TARGET libcurl>=7.85)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
option(LIE_AGENT_SANITIZERS "Instrument lie-agent and its tests with ASan/UBSan" OFF)
option(LIE_AGENT_MDNS "Enable explicit finite discovery through libsynapse-mdns ABI 1" OFF)
if(LIE_AGENT_MDNS)
  pkg_check_modules(AGENT_MDNS REQUIRED IMPORTED_TARGET "synapse-mdns>=0.1.0-alpha.1")
endif()
add_executable(lie-agent-child child_main.c)
target_compile_features(lie-agent-child PRIVATE c_std_17)
target_compile_definitions(lie-agent-child PRIVATE _GNU_SOURCE _POSIX_C_SOURCE=200809L)
target_compile_options(lie-agent-child PRIVATE -Wall -Wextra -Wpedantic -Werror -fno-common)
if(LIE_AGENT_SANITIZERS)
  target_compile_options(lie-agent-child PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(lie-agent-child PRIVATE -fsanitize=address,undefined)
endif()
# Both products retain the same C function-table contract. Each runtime archive
# contains exactly one inference adapter; HTTP for MCP/discovery is independent.
set(lie_agent_common_sources util.c observation.c observer.c discovery.c discovery_mdns.c discovery_probe.c discovery_selection.c store.c lifecycle.c quota.c storage.c reconcile.c context.c compact.c artifact.c backend_host.c child.c process.c runner.c codemode.c mcp.c mcp_stdio.c mcp_http.c mcp_headers.c mcp_subscription.c mcp_data.c mcp_context.c mcp_registry.c registry.c schema.c extensions.c tools.c run.c control.c tmux.c session_owner.c session_cli.c)
function(lie_agent_add_runtime target backend)
  add_library(${target} STATIC ${lie_agent_common_sources})
  add_dependencies(${target} lie-agent-child)
  if(backend STREQUAL "NATIVE")
    if(NOT TARGET lie_runtime)
      message(FATAL_ERROR "NATIVE lie-agent requires the shared LIE core (LIE_BUILD_AGENT=ON)")
    endif()
    target_sources(${target} PRIVATE native_backend.c)
    target_link_libraries(${target} PUBLIC lie_runtime)
    target_compile_definitions(${target} PUBLIC LIE_AGENT_NATIVE=1)
  else()
    target_sources(${target} PRIVATE http_backend.c
      ${PROJECT_SOURCE_DIR}/src/json_parse.c ${PROJECT_SOURCE_DIR}/src/binary64.c ${PROJECT_SOURCE_DIR}/src/text.c)
    target_compile_definitions(${target} PUBLIC LIE_AGENT_NATIVE=0)
  endif()
  target_compile_features(${target} PUBLIC c_std_17)
  target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
  target_include_directories(${target} PRIVATE ${PROJECT_SOURCE_DIR}/third_party/ryu)
  target_compile_definitions(${target} PUBLIC _GNU_SOURCE _POSIX_C_SOURCE=200809L
    LIE_AGENT_HAS_MDNS=$<BOOL:${LIE_AGENT_MDNS}>)
  target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror -fno-common)
  target_link_libraries(${target} PUBLIC PkgConfig::AGENT_JSON PkgConfig::AGENT_SQLITE PkgConfig::AGENT_CURL OpenSSL::Crypto m)
  if(LIE_AGENT_MDNS)
    target_link_libraries(${target} PUBLIC PkgConfig::AGENT_MDNS)
  endif()
  if(LIE_AGENT_SANITIZERS)
    target_compile_options(${target} PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(${target} PUBLIC -fsanitize=address,undefined)
  endif()
endfunction()
lie_agent_add_runtime(lie_agent_runtime "${LIE_AGENT_BACKEND}")
add_executable(lie-agent main.c)
target_link_libraries(lie-agent PRIVATE lie_agent_runtime)
target_compile_options(lie-agent PRIVATE -Wall -Wextra -Wpedantic -Werror)
include(${PROJECT_SOURCE_DIR}/cmake/agent-install.cmake)
if(LIE_AGENT_BACKEND STREQUAL "NATIVE")
  target_link_libraries(lie-agent PRIVATE lie_runtime lie_core)
  if(LIE_GUFO_RUNTIME)
    target_link_libraries(lie-agent PRIVATE lie_gufo)
    set_target_properties(lie-agent PROPERTIES LINKER_LANGUAGE CXX)
  elseif(LIE_GLM53_RUNTIME)
    target_link_libraries(lie-agent PRIVATE lie_glm53_provider)
    set_target_properties(lie-agent PROPERTIES LINKER_LANGUAGE CXX)
  elseif(LIE_CUDA_KERNELS)
    target_link_libraries(lie-agent PRIVATE lie_cuda_qwen4exp_executor)
  else()
    target_sources(lie-agent PRIVATE ${PROJECT_SOURCE_DIR}/src/executor_unavailable.c)
  endif()
endif()
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(lie_agent_remote_cli lie-agent)
  set(lie_agent_test_runtime lie_agent_runtime)
  if(LIE_AGENT_BACKEND STREQUAL "NATIVE")
    lie_agent_add_runtime(lie_agent_remote_test_runtime REMOTE)
    set(lie_agent_test_runtime lie_agent_remote_test_runtime)
    add_executable(test-agent-remote-cli main.c)
    target_link_libraries(test-agent-remote-cli PRIVATE ${lie_agent_test_runtime})
    set(lie_agent_remote_cli test-agent-remote-cli)
  endif()
  if(TARGET lie_runtime)
    add_library(lie_agent_native INTERFACE)
    if(LIE_AGENT_BACKEND STREQUAL "NATIVE")
      target_link_libraries(lie_agent_native INTERFACE lie_agent_runtime)
    else()
      lie_agent_add_runtime(lie_agent_native_test_runtime NATIVE)
      target_link_libraries(lie_agent_native INTERFACE lie_agent_native_test_runtime)
    endif()
  endif()
  add_executable(test-agent-observer ${PROJECT_SOURCE_DIR}/tests/agent/observer_fixture.c)
  target_link_libraries(test-agent-observer PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-observer PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-observer-component COMMAND ${Python3_EXECUTABLE} -B
    ${PROJECT_SOURCE_DIR}/tests/agent/test_observer.py $<TARGET_FILE:test-agent-observer>)
  set_tests_properties(agent-observer-component PROPERTIES TIMEOUT 90
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:symbolize=0;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
  add_test(NAME agent-observer-cli COMMAND ${Python3_EXECUTABLE} -B
    ${PROJECT_SOURCE_DIR}/tests/agent/test_observer_product.py $<TARGET_FILE:${lie_agent_remote_cli}> http)
  set_tests_properties(agent-observer-cli PROPERTIES TIMEOUT 45
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:symbolize=0;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
  add_executable(test-agent-discovery ${PROJECT_SOURCE_DIR}/tests/agent/test_discovery.c)
  target_link_libraries(test-agent-discovery PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-discovery PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-discovery COMMAND test-agent-discovery)
  set_tests_properties(agent-discovery PROPERTIES TIMEOUT 15)
  add_executable(test-agent-discovery-selection ${PROJECT_SOURCE_DIR}/tests/agent/test_discovery_selection.c)
  target_link_libraries(test-agent-discovery-selection PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-discovery-selection PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-discovery-selection COMMAND test-agent-discovery-selection)
  set_tests_properties(agent-discovery-selection PROPERTIES TIMEOUT 15)
  if(LIE_AGENT_MDNS)
    add_test(NAME agent-discovery-sdk-abi COMMAND test-agent-discovery --sdk-abi)
    set_tests_properties(agent-discovery-sdk-abi PROPERTIES TIMEOUT 15)
    add_executable(test-agent-discovery-cli main.c ${PROJECT_SOURCE_DIR}/tests/agent/discovery_fixture.c)
    target_link_libraries(test-agent-discovery-cli PRIVATE ${lie_agent_test_runtime})
    target_link_options(test-agent-discovery-cli PRIVATE -Wl,--wrap=synapse_mdns_api_major -Wl,--wrap=synapse_mdns_browse)
    target_compile_options(test-agent-discovery-cli PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
    add_test(NAME agent-discovery-cli COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_discovery_cli.py $<TARGET_FILE:test-agent-discovery-cli>)
    set_tests_properties(agent-discovery-cli PROPERTIES TIMEOUT 30)
    add_test(NAME agent-discovery-connect COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_discovery_connect.py $<TARGET_FILE:test-agent-discovery-cli>)
    set_tests_properties(agent-discovery-connect PROPERTIES TIMEOUT 45)
  endif()
  add_executable(test-agent-schema ${PROJECT_SOURCE_DIR}/tests/agent/test_schema.c)
  target_link_libraries(test-agent-schema PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-schema PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-schema COMMAND test-agent-schema)
  set_tests_properties(agent-schema PROPERTIES TIMEOUT 15)
  add_executable(test-agent-effect-graph ${PROJECT_SOURCE_DIR}/tests/agent/test_effect_graph.c)
  target_link_libraries(test-agent-effect-graph PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-effect-graph PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-effect-graph COMMAND test-agent-effect-graph)
  set_tests_properties(agent-effect-graph PROPERTIES TIMEOUT 30)
  add_executable(test-agent-callback-groups ${PROJECT_SOURCE_DIR}/tests/agent/test_callback_groups.c)
  target_link_libraries(test-agent-callback-groups PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-callback-groups PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-callback-groups COMMAND test-agent-callback-groups)
  set_tests_properties(agent-callback-groups PROPERTIES TIMEOUT 30)
  add_executable(test-agent-runner ${PROJECT_SOURCE_DIR}/tests/agent/test_runner.c)
  target_link_libraries(test-agent-runner PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-runner PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-runner-protocol COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_runner.py $<TARGET_FILE:test-agent-runner>)
  set_tests_properties(agent-runner-protocol PROPERTIES TIMEOUT 45)
  add_executable(test-agent-mcp ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp.c)
  target_link_libraries(test-agent-mcp PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-mcp PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-mcp-stdio COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_stdio.py $<TARGET_FILE:test-agent-mcp>
    ${PROJECT_SOURCE_DIR}/tests/agent/mcp_stdio_fixture.py)
  set_tests_properties(agent-mcp-stdio PROPERTIES TIMEOUT 60)
  add_test(NAME agent-mcp-http COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_http.py $<TARGET_FILE:test-agent-mcp>)
  set_tests_properties(agent-mcp-http PROPERTIES TIMEOUT 90)
  add_test(NAME agent-mcp-subscription COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_subscription.py $<TARGET_FILE:test-agent-mcp>
    ${PROJECT_SOURCE_DIR}/tests/agent/mcp_subscription_fixture.py)
  set_tests_properties(agent-mcp-subscription PROPERTIES TIMEOUT 120)
  add_executable(test-agent-mcp-live ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_live.c)
  target_link_libraries(test-agent-mcp-live PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-mcp-live PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-mcp-live COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_live.py $<TARGET_FILE:test-agent-mcp-live> component)
  set_tests_properties(agent-mcp-live PROPERTIES TIMEOUT 90)
  add_test(NAME agent-mcp-cache COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_cache.py $<TARGET_FILE:test-agent-mcp-live> component)
  set_tests_properties(agent-mcp-cache PROPERTIES TIMEOUT 90)
  add_test(NAME agent-mcp-discovery COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_discovery.py $<TARGET_FILE:test-agent-mcp-live> component)
  set_tests_properties(agent-mcp-discovery PROPERTIES TIMEOUT 90)
  add_test(NAME agent-mcp-live-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_live_product.py $<TARGET_FILE:${lie_agent_remote_cli}> cli)
  set_tests_properties(agent-mcp-live-cli PROPERTIES TIMEOUT 60)
  add_test(NAME agent-mcp-auth-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_auth_product.py $<TARGET_FILE:${lie_agent_remote_cli}> cli)
  set_tests_properties(agent-mcp-auth-cli PROPERTIES TIMEOUT 90)
  set(LIE_AGENT_MCP_UPSTREAM_MANIFEST "" CACHE FILEPATH "Verified existing MCP SDK qualification payloads; no dependency installation")
  set(LIE_AGENT_MCP_UPSTREAM_PYTHON "" CACHE FILEPATH "Python interpreter with the already available upstream qualification dependencies")
  if(LIE_AGENT_MCP_UPSTREAM_MANIFEST)
    if(NOT EXISTS "${LIE_AGENT_MCP_UPSTREAM_MANIFEST}")
      message(FATAL_ERROR "LIE_AGENT_MCP_UPSTREAM_MANIFEST does not exist")
    endif()
    if(NOT EXISTS "${LIE_AGENT_MCP_UPSTREAM_PYTHON}")
      message(FATAL_ERROR "Set LIE_AGENT_MCP_UPSTREAM_PYTHON to the qualified existing interpreter")
    endif()
    add_test(NAME agent-mcp-upstream-cli COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_upstream.py $<TARGET_FILE:${lie_agent_remote_cli}> cli ${LIE_AGENT_MCP_UPSTREAM_MANIFEST} ${LIE_AGENT_MCP_UPSTREAM_PYTHON})
    set_tests_properties(agent-mcp-upstream-cli PROPERTIES TIMEOUT 120)
  endif()
  set(LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST "" CACHE FILEPATH "Verified existing TypeScript MCP SDK payloads for 2026 qualification")
  set(LIE_AGENT_MCP_NODE_UPSTREAM_NODE "" CACHE FILEPATH "Existing pinned Node for upstream MCP qualification; no installation")
  if(LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST)
    if(NOT EXISTS "${LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST}" OR NOT EXISTS "${LIE_AGENT_MCP_NODE_UPSTREAM_NODE}")
      message(FATAL_ERROR "Set existing LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST and LIE_AGENT_MCP_NODE_UPSTREAM_NODE")
    endif()
    add_test(NAME agent-mcp-node-upstream-cli COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_upstream.py $<TARGET_FILE:${lie_agent_remote_cli}> cli ${LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST} ${LIE_AGENT_MCP_NODE_UPSTREAM_NODE})
    set_tests_properties(agent-mcp-node-upstream-cli PROPERTIES TIMEOUT 120)
  endif()
  add_test(NAME agent-mcp-registry-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_registry.py $<TARGET_FILE:${lie_agent_remote_cli}> cli)
  set_tests_properties(agent-mcp-registry-cli PROPERTIES TIMEOUT 120)
  add_test(NAME agent-mcp-context-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_context.py $<TARGET_FILE:${lie_agent_remote_cli}> cli)
  set_tests_properties(agent-mcp-context-cli PROPERTIES TIMEOUT 120)
  set(LIE_AGENT_NODE_TEST_BINARY "" CACHE FILEPATH "Pinned Node executable for trusted-plugin runner qualification")
  set(LIE_AGENT_TYPESCRIPT_COMPILER "" CACHE FILEPATH "Pinned TypeScript compiler tsc.js; no implicit dependency download")
  set(LIE_AGENT_CODEMODE_RUNTIME_MANIFEST "" CACHE FILEPATH "Verified already available Pi codemode/QuickJS payloads; no installation")
  if(LIE_AGENT_CODEMODE_RUNTIME_MANIFEST)
    if(NOT EXISTS "${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST}" OR NOT EXISTS "${LIE_AGENT_NODE_TEST_BINARY}")
      message(FATAL_ERROR "Codemode qualification requires an existing runtime manifest and pinned Node executable")
    endif()
    add_test(NAME agent-codemode-runner COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_codemode_runner.py $<TARGET_FILE:test-agent-runner>
      ${LIE_AGENT_NODE_TEST_BINARY} ${PROJECT_SOURCE_DIR}/agent-codemode/host.mjs ${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST})
    set_tests_properties(agent-codemode-runner PROPERTIES TIMEOUT 120)
    add_test(NAME agent-codemode-staging COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_codemode_staging.py
      ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST})
    set_tests_properties(agent-codemode-staging PROPERTIES TIMEOUT 120)
    if(LIE_AGENT_TYPESCRIPT_COMPILER)
      add_test(NAME agent-codemode-cli COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_codemode_product.py $<TARGET_FILE:${lie_agent_remote_cli}>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions
        ${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST} cli)
      set_tests_properties(agent-codemode-cli PROPERTIES TIMEOUT 120)
      if(TARGET lie_runtime)
        add_test(NAME agent-codemode-native COMMAND ${Python3_EXECUTABLE}
          ${PROJECT_SOURCE_DIR}/tests/agent/test_codemode_product.py $<TARGET_FILE:test-agent-native-cli>
          ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions
          ${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST} native)
        set_tests_properties(agent-codemode-native PROPERTIES TIMEOUT 60)
      endif()
      if(LIE_AGENT_TMUX_TEST_BINARY)
        add_test(NAME agent-codemode-tmux COMMAND ${Python3_EXECUTABLE}
          ${PROJECT_SOURCE_DIR}/tests/agent/test_codemode_product.py $<TARGET_FILE:${lie_agent_remote_cli}>
          ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions
          ${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST} tmux ${LIE_AGENT_TMUX_TEST_BINARY})
        set_tests_properties(agent-codemode-tmux PROPERTIES TIMEOUT 60)
      endif()
    endif()
  endif()
  if(LIE_AGENT_NODE_TEST_BINARY AND LIE_AGENT_TYPESCRIPT_COMPILER)
    if(NOT EXISTS "${LIE_AGENT_NODE_TEST_BINARY}" OR NOT EXISTS "${LIE_AGENT_TYPESCRIPT_COMPILER}")
      message(FATAL_ERROR "Agent Node/TypeScript qualification paths must exist")
    endif()
    add_test(NAME agent-mcp-registry-sdk COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_sdk.py $<TARGET_FILE:${lie_agent_remote_cli}> sdk
      ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions)
    set_tests_properties(agent-mcp-registry-sdk PROPERTIES TIMEOUT 60)
    add_test(NAME agent-plugin-runner COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_plugin_runner.py $<TARGET_FILE:test-agent-runner>
      ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions)
    set_tests_properties(agent-plugin-runner PROPERTIES TIMEOUT 60)
    add_test(NAME agent-extensions-cli COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_extensions.py $<TARGET_FILE:${lie_agent_remote_cli}>
      ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions cli)
    set_tests_properties(agent-extensions-cli PROPERTIES TIMEOUT 60)
    add_test(NAME agent-sdk-cli COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_sdk_dispatch.py $<TARGET_FILE:${lie_agent_remote_cli}>
      ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions cli)
    set_tests_properties(agent-sdk-cli PROPERTIES TIMEOUT 60)
    add_test(NAME agent-callbacks-cli COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_callbacks.py $<TARGET_FILE:${lie_agent_remote_cli}>
      ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions cli)
    set_tests_properties(agent-callbacks-cli PROPERTIES TIMEOUT 60)
    add_test(NAME agent-callback-sdk-cli COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_callback_sdk.py $<TARGET_FILE:${lie_agent_remote_cli}>
      ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions cli)
    set_tests_properties(agent-callback-sdk-cli PROPERTIES TIMEOUT 60)
  else()
    message(STATUS "Trusted TypeScript runner qualification not configured; LA07 remains open")
  endif()
  add_test(NAME agent-child-lifetime COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_child_lifetime.py $<TARGET_FILE:${lie_agent_remote_cli}>
    ${PROJECT_SOURCE_DIR}/agent-extensions ${LIE_AGENT_NODE_TEST_BINARY})
  set_tests_properties(agent-child-lifetime PROPERTIES TIMEOUT 45)
  add_executable(test-agent-quota ${PROJECT_SOURCE_DIR}/tests/agent/test_quota.c)
  target_link_libraries(test-agent-quota PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-quota PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-quota-store COMMAND test-agent-quota)
  set_tests_properties(agent-quota-store PROPERTIES TIMEOUT 45)
  add_executable(test-agent-storage ${PROJECT_SOURCE_DIR}/tests/agent/test_storage.c)
  target_link_libraries(test-agent-storage PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-storage PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-storage-store COMMAND test-agent-storage)
  set_tests_properties(agent-storage-store PROPERTIES TIMEOUT 45)
  add_test(NAME agent-storage-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_storage_cli.py $<TARGET_FILE:${lie_agent_remote_cli}>)
  set_tests_properties(agent-storage-cli PROPERTIES TIMEOUT 60)
  add_executable(test-agent-lifecycle ${PROJECT_SOURCE_DIR}/tests/agent/test_lifecycle.c)
  target_link_libraries(test-agent-lifecycle PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-lifecycle PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-lifecycle-store COMMAND test-agent-lifecycle)
  set_tests_properties(agent-lifecycle-store PROPERTIES TIMEOUT 45)
  add_test(NAME agent-lifecycle-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_lifecycle_cli.py $<TARGET_FILE:${lie_agent_remote_cli}>)
  set_tests_properties(agent-lifecycle-cli PROPERTIES TIMEOUT 60)
  add_executable(test-agent-artifact ${PROJECT_SOURCE_DIR}/tests/agent/test_artifact.c)
  target_link_libraries(test-agent-artifact PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-artifact PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-artifact-store COMMAND test-agent-artifact)
  set_tests_properties(agent-artifact-store PROPERTIES TIMEOUT 45)
  add_test(NAME agent-artifact-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_artifact_cli.py $<TARGET_FILE:${lie_agent_remote_cli}>)
  set_tests_properties(agent-artifact-cli PROPERTIES TIMEOUT 60)
  add_executable(test-agent-compact ${PROJECT_SOURCE_DIR}/tests/agent/test_compact.c)
  target_link_libraries(test-agent-compact PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-compact PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-compact-store COMMAND test-agent-compact)
  set_tests_properties(agent-compact-store PROPERTIES TIMEOUT 45)
  add_test(NAME agent-compact-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_compact_cli.py $<TARGET_FILE:${lie_agent_remote_cli}>)
  set_tests_properties(agent-compact-cli PROPERTIES TIMEOUT 60)
  add_executable(test-agent-store ${PROJECT_SOURCE_DIR}/tests/agent/test_store.c)
  target_link_libraries(test-agent-store PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-store PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-store COMMAND test-agent-store)
  set_tests_properties(agent-store PROPERTIES TIMEOUT 30)
  add_executable(test-agent-context ${PROJECT_SOURCE_DIR}/tests/agent/test_context.c)
  target_link_libraries(test-agent-context PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-context PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-context-store COMMAND test-agent-context)
  set_tests_properties(agent-context-store PROPERTIES TIMEOUT 30)
  add_test(NAME agent-context-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_context_cli.py $<TARGET_FILE:${lie_agent_remote_cli}>)
  set_tests_properties(agent-context-cli PROPERTIES TIMEOUT 45)
  add_executable(test-agent-reconcile ${PROJECT_SOURCE_DIR}/tests/agent/test_reconcile.c)
  target_link_libraries(test-agent-reconcile PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-reconcile PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-reconcile-store COMMAND test-agent-reconcile)
  set_tests_properties(agent-reconcile-store PROPERTIES TIMEOUT 30)
  add_test(NAME agent-reconcile-cli COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_reconcile_cli.py $<TARGET_FILE:${lie_agent_remote_cli}> $<TARGET_FILE:test-agent-reconcile>)
  set_tests_properties(agent-reconcile-cli PROPERTIES TIMEOUT 45)
  add_executable(test-agent-http ${PROJECT_SOURCE_DIR}/tests/agent/test_http.c)
  target_link_libraries(test-agent-http PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-http PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-http COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_http.py $<TARGET_FILE:test-agent-http>)
  set_tests_properties(agent-http PROPERTIES TIMEOUT 45)
  add_executable(test-agent-tools ${PROJECT_SOURCE_DIR}/tests/agent/test_tools.c)
  target_link_libraries(test-agent-tools PRIVATE ${lie_agent_test_runtime})
  target_compile_options(test-agent-tools PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
  add_test(NAME agent-tools COMMAND test-agent-tools)
  set_tests_properties(agent-tools PROPERTIES TIMEOUT 30)
  add_test(NAME agent-http-loop COMMAND ${Python3_EXECUTABLE}
    ${PROJECT_SOURCE_DIR}/tests/agent/test_run.py $<TARGET_FILE:${lie_agent_remote_cli}>)
  set_tests_properties(agent-http-loop PROPERTIES TIMEOUT 45)
  if(TARGET lie_agent_native)
    add_executable(test-agent-native ${PROJECT_SOURCE_DIR}/tests/agent/test_native.c ${PROJECT_SOURCE_DIR}/tests/agent/native_fixture.c)
    target_include_directories(test-agent-native PRIVATE ${PROJECT_SOURCE_DIR}/tests)
    target_link_libraries(test-agent-native PRIVATE lie_agent_native)
    target_compile_options(test-agent-native PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
    add_test(NAME agent-native-owner COMMAND test-agent-native)
    set_tests_properties(agent-native-owner PROPERTIES TIMEOUT 45)
    add_executable(test-agent-native-cli main.c ${PROJECT_SOURCE_DIR}/tests/agent/native_fixture.c)
    target_include_directories(test-agent-native-cli PRIVATE ${PROJECT_SOURCE_DIR}/tests)
    target_link_libraries(test-agent-native-cli PRIVATE lie_agent_native)
    target_compile_options(test-agent-native-cli PRIVATE -Wall -Wextra -Wpedantic -Werror -UNDEBUG)
    add_test(NAME agent-observer-native COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_observer_product.py $<TARGET_FILE:test-agent-native-cli> native)
    set_tests_properties(agent-observer-native PROPERTIES TIMEOUT 45
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:symbolize=0;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
    add_test(NAME agent-build-backend-sessions COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_backend_sessions.py
      $<TARGET_FILE:${lie_agent_remote_cli}> $<TARGET_FILE:test-agent-native-cli>)
    set_tests_properties(agent-build-backend-sessions PROPERTIES TIMEOUT 30
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
    add_test(NAME agent-native-cli COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_native_cli.py $<TARGET_FILE:test-agent-native-cli> $<TARGET_FILE:${lie_agent_remote_cli}>)
    set_tests_properties(agent-native-cli PROPERTIES TIMEOUT 45)
    add_test(NAME agent-mcp-live-native COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_live_product.py $<TARGET_FILE:test-agent-native-cli> native)
    set_tests_properties(agent-mcp-live-native PROPERTIES TIMEOUT 45)
    add_test(NAME agent-mcp-auth-native COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_auth_product.py $<TARGET_FILE:test-agent-native-cli> native)
    set_tests_properties(agent-mcp-auth-native PROPERTIES TIMEOUT 90)
    if(LIE_AGENT_MCP_UPSTREAM_MANIFEST)
      add_test(NAME agent-mcp-upstream-native COMMAND ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_upstream.py $<TARGET_FILE:test-agent-native-cli> native ${LIE_AGENT_MCP_UPSTREAM_MANIFEST} ${LIE_AGENT_MCP_UPSTREAM_PYTHON})
      set_tests_properties(agent-mcp-upstream-native PROPERTIES TIMEOUT 60)
    endif()
    if(LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST)
      add_test(NAME agent-mcp-node-upstream-native COMMAND ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_upstream.py $<TARGET_FILE:test-agent-native-cli> native ${LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST} ${LIE_AGENT_MCP_NODE_UPSTREAM_NODE})
      set_tests_properties(agent-mcp-node-upstream-native PROPERTIES TIMEOUT 60)
    endif()
    if(TEST agent-extensions-cli)
      add_test(NAME agent-extensions-native COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_extensions.py $<TARGET_FILE:test-agent-native-cli>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions native)
      set_tests_properties(agent-extensions-native PROPERTIES TIMEOUT 60)
      add_test(NAME agent-sdk-native COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_sdk_dispatch.py $<TARGET_FILE:test-agent-native-cli>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions native)
      set_tests_properties(agent-sdk-native PROPERTIES TIMEOUT 60)
      add_test(NAME agent-callbacks-native COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_callbacks.py $<TARGET_FILE:test-agent-native-cli>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions native)
      set_tests_properties(agent-callbacks-native PROPERTIES TIMEOUT 60)
      add_test(NAME agent-callback-sdk-native COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_callback_sdk.py $<TARGET_FILE:test-agent-native-cli>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions native)
      set_tests_properties(agent-callback-sdk-native PROPERTIES TIMEOUT 60)
      add_test(NAME agent-mcp-registry-native COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_sdk.py $<TARGET_FILE:test-agent-native-cli> native
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions)
      set_tests_properties(agent-mcp-registry-native PROPERTIES TIMEOUT 60)
      add_test(NAME agent-mcp-context-native COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_context.py $<TARGET_FILE:test-agent-native-cli> native)
      set_tests_properties(agent-mcp-context-native PROPERTIES TIMEOUT 45)
    endif()
    add_test(NAME agent-compact-native COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_compact_native.py $<TARGET_FILE:test-agent-native-cli>)
    set_tests_properties(agent-compact-native PROPERTIES TIMEOUT 60)
    add_test(NAME agent-artifact-native COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_artifact_native.py $<TARGET_FILE:test-agent-native-cli>)
    set_tests_properties(agent-artifact-native PROPERTIES TIMEOUT 60)
  endif()
  set(LIE_AGENT_TMUX_TEST_BINARY "" CACHE FILEPATH "tmux executable for real persistent-session CPU qualification")
  if(LIE_AGENT_TMUX_TEST_BINARY)
    add_test(NAME agent-observer-tmux COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_observer_product.py $<TARGET_FILE:${lie_agent_remote_cli}> tmux ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-observer-tmux PROPERTIES TIMEOUT 60
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:symbolize=0;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
    if(LIE_AGENT_MDNS)
      add_test(NAME agent-discovery-connect-tmux COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_discovery_connect.py $<TARGET_FILE:test-agent-discovery-cli>
        ${LIE_AGENT_TMUX_TEST_BINARY})
      set_tests_properties(agent-discovery-connect-tmux PROPERTIES TIMEOUT 60)
    endif()
    if(LIE_AGENT_MCP_UPSTREAM_MANIFEST)
      add_test(NAME agent-mcp-upstream-tmux COMMAND ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_upstream.py $<TARGET_FILE:${lie_agent_remote_cli}> tmux ${LIE_AGENT_TMUX_TEST_BINARY} ${LIE_AGENT_MCP_UPSTREAM_MANIFEST} ${LIE_AGENT_MCP_UPSTREAM_PYTHON})
      set_tests_properties(agent-mcp-upstream-tmux PROPERTIES TIMEOUT 60)
    endif()
    if(LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST)
      add_test(NAME agent-mcp-node-upstream-tmux COMMAND ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_upstream.py $<TARGET_FILE:${lie_agent_remote_cli}> tmux ${LIE_AGENT_TMUX_TEST_BINARY} ${LIE_AGENT_MCP_NODE_UPSTREAM_MANIFEST} ${LIE_AGENT_MCP_NODE_UPSTREAM_NODE})
      set_tests_properties(agent-mcp-node-upstream-tmux PROPERTIES TIMEOUT 60)
    endif()
    add_test(NAME agent-mcp-live-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_live_product.py $<TARGET_FILE:${lie_agent_remote_cli}> tmux ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-mcp-live-tmux PROPERTIES TIMEOUT 60)
    add_test(NAME agent-mcp-auth-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_auth_product.py $<TARGET_FILE:${lie_agent_remote_cli}> tmux ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-mcp-auth-tmux PROPERTIES TIMEOUT 90)
    add_test(NAME agent-mcp-registry-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_registry.py $<TARGET_FILE:${lie_agent_remote_cli}> tmux ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-mcp-registry-tmux PROPERTIES TIMEOUT 45)
    add_test(NAME agent-mcp-context-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_mcp_context.py $<TARGET_FILE:${lie_agent_remote_cli}> tmux ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-mcp-context-tmux PROPERTIES TIMEOUT 45)
    if(NOT EXISTS "${LIE_AGENT_TMUX_TEST_BINARY}")
      message(FATAL_ERROR "LIE_AGENT_TMUX_TEST_BINARY does not exist")
    endif()
    add_test(NAME agent-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_tmux.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-tmux PROPERTIES TIMEOUT 60)
    if(TEST agent-extensions-cli)
      set(lie_agent_extension_context_args $<TARGET_FILE:${lie_agent_remote_cli}>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${LIE_AGENT_TMUX_TEST_BINARY})
      if(TARGET test-agent-native-cli)
        list(APPEND lie_agent_extension_context_args native)
      endif()
      add_test(NAME agent-extension-context COMMAND ${Python3_EXECUTABLE} -B
        ${PROJECT_SOURCE_DIR}/tests/agent/test_extension_context.py ${lie_agent_extension_context_args})
      set_tests_properties(agent-extension-context PROPERTIES TIMEOUT 120)
      add_test(NAME agent-extensions-tmux COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_extensions.py $<TARGET_FILE:${lie_agent_remote_cli}>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions tmux ${LIE_AGENT_TMUX_TEST_BINARY})
      set_tests_properties(agent-extensions-tmux PROPERTIES TIMEOUT 60)
      add_test(NAME agent-sdk-tmux COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_sdk_dispatch.py $<TARGET_FILE:${lie_agent_remote_cli}>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions tmux ${LIE_AGENT_TMUX_TEST_BINARY})
      set_tests_properties(agent-sdk-tmux PROPERTIES TIMEOUT 60)
      add_test(NAME agent-callbacks-tmux COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_callbacks.py $<TARGET_FILE:${lie_agent_remote_cli}>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions tmux ${LIE_AGENT_TMUX_TEST_BINARY})
      set_tests_properties(agent-callbacks-tmux PROPERTIES TIMEOUT 60)
      add_test(NAME agent-callback-sdk-tmux COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_callback_sdk.py $<TARGET_FILE:${lie_agent_remote_cli}>
        ${LIE_AGENT_NODE_TEST_BINARY} ${LIE_AGENT_TYPESCRIPT_COMPILER} ${PROJECT_SOURCE_DIR}/agent-extensions tmux ${LIE_AGENT_TMUX_TEST_BINARY})
      set_tests_properties(agent-callback-sdk-tmux PROPERTIES TIMEOUT 60)
    endif()
    add_test(NAME agent-tmux-environment COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_tmux_environment.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-tmux-environment PROPERTIES TIMEOUT 60)
    add_test(NAME agent-tmux-input COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_tmux_input.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-tmux-input PROPERTIES TIMEOUT 60)
    add_test(NAME agent-storage-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_storage_cli.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-storage-tmux PROPERTIES TIMEOUT 60)
    add_test(NAME agent-lifecycle-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_lifecycle_cli.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-lifecycle-tmux PROPERTIES TIMEOUT 60)
    add_test(NAME agent-artifact-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_artifact_cli.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-artifact-tmux PROPERTIES TIMEOUT 60)
    add_test(NAME agent-compact-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_compact_cli.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-compact-tmux PROPERTIES TIMEOUT 60)
    add_test(NAME agent-context-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_context_cli.py $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-context-tmux PROPERTIES TIMEOUT 45)
    add_test(NAME agent-reconcile-tmux COMMAND ${Python3_EXECUTABLE}
      ${PROJECT_SOURCE_DIR}/tests/agent/test_reconcile_cli.py $<TARGET_FILE:${lie_agent_remote_cli}> $<TARGET_FILE:test-agent-reconcile> ${LIE_AGENT_TMUX_TEST_BINARY})
    set_tests_properties(agent-reconcile-tmux PROPERTIES TIMEOUT 60)
    if(TARGET test-agent-native-cli)
      add_test(NAME agent-native-tmux COMMAND ${Python3_EXECUTABLE}
        ${PROJECT_SOURCE_DIR}/tests/agent/test_native_cli.py $<TARGET_FILE:test-agent-native-cli> $<TARGET_FILE:${lie_agent_remote_cli}> ${LIE_AGENT_TMUX_TEST_BINARY})
      set_tests_properties(agent-native-tmux PROPERTIES TIMEOUT 60)
    endif()
  else()
    message(STATUS "Real tmux qualification not configured; G07 remains open")
  endif()
  set(lie_agent_package_test_args "${PROJECT_BINARY_DIR}")
  if(LIE_AGENT_TMUX_TEST_BINARY)
    list(APPEND lie_agent_package_test_args --tmux "${LIE_AGENT_TMUX_TEST_BINARY}")
  endif()
  if(LIE_AGENT_PACKAGE_EXTENSIONS OR LIE_AGENT_PACKAGE_CODEMODE)
    list(APPEND lie_agent_package_test_args --node "${LIE_AGENT_NODE_BINARY}")
  endif()
  if(LIE_AGENT_MDNS)
    foreach(library_dir IN LISTS AGENT_MDNS_LIBRARY_DIRS)
      list(APPEND lie_agent_package_test_args --library-dir "${library_dir}")
    endforeach()
  endif()
  add_test(NAME agent-release-assemble COMMAND ${Python3_EXECUTABLE} -B
    ${PROJECT_SOURCE_DIR}/tests/agent/test_release_assemble.py)
  set_tests_properties(agent-release-assemble PROPERTIES TIMEOUT 30)
  if(LIE_AGENT_BACKEND STREQUAL "NATIVE")
    add_test(NAME agent-package COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_native_package.py ${PROJECT_BINARY_DIR})
  else()
    add_test(NAME agent-package COMMAND ${Python3_EXECUTABLE} -B
      ${PROJECT_SOURCE_DIR}/tests/agent/test_package.py ${lie_agent_package_test_args})
  endif()
  add_test(NAME agent-build-backend COMMAND ${Python3_EXECUTABLE} -B
    ${PROJECT_SOURCE_DIR}/tests/agent/test_build_backend.py $<TARGET_FILE:lie-agent> ${LIE_AGENT_BACKEND})
  set_tests_properties(agent-build-backend PROPERTIES TIMEOUT 30
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
  set(lie_agent_notice_test_args "${PROJECT_SOURCE_DIR}" --cmake "${CMAKE_COMMAND}")
  if(mdns_license)
    list(APPEND lie_agent_notice_test_args --mdns-license "${mdns_license}")
  endif()
  if(LIE_GUFO_RUNTIME)
    list(APPEND lie_agent_notice_test_args --gufo-source "${GUFO_SOURCE}")
  endif()
  add_test(NAME agent-package-notices COMMAND ${Python3_EXECUTABLE} -B
    ${PROJECT_SOURCE_DIR}/tests/agent/test_package_notices.py ${lie_agent_notice_test_args})
  set_tests_properties(agent-package-notices PROPERTIES TIMEOUT 120)
  set_tests_properties(agent-package PROPERTIES TIMEOUT 120
    ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1:symbolize=0;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
  if(LIE_AGENT_SANITIZERS)
    set_tests_properties(agent-schema agent-runner-protocol agent-store agent-quota-store agent-storage-store agent-storage-cli agent-lifecycle-store agent-lifecycle-cli agent-artifact-store agent-artifact-cli agent-compact-store agent-compact-cli agent-context-store agent-context-cli agent-reconcile-store agent-reconcile-cli agent-http agent-tools agent-http-loop PROPERTIES
      ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
    if(TEST agent-plugin-runner)
      set_tests_properties(agent-plugin-runner PROPERTIES
        ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
    endif()
    foreach(extension_test agent-discovery agent-discovery-sdk-abi agent-discovery-cli agent-discovery-selection agent-discovery-connect agent-discovery-connect-tmux agent-codemode-runner agent-codemode-cli agent-codemode-native agent-codemode-tmux agent-extensions-cli agent-extensions-native agent-extensions-tmux agent-extension-context
        agent-mcp-stdio agent-mcp-http agent-mcp-subscription agent-mcp-live agent-mcp-cache agent-mcp-discovery agent-mcp-live-cli agent-mcp-live-native agent-mcp-live-tmux
        agent-mcp-upstream-cli agent-mcp-upstream-native agent-mcp-upstream-tmux
        agent-mcp-node-upstream-cli agent-mcp-node-upstream-native agent-mcp-node-upstream-tmux
        agent-mcp-registry-cli agent-mcp-registry-sdk agent-mcp-registry-tmux agent-mcp-registry-native
        agent-mcp-context-cli agent-mcp-context-native agent-mcp-context-tmux
        agent-mcp-auth-cli agent-mcp-auth-native agent-mcp-auth-tmux)
      if(TEST ${extension_test})
        set_tests_properties(${extension_test} PROPERTIES
          ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
      endif()
    endforeach()
    if(LIE_AGENT_TMUX_TEST_BINARY)
      set_tests_properties(agent-tmux agent-tmux-environment agent-tmux-input agent-storage-tmux agent-lifecycle-tmux agent-artifact-tmux agent-compact-tmux agent-context-tmux agent-reconcile-tmux PROPERTIES
        ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
    endif()
    if(TARGET test-agent-native)
      set_tests_properties(agent-native-owner agent-native-cli agent-compact-native agent-artifact-native PROPERTIES
        ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
      if(LIE_AGENT_TMUX_TEST_BINARY)
        set_tests_properties(agent-native-tmux PROPERTIES
          ENVIRONMENT "ASAN_OPTIONS=detect_leaks=1:halt_on_error=1;UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1")
      endif()
    endif()
  endif()
endif()
