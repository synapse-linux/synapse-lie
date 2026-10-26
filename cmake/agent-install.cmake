# SPDX-License-Identifier: MIT
include(GNUInstallDirs)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/src/agent/agent.h")
file(STRINGS "${PROJECT_SOURCE_DIR}/src/agent/agent.h" lie_agent_version_line
  REGEX "^#define LA_VERSION ")
string(REGEX MATCH "\"([^\"]+)\"" lie_agent_version_match "${lie_agent_version_line}")
set(LIE_AGENT_PACKAGE_VERSION "${CMAKE_MATCH_1}")
if(NOT LIE_AGENT_PACKAGE_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+[-a-zA-Z0-9.]*$")
  message(FATAL_ERROR "Cannot identify lie-agent package version")
endif()
foreach(directory CMAKE_INSTALL_BINDIR CMAKE_INSTALL_DATADIR CMAKE_INSTALL_DOCDIR CMAKE_INSTALL_MANDIR)
  if(IS_ABSOLUTE "${${directory}}" OR "${${directory}}" MATCHES "(^|/)\\.\\.(/|$)")
    message(FATAL_ERROR "lie-agent packages require relative install directories: ${directory}")
  endif()
endforeach()
set(lie_agent_data "${CMAKE_INSTALL_DATADIR}/lie-agent")
set(lie_agent_docs "${CMAKE_INSTALL_DATADIR}/doc/lie-agent")
set(lie_agent_native_json false)
set(lie_agent_gufo_json false)
set(lie_agent_mdns_json false)
set(lie_agent_sanitizers_json false)
option(LIE_AGENT_PACKAGE_EXTENSIONS "Build/install the trusted TypeScript SDK and compiled reference plugins" OFF)
option(LIE_AGENT_PACKAGE_CODEMODE "Stage/install existing pinned codemode payloads with reviewed notices" OFF)
set(LIE_AGENT_NODE_BINARY "" CACHE FILEPATH "Existing pinned Node executable for extension package builds; no download")
set(LIE_AGENT_TYPESCRIPT_COMPILER "" CACHE FILEPATH "Existing pinned tsc.js for extension package builds; no download")
set(LIE_AGENT_CODEMODE_RUNTIME_MANIFEST "" CACHE FILEPATH "Verified existing codemode payloads for qualification/offline packaging")
set(lie_agent_extensions_json false)
set(lie_agent_codemode_json false)
if(LIE_AGENT_PACKAGE_EXTENSIONS)
  set(lie_agent_extensions_json true)
endif()
if(LIE_AGENT_PACKAGE_CODEMODE)
  set(lie_agent_codemode_json true)
endif()
if(LIE_AGENT_BACKEND STREQUAL "NATIVE")
  set(lie_agent_native_json true)
endif()
if(LIE_AGENT_BACKEND STREQUAL "NATIVE" AND LIE_GUFO_RUNTIME)
  set(lie_agent_gufo_json true)
endif()
if(LIE_AGENT_MDNS)
  set(lie_agent_mdns_json true)
endif()
if(LIE_AGENT_SANITIZERS OR LIE_SANITIZERS)
  set(lie_agent_sanitizers_json true)
endif()
configure_file("${PROJECT_SOURCE_DIR}/packaging/agent/build.json.in"
  "${CMAKE_CURRENT_BINARY_DIR}/package-build.json" @ONLY)
install(TARGETS lie-agent lie-agent-child RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
  COMPONENT lie-agent-base)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/package-build.json"
  DESTINATION "${lie_agent_data}" RENAME build.json COMPONENT lie-agent-base)
install(FILES "${PROJECT_SOURCE_DIR}/LICENSE"
  DESTINATION "${lie_agent_docs}/licenses" COMPONENT lie-agent-base)
include("${PROJECT_SOURCE_DIR}/cmake/agent-notices.cmake")
install(FILES "${PROJECT_SOURCE_DIR}/packaging/agent/NOTICES.md"
  "${PROJECT_SOURCE_DIR}/packaging/agent/INSTALL.md"
  "${PROJECT_SOURCE_DIR}/packaging/agent/USAGE.md"
  "${PROJECT_SOURCE_DIR}/packaging/agent/CODEMODE.md"
  DESTINATION "${lie_agent_docs}" COMPONENT lie-agent-base)
install(FILES "${PROJECT_SOURCE_DIR}/packaging/agent/lie-agent.1"
  DESTINATION "${CMAKE_INSTALL_MANDIR}/man1" COMPONENT lie-agent-base)
install(FILES "${PROJECT_SOURCE_DIR}/packaging/agent/mcp.example.json"
  DESTINATION "${lie_agent_data}/examples" COMPONENT lie-agent-base)

set(lie_agent_package_components lie-agent-base)
if(LIE_AGENT_PACKAGE_EXTENSIONS)
  if(NOT EXISTS "${LIE_AGENT_NODE_BINARY}" OR NOT EXISTS "${LIE_AGENT_TYPESCRIPT_COMPILER}")
    message(FATAL_ERROR "Extension packaging requires LIE_AGENT_NODE_BINARY and LIE_AGENT_TYPESCRIPT_COMPILER")
  endif()
  set(lie_agent_extension_output "${CMAKE_CURRENT_BINARY_DIR}/extensions-package")
  file(GLOB_RECURSE lie_agent_extension_sources CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/agent-extensions/*.ts" "${PROJECT_SOURCE_DIR}/agent-extensions/*.json"
    "${PROJECT_SOURCE_DIR}/agent-extensions/*.mjs")
  add_custom_command(OUTPUT "${lie_agent_extension_output}/build.stamp"
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${lie_agent_extension_output}"
    COMMAND "${LIE_AGENT_NODE_BINARY}" "${PROJECT_SOURCE_DIR}/agent-extensions/build.mjs"
      "${LIE_AGENT_TYPESCRIPT_COMPILER}" "${lie_agent_extension_output}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${lie_agent_extension_output}/build.stamp"
    DEPENDS ${lie_agent_extension_sources} "${LIE_AGENT_TYPESCRIPT_COMPILER}"
    VERBATIM)
  add_custom_target(lie-agent-extensions ALL DEPENDS "${lie_agent_extension_output}/build.stamp")
  install(CODE "if(NOT EXISTS \"${lie_agent_extension_output}/build.stamp\")\nmessage(FATAL_ERROR \"Build lie-agent-extensions before installing its component\")\nendif()"
    COMPONENT lie-agent-extensions)
  install(FILES "${PROJECT_SOURCE_DIR}/agent-extensions/runner.mjs"
    "${PROJECT_SOURCE_DIR}/agent-extensions/runtime.json"
    "${PROJECT_SOURCE_DIR}/agent-extensions/package.json"
    "${PROJECT_SOURCE_DIR}/agent-extensions/package-lock.json"
    DESTINATION "${lie_agent_data}/extensions" COMPONENT lie-agent-extensions)
  install(DIRECTORY "${lie_agent_extension_output}/"
    DESTINATION "${lie_agent_data}/extensions/compiled" COMPONENT lie-agent-extensions
    PATTERN build.stamp EXCLUDE)
  install(FILES "${PROJECT_SOURCE_DIR}/packaging/agent/plugins.example.json"
    DESTINATION "${lie_agent_data}/examples" COMPONENT lie-agent-extensions)
  install(FILES "${PROJECT_SOURCE_DIR}/LICENSE"
    DESTINATION "${lie_agent_docs}/licenses" COMPONENT lie-agent-extensions)
  list(APPEND lie_agent_package_components lie-agent-extensions)
endif()
if(LIE_AGENT_PACKAGE_CODEMODE)
  if(NOT EXISTS "${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST}")
    message(FATAL_ERROR "Codemode packaging requires LIE_AGENT_CODEMODE_RUNTIME_MANIFEST")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(lie_agent_codemode_output "${CMAKE_CURRENT_BINARY_DIR}/codemode-package")
  file(GLOB_RECURSE lie_agent_codemode_notices CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/third_party/agent-codemode-notices/*")
  file(GLOB lie_agent_codemode_sources CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/agent-codemode/*.mjs"
    "${PROJECT_SOURCE_DIR}/agent-codemode/*.json")
  add_custom_command(OUTPUT "${lie_agent_codemode_output}/build.stamp"
    COMMAND "${CMAKE_COMMAND}" -E rm -rf "${lie_agent_codemode_output}"
    COMMAND "${Python3_EXECUTABLE}" -B "${PROJECT_SOURCE_DIR}/tools/agent-codemode-stage.py"
      --manifest "${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST}"
      --notices "${PROJECT_SOURCE_DIR}/third_party/agent-codemode-notices/sources.json"
      --output "${lie_agent_codemode_output}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${lie_agent_codemode_output}/build.stamp"
    DEPENDS "${LIE_AGENT_CODEMODE_RUNTIME_MANIFEST}" ${lie_agent_codemode_sources}
      ${lie_agent_codemode_notices} "${PROJECT_SOURCE_DIR}/tools/agent-codemode-stage.py" "${PROJECT_SOURCE_DIR}/LICENSE"
    VERBATIM)
  add_custom_target(lie-agent-codemode ALL DEPENDS "${lie_agent_codemode_output}/build.stamp")
  install(CODE "if(NOT EXISTS \"${lie_agent_codemode_output}/build.stamp\")\nmessage(FATAL_ERROR \"Build lie-agent-codemode before installing its component\")\nendif()"
    COMPONENT lie-agent-codemode)
  install(DIRECTORY "${lie_agent_codemode_output}/" DESTINATION "${lie_agent_data}/codemode"
    COMPONENT lie-agent-codemode PATTERN build.stamp EXCLUDE)
  install(FILES "${PROJECT_SOURCE_DIR}/packaging/agent/CODEMODE.md"
    DESTINATION "${lie_agent_docs}" COMPONENT lie-agent-codemode)
  list(APPEND lie_agent_package_components lie-agent-codemode)
endif()

# Archive generation only; no host installation, dependency provisioning or publication.
set(CPACK_PACKAGE_NAME lie-agent)
set(CPACK_PACKAGE_VENDOR "Synapse Linux")
set(CPACK_PACKAGE_DESCRIPTION_SUMMARY "C17 terminal agent development candidate")
set(CPACK_PACKAGE_VERSION "${LIE_AGENT_PACKAGE_VERSION}")
set(CPACK_PACKAGE_VERSION_MAJOR 0)
set(CPACK_PACKAGE_VERSION_MINOR 1)
set(CPACK_PACKAGE_VERSION_PATCH 0)
set(CPACK_GENERATOR TGZ)
set(CPACK_SOURCE_GENERATOR "")
set(CPACK_COMPONENTS_ALL ${lie_agent_package_components})
set(CPACK_ARCHIVE_COMPONENT_INSTALL ON)
set(CPACK_COMPONENTS_GROUPING IGNORE)
set(CPACK_INCLUDE_TOPLEVEL_DIRECTORY OFF)
set(CPACK_PACKAGING_INSTALL_PREFIX /)
set(CPACK_PACKAGE_CHECKSUM SHA256)
set(CPACK_PACKAGE_FILE_NAME "lie-agent-${LIE_AGENT_PACKAGE_VERSION}-${CMAKE_SYSTEM_NAME}-${CMAKE_SYSTEM_PROCESSOR}-${LIE_AGENT_BACKEND}")
include(CPack)
