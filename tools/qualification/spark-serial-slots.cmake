# SPDX-License-Identifier: MIT
# Pass as CMAKE_PROJECT_synapse_lie_INCLUDE in an isolated qualification
# tree only. The alternate filename prevents mistaking this for release C1.
function(lie_qualify_spark_serial_slots)
  if(NOT LIE_CUDA_KERNELS OR NOT LIE_TARGET_PLATFORM STREQUAL "dgx-spark" OR LIE_CORE_ONLY)
    message(FATAL_ERROR "Serial slot qualification requires the full Spark CUDA build")
  endif()
  target_sources(synapse-lie-bench PRIVATE tools/qualification/spark-serial-slots.c)
  target_link_options(synapse-lie-bench PRIVATE "LINKER:--wrap=lie_backend_open_batch")
  set_target_properties(synapse-lie-bench PROPERTIES OUTPUT_NAME spark-serial-slots)
endfunction()
cmake_language(DEFER CALL lie_qualify_spark_serial_slots)
