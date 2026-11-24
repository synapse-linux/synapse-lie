# SPDX-License-Identifier: MIT
# R797: exact ordered DEFINES and FLAGS from the original native vector edge.
# Original Ninja-v7 command hash: 84ab2eeedae0c2a7; retained object SHA256:
# a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa.
# Include/source/output locations necessarily differ for the directly composed
# private entry. Actual emitted metadata/ISA and numerics remain required.
set(LIE_GENERIC_Q8_NATIVE_DEFINITIONS
  ENGINE_ENABLE_HIP=1 HIPBLASLT_USE_ROCROLLER LIE_ATTENTION_DISPATCH_STATS=1
  LIE_C17_ROW_READER=1 LIE_C17_SAMPLING=1 LIE_DIRECTIONAL_STEERING=1
  LIE_LONG_CONTEXT_WMMA=1 LIE_QWEN_Q2_FORMATS=1 LIE_QWEN_Q2_OPTIMIZED=1
  LIE_VISION_WEIGHT_DECODE=1 QFN_ROCM_BUILD=1 USE_PROF_API=1
  __HIP_PLATFORM_AMD__=1 __HIP_ROCclr__=1
  LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC=0 LIE_QWEN_Q8_K_COOPERATIVE_ENABLED=1)
set(LIE_GENERIC_Q8_NATIVE_OPTIONS
  -include chrono -O2 -g -DNDEBUG -std=c++20 --offload-arch=gfx1151 -O3
  -ffast-math -fno-finite-math-only -Wno-unused-command-line-argument -DWITH_GZFILEOP)
