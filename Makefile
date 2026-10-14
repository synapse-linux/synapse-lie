# SPDX-License-Identifier: MIT
CMAKE ?= cmake
JOBS ?= 2

.DEFAULT_GOAL := help
.PHONY: help spark strix-halo strix-point

SPARK_Q8_K64_DECODE ?= OFF

help:
	@printf '%s\n' 'make spark       Build the native CUDA Qwen engine for DGX Spark (SM 12.1).' 'make spark SPARK_Q8_K64_DECODE=ON  Select the adapted Q8 K64 dense-decode profile.' 'make strix-halo   Build LIE for AMD Strix Halo (gfx1151).' 'make strix-point  Build LIE for AMD Strix Point (gfx1150).' 'JOBS=2 controls application build parallelism; the HIP provider uses one job.'

spark strix-halo strix-point:
	"$(CMAKE)" "-DLIE_BUILD_TARGET=$@" "-DLIE_BUILD_JOBS=$(JOBS)" "-DSPARK_Q8_K64_DECODE=$(SPARK_Q8_K64_DECODE)" -P cmake/BuildTarget.cmake
