<!-- SPDX-License-Identifier: MIT -->
# Source-tile Q8 candidate: host checks

This directory currently contains only host build/contract evidence.
`host-results.json` preserves the initial zero-match CTest invocation;
it is not a test pass. `host-corrected-results.json` records two actual
ASan/UBSan CTest executions per ON/OFF build, all passing. Leak detection
is disabled because the host ptrace environment does not support LSan.
CUDA compilation, lossless byte inversion on device, numerical equivalence
and full-model fixed2048 performance are not yet qualified.

Reference: Spark `qmm_decode.cu::load`, Ntile-major code planes. Candidate:
`q8_decode_layout.cuh::code_block`, GPU packer and all packed Q8 readers.
Scale indexing stays Kgroup-major and arithmetic is unchanged. Qualification
switch is compile-time only and defaults OFF. No throughput claim.
