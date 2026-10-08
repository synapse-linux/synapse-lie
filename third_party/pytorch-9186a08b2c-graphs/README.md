<!-- SPDX-License-Identifier: MIT -->
# Pinned original graph lifecycle reference

Official PyTorch source at `9186a08b2c12b534aa935ca92e3f94834939c06a`, fetched
independently from `pytorch/pytorch`. `provenance.json` records exact original
URLs, byte lengths and SHA-256 for unmodified `torch/cuda/graphs.py`,
`aten/src/ATen/cuda/CUDAGraph.cpp` and `LICENSE`. Original BSD-3-Clause and
included notices remain authoritative. These files are retained references;
none is compiled, installed or linked into LIE.

Shared first-party C17 context/control and private allocation ownership use
the native lifecycle algorithms with opaque SDK handles. The numerical ports,
frozen TensorFold path/recipe and existing caching reference are unchanged.
Installed SDK/artifact and numerical/performance acceptance remain deferred.
