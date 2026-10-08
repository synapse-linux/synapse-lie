<!-- SPDX-License-Identifier: MIT -->
# Original CUDA mean control source

Official PyTorch source pin: `9186a08b2c12b534aa935ca92e3f94834939c06a`.
`manifest.json` preserves the independently fetched ReduceMomentKernel.cu URL,
whole-source bytes and SHA256. LICENSE is copied byte-for-byte from the existing
independently retained source at the same pin; upstream code retains BSD3.

Original F32 mean uses separate F32 cast before MeanOps, original contiguous
ReduceOp geometry and F32 output-count/element-count factor. The complete
MeanOps definition is already retained in the candidates SharedReduceOps.h;
the new private reduce_mean_pinned.cuh carries that body without altering the
previous complete ReduceOp. No Torch runtime/dependency is installed.

This is source/provenance only: no configuration, compilation, test, installed
SDK/model execution, numerical identity or performance acceptance is implied.
