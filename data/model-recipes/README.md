<!-- SPDX-License-Identifier: MIT -->
# Offline model recipes

The conversion wrappers are first-party MIT tools. They use the independently
fetched llama.cpp converter at the revision recorded in each recipe; upstream
code and dependencies keep their licenses. Conversion and heavyweight model
I/O remain subject to the [coordination protocol](../../docs/COORDINATION.md).

- [Gemma 4 26B-A4B-it recipe](../../docs/development/GEMMA4-ROUTED-QUANT.md)
  and [wrapper](../../tools/gemma4_routed_quantize.py): quantize routed experts
  while preserving fixed BF16/F32 tensors byte for byte.
- [Qwen3.6-35B-A3B recipe](../../docs/development/QWEN36-ANTIREZ-QUANT.md)
  and [wrapper](../../tools/qwen36_antirez_quantize.py): routed IQ2_XXS/Q2_K,
  with other tensors at Q8 or higher precision.

## Qwen Hugging Face package metadata

The [model card](qwen36/huggingface/README.md),
[Apache 2.0 model license](qwen36/huggingface/LICENSE),
[quantization record](qwen36/huggingface/quantization.json) and
[payload checksum](qwen36/huggingface/SHA256SUMS) are unchanged copies from
the Qwen worktree's local Hugging Face staging directory. Their
[provenance](qwen36/provenance.json) records the original branch/checkpoint
and checksums of these small files. The license describes the derived model;
it does not replace the MIT license on the conversion wrappers.

This bundle contains metadata only. It neither includes the GGUF payload nor
establishes remote publication, inference quality or runtime compatibility.

## CPU policy checks

Run `python3 -B tests/test_quantization_recipes.py -v` from the repository root.
The optional `LIE_LEGACY_PYTHON_TESTS=ON` CTest composition also registers
`quantization-recipes-cpu`. NumPy enables the calibration-data checks; that
test is explicitly skipped if NumPy is absent. Actual conversion additionally
requires gguf-py and the quantizer from the recorded llama.cpp revision.

Tests use tiny synthetic headers and readers, with no original model weights,
conversion, downloads or GPU work. They verify routed/fixed precision rules,
header rejection, duplicate tensor rejection, complete fixed-tensor byte
comparisons, singleton reshape rules, calibration checks, existing-output
protection, subprocess failure reporting and publication metadata consistency.
