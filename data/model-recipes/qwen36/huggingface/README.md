---
license: apache-2.0
base_model: Qwen/Qwen3.6-35B-A3B
library_name: gguf
pipeline_tag: text-generation
tags:
  - gguf
  - quantized
  - qwen3.6
  - moe
  - iq2_xxs
  - q2_k
  - q8_0
---

# Qwen3.6-35B-A3B — routed-expert IQ2_XXS/Q2_K GGUF

This repository contains an **experimental, independently quantized main model**
derived from [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B).
The direct input was the [ggml-org BF16 GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/blob/baec3ebee244827cda0f4557eafa8b28f7545fa6/Qwen3.6-35B-A3B-BF16.gguf),
not another quantized file. The base model is licensed under Apache 2.0; a copy
of the license is included here.

The 40-layer model uses `IQ2_XXS` for routed expert gate and up tensors (80
tensors), `Q2_K` for routed expert down tensors (40), and `Q8_0` for 312 other
tensors, including shared experts where quantization is supported. The remaining
301 tensors are `F32`. No non-routed tensor is quantized below Q8. The layout
follows the precision-placement idea of
[antirez's DeepSeek recipe](https://github.com/antirez/ds4/blob/main/gguf-tools/README.md#convert-deepseek-v41-flash),
but the converter used here is pinned upstream llama.cpp; byte-identical output
with the DS4 converter is not claimed.

| File | Size | SHA-256 |
| --- | ---: | --- |
| `Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf` | 11,737,315,584 bytes (10.93 GiB) | `7d7125c3a94ea7f82c603e33fd5a858048871ec59ebead6f19f33ff68c1f14ff` |

The output was audited against all 733 input tensors for names, shapes and
precision. The 40 `ffn_gate_inp_shexp` tensors were flattened from `[2048, 1]`
to `[2048]` by the upstream quantizer; their F32 data remained byte-exact.
These checks establish file integrity and tensor placement. **Inference quality,
runtime compatibility and performance have not yet been qualified.**

## Reproducibility

| Input/tool | Pinned revision | SHA-256 where applicable |
| --- | --- | --- |
| [ggml-org BF16 GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF) | `baec3ebee244827cda0f4557eafa8b28f7545fa6` | `2f33e1b02728bf63bde20fb675f734fd4e1e67f0f13aeeb92045f93f3512c9cf` |
| [Unsloth calibration imatrix](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/blob/a483e9e6cbd595906af30beda3187c2663a1118c/imatrix_unsloth.gguf_file) | `a483e9e6cbd595906af30beda3187c2663a1118c` | `1ff7ed0501e6abe596ffe0be0d6756d15a433358ba7537e4dd75ca9084a2bed2` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `e60eff95fda7b6e46bf402a8e9f1e86d88ab29c8` | Git commit |

The imatrix reports 76 calibration chunks. Conversion used pinned llama.cpp
with explicit per-tensor overrides, followed by an independent tensor-layout
audit. The machine-readable conversion record is `quantization.json`;
`SHA256SUMS` checks the GGUF payload.

## Optional official companion files

The upstream GGUF repository provides an
[MTP Q8_0 sidecar](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/blob/main/mtp-Qwen3.6-35B-A3B-Q8_0.gguf)
for runtimes that support speculative decoding and a
[vision projector Q8_0](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/blob/main/mmproj-Qwen3.6-35B-A3B-Q8_0.gguf)
for runtimes that support image input. Download these files unchanged from
ggml-org when needed; **neither needs to be quantized again**. This repository
contains only the compressed main GGUF, not the sidecars. Their use with this
main GGUF in Synapse LIE has not yet been qualified.
