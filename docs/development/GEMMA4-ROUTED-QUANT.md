<!-- SPDX-License-Identifier: MIT -->
# Gemma 4 26B-A4B-it: routed-expert-only quantization

This recipe targets the instruction-tuned 26B-A4B model. Only the experts
selected dynamically by the router are compressed. The shared expert,
attention, router, token embedding, norms and all other fixed tensors retain
their **original BF16 or F32 bytes**. It does not quantize the separate vision,
MTP or dFlash files.

The official BF16 GGUF has 658 tensors. Each of its 30 layers has a fused
`ffn_gate_up_exps.weight` tensor of shape `[2816, 1408, 128]` and a
`ffn_down_exps.weight` tensor of shape `[704, 2816, 128]`. Those are the only
60 tensors selected for conversion. The three ordinary `ffn_gate`, `ffn_up`
and `ffn_down` tensors in each layer implement the shared expert and remain
BF16. The per-expert `ffn_down_exps.scale` remains F32.

| Routed tensor | Proposed type | Why |
| --- | --- | --- |
| Fused gate/up | `IQ2_XXS` | Width 2816 is divisible by its 256-element block; the imatrix is used. |
| Down, smallest candidate | `Q2_0` | Width 704 is divisible by its 64-element block. This converter ignores imatrix weights for Q2_0. |
| Down, quality comparison | `IQ4_NL` | Width 704 is divisible by its 32-element block; the imatrix is used. |

`Q2_K` and `IQ2_XXS` cannot represent the down tensor's 704-wide rows without
changing the model layout, because 704 is not divisible by 256. Padding the
down tensor would require a corresponding runtime change. No such change is
part of this recipe.

The pinned [Unsloth imatrix](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/imatrix_unsloth.gguf_file)
contains 141 chunks and entries for all 60 routed tensors. Six distinct
layer/expert combinations have zero calibration activations: `(0,42)`,
`(0,82)`, `(1,17)`, `(1,126)`, `(2,89)` and `(5,12)`. In pinned llama.cpp,
those entries receive uniform importance weights during quantization. This
permits conversion but leaves their quality unmeasured. The Q2_0 down format
does not use the imatrix even for calibrated experts. Both candidates require
comparison against the original BF16 model before use or publication.

Pinned inputs and numerical converter:

| Input | Revision / commit | SHA-256 |
| --- | --- | --- |
| [ggml-org BF16 main GGUF](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/tree/main) | `bb4531cda34d1ea09d9814959ed4d5833cf2a4c8` | `463c88dbc5f692e812013e6449253eae4cff0fc10fbbd8d0f038d3690f03eb72` |
| [Unsloth imatrix](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/imatrix_unsloth.gguf_file) | `c099eb48e663fd284577b04978a94ffccb261841` | `8065033ecc77d819b6bca2fe1ae5e0b0e63b2ab2cb1221663a7d7265ee7f28e9` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `e60eff95fda7b6e46bf402a8e9f1e86d88ab29c8` | Git commit |

The BF16 main file is 50,505,137,152 bytes. The header-only inspection used
a verified HTTP 206 response containing bytes `0-16777215`, not the complete
weights. The 56,941,536-byte imatrix passed its pinned SHA-256 check. A
header-backed **sparse fixture**, containing no model weights, passed both
upstream `llama-quantize --dry-run` invocations: exactly 30 gate/up and 30
down tensors changed, and no fixed tensor changed. Upstream estimated the
quantized tensor payload at 10,375.67 MiB for Q2_0 down and 12,417.55 MiB
for IQ4_NL down; final GGUF sizes may differ slightly. These are layout checks,
not conversion, numerical quality or inference results. The
[receipt](validation/gemma4-routed-quant-header-2026-10-10.json) records the
exact observations; raw local logs are under `evidence/gemma4-routed-quant/`.

After the coordinated model-I/O and conversion window is admitted, use the
complete BF16 GGUF directly; do not requantize an existing Q4/Q8 file. The
wrapper verifies both input hashes, writes explicit overrides for all 658
tensors, performs an upstream dry-run, quantizes into `.partial`, then checks
names, shapes, types and byte-for-byte preservation of every fixed tensor
before exposing the output and writing its manifest:

```sh
python3 tools/gemma4_routed_quantize.py \
  --input /path/to/gemma-4-26B-A4B-it-BF16.gguf \
  --imatrix /path/to/imatrix_unsloth.gguf_file \
  --llama-src /path/to/pinned-llama.cpp \
  --down-type Q2_0 \
  --output /path/to/gemma-4-26B-A4B-it-IQ2XXS-Q2_0-fixedBF16.gguf
```

Use `--down-type IQ4_NL` and a separate output path for the quality comparison.
The pinned checkout needs `gguf-py` and a built CPU `llama-quantize`; the Python
wrapper uses NumPy from that checkout's existing environment. No runtime
integration is implied: Synapse LIE's current Gufo adapter is Qwen-specific,
so Gemma 4 model loading and numerical kernels need a separate implementation
and qualification. Pinned llama.cpp has a Gemma 4 loader and Q2_0/IQ4_NL
quantizer paths, but a dry-run does not establish that either candidate runs
well on the target GPU.

The matching official [vision projector Q8_0](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/tree/main)
and [MTP Q8_0](https://huggingface.co/ggml-org/gemma-4-26B-A4B-it-GGUF/tree/main)
are separate files. They are not modified by this main-model recipe.
