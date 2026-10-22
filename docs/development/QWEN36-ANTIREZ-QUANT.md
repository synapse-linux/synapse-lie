<!-- SPDX-License-Identifier: MIT -->
# Qwen3.6-35B-A3B routed-expert quantization

This is an offline conversion recipe. It does not use a LIE server or a GPU.
The main model is quantized from the original BF16 GGUF in one pass; it is not
requantized from a smaller GGUF. Its 40 trunk layers each contain three routed
expert tensors. Gate and up use IQ2_XXS with a calibrated importance matrix;
down uses Q2_K. Attention, shared experts, embeddings, output and all other
non-routed tensors use Q8_0 where quantization is supported, otherwise the
original BF16/F32 precision. The validator rejects any non-routed tensor below
Q8 and checks every routed tensor's exact type and shape.

This follows the *precision layout* of antirez's [DeepSeek V4.1 recipe](https://github.com/antirez/ds4/blob/main/gguf-tools/README.md#convert-deepseek-v41-flash).
The numerical converter here is pinned upstream llama.cpp, so byte-identical
output with the DS4 converter is not claimed. Qwen3.6's expert down width is
512, divisible by Q2_K's 256-element block; the Qwen3.8 padded-down layout is
not needed. Quality and LIE runtime support must be measured separately.

Pinned inputs:

| Input | Revision | SHA-256 |
| --- | --- | --- |
| [ggml-org BF16 GGUF](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/blob/main/Qwen3.6-35B-A3B-BF16.gguf) | `baec3ebee244827cda0f4557eafa8b28f7545fa6` | `2f33e1b02728bf63bde20fb675f734fd4e1e67f0f13aeeb92045f93f3512c9cf` |
| [Unsloth calibration imatrix](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/blob/main/imatrix_unsloth.gguf_file) | `a483e9e6cbd595906af30beda3187c2663a1118c` | `1ff7ed0501e6abe596ffe0be0d6756d15a433358ba7537e4dd75ca9084a2bed2` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `e60eff95fda7b6e46bf402a8e9f1e86d88ab29c8` | Git commit |

The recipe uses Python's standard library plus NumPy and `gguf-py` from that
same llama.cpp checkout. The model's GGUF metadata names its architecture
`qwen35moe`; the upstream [Qwen configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json)
lists 40 layers and 256 routed experts. A different checkpoint or imatrix is
rejected, rather than silently quantized.

The local Synapse Download Manager can verify the pinned BF16 size and SHA-256
before fetching it. With the current SDM build, `--to` is the **complete output
filename**, not a directory. Give it a private state directory and use
`--foreground` when the conversion should wait for the download:

```sh
sdm get 'https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/resolve/baec3ebee244827cda0f4557eafa8b28f7545fa6/Qwen3.6-35B-A3B-BF16.gguf' \
  --to /path/to/Qwen3.6-35B-A3B-BF16.gguf \
  --state-dir run/sdm-state --foreground
```

An interrupted SDM transfer resumes from its own `.sdm.part` file; SDM cannot
interpret aria2's segmented `.aria2` control file. The worktree's one-off BF16
download uses aria2 because its parallel transfer was faster on `.155`.
With SDM `0.4.0-alpha.1`, a resumed vision-sidecar partial failed final SHA-256:
15 consecutive bytes at offset 134,712,019 differed from a verified fresh
download. SDM correctly rejected that partial. A fresh SDM download of the
614,194,304-byte vision Q8_0 file passed the pinned SHA-256. The failed partial
was removed after its offset, bytes and hashes were recorded under local
`evidence/qwen36-sdm-vision-20261010/`.

Build the quantizer in an independently fetched llama.cpp checkout at the pin:

```sh
git clone https://github.com/ggml-org/llama.cpp .deps/llama.cpp
git -C .deps/llama.cpp checkout e60eff95fda7b6e46bf402a8e9f1e86d88ab29c8
cmake -S .deps/llama.cpp -B .deps/llama.cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_HIP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build .deps/llama.cpp/build --target llama-quantize -j 8
```

Download the pinned BF16 GGUF and imatrix to separate files. Allow about
65 GiB for the BF16 input and additional space for the output. Then execute:

```sh
python3 tools/qwen36_antirez_quantize.py \
  --input /path/to/Qwen3.6-35B-A3B-BF16.gguf \
  --imatrix /path/to/imatrix_unsloth.gguf_file \
  --output run/models/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf
```

The wrapper verifies both SHA-256 digests, imatrix coverage and model layout;
runs the upstream quantizer's dry-run; then converts to a `.partial` file. It
audits names, dimensions and precision before renaming the result to the final
path. It writes a manifest, generated type-override file and full dry-run and
conversion logs next to the output. The manifest records the output SHA-256 and
the counts of each actual GGUF tensor type. For an audit without conversion,
use `--audit-only` with the same inputs and an existing output.

Upstream llama.cpp flattens `blk.*.ffn_gate_inp_shexp.weight` from `[2048, 1]`
to `[2048]` in the output. The audit permits this only for those 40 F32
tensors, with byte-exact data; every other shape change still fails. If a
conversion finishes but the final audit is interrupted, inspect the retained
`.partial` and logs, then use `--finalize-existing-partial` with the same
inputs and output path. This reruns the audit and output hash without repeating
the quantization. `--skip-source-hash` is valid only after the pinned BF16 hash
has already been checked separately.

The isolated `.155` conversion completed on 2026-10-10. The BF16 source
passed SHA-256 verification before conversion, and the final audit passed for
all 733 tensors:

| Result | Value |
| --- | --- |
| Output | `run/models/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf` |
| Durable `.155` copy | `/run/media/paperboy/models/models/gguf/ggml-org/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8.gguf` |
| Size | 11,737,315,584 bytes (about 10.93 GiB) |
| SHA-256 | `7d7125c3a94ea7f82c603e33fd5a858048871ec59ebead6f19f33ff68c1f14ff` |
| Routed gate/up | 80 `IQ2_XXS` tensors |
| Routed down | 40 `Q2_K` tensors |
| Other tensors | 312 `Q8_0`, 301 `F32` |
| Singleton reshapes | 40 F32 tensors, byte-exact |
| Imatrix | 76 calibration chunks |

The conversion checkpoint records a local artifact; it is not a remote
publication receipt. This audit establishes
the tensor layout and file integrity; numerical quality, runtime support and
performance have not yet been qualified.
The worktree output path is a symlink to the SHA-256-verified USB copy; the
manifest is stored beside the model on the USB and in `run/models/`.

## Retained Hugging Face staging files

The original worktree also contains
`run/hf-upload/Qwen3.6-35B-A3B-IQ2XXS-Q2K-Q8-GGUF/`. Its four small
publication files are retained verbatim under
[`data/model-recipes/qwen36/huggingface/`](../../data/model-recipes/qwen36/huggingface/):
the model card `README.md`, original model `LICENSE` (Apache 2.0),
`quantization.json` and `SHA256SUMS`. The
[provenance record](../../data/model-recipes/qwen36/provenance.json) identifies
their source and checksums. The GGUF symlink, weights and Hugging Face cache
are separate local artifacts and are not included in this metadata bundle.

No dedicated upload script was found in the worktree's scripts or Qwen
conversion records. These staging files describe the prepared model package;
their presence does not establish the current state of a remote repository.
`run/hf-sidecars/` contains only a local cache, with no additional publication
files recovered in this integration. Keep the official companion-file policy
below when reusing the main-model card.

The BF16 main GGUF does not include the separate MTP or vision projection
files. The matching official [MTP Q8_0](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/blob/main/mtp-Qwen3.6-35B-A3B-Q8_0.gguf)
and [vision projection Q8_0](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/blob/main/mmproj-Qwen3.6-35B-A3B-Q8_0.gguf)
are distinct sidecars. They are not quantized by this recipe or implied by its
main-model output. At the same ggml-org revision, the MTP Q8_0 sidecar has
SHA-256 `f6cb995fab78e7284097b2e13508e8daad4ffc6a747b433aef399f4e48524b5a`
and the vision Q8_0 sidecar has SHA-256
`904cbf8c8e876220066ab3bf676c7efa40f3da372276fdaf8b01d2fb2a37a51d`.
