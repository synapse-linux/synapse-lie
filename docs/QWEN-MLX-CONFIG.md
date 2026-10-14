# C17 Qwen MLX checkpoint configuration

`include/lie/qwen_mlx.h` exposes typed model facts for the existing
`qwen4_exp` / `qwen4_exp_text` affine4/group32 checkpoint. The model reader is
independent of HTTP and the numerical provider, and builds in the headless C17
composition. A parsed MTP or vision field means the architecture is described;
it does not advertise those executor capabilities.

`lie_qwen_mlx_config_parse` accepts bounded config bytes plus optional generation
bytes and publishes a complete value struct only after successful validation.
`lie_qwen_mlx_config_load` reads both JSON files through the weight index's pinned
directory. Missing files and malformed or unsupported settings fail explicitly.
The immutable shard index remains alive for later matrix bindings and reads.

| Model group | Preserved/validated facts |
| --- | --- |
| Text | Hidden/vocabulary/context sizes, per-layer attention kind, RMS epsilon, untied embeddings, BF16 dtype |
| Attention/RoPE | Q/KV heads, head dimension, theta, partial factor, interleaving and three mRoPE sections; section sum matches rotary dimension |
| DeltaNet | Key/value heads and dimensions, convolution taps, FP32 recurrent dtype, integral head ratios |
| MoE/hyper-connections | Expert/top-k counts, shared/routed widths, stream count and low-rank width; affine-compatible matrix dimensions |
| QSA | Indexer Q/KV heads, dimension, selection budget and compression ratio |
| PLE | Sorted zero-based injection layers converted from one-based IDs, embedding/tap sizes, ngram parameters, shard count, text EOS |
| Generation | Root/text stop IDs, then generation stop IDs, deduplicated in first-seen order and checked against vocabulary |
| MTP | Layer count consistency, full-attention layer kinds, hybrid mode, shared embeddings and MTP rotary theta |
| Vision | Tower geometry, GELU variant, image/video/boundary IDs and projection width; currently no deepstack indexes |

Both quantization declarations, when supplied, must specify affine 4-bit groups
of 32; contradictory declarations are rejected. The optional missing ngram seed
uses 1234, matching the pinned reference mapping. Context is a checkpoint fact,
not an admission decision or a claim that a larger request fits memory. Future
context extension needs separate rotary/numerical and capacity qualification.

The private parser caps each input at 1 MiB, nodes at 4096, nesting at 32, decoded
keys at 511 bytes and decoded strings at 4095 bytes. It validates UTF-8/escapes,
checks duplicate decoded keys at every depth (including ignored metadata), and
rejects embedded NUL, malformed JSON, nonfinite/out-of-range numbers and trailing
input. Floating values use an owned `C` numeric locale without changing process
locale. Required integer fields use exact unsigned-integer syntax, not floating
conversions. Configuration-specific bounds cap layers at 128, PLE sites and stop
IDs at 16, and geometry before model allocation. Unknown informational fields are
syntactically validated but not exposed as execution behavior.

The field mapping follows the actual checkpoint and the already audited
TensorFold `Config.read` at pin `191188075bca56a7c71074a79375eb4c1cb22e1c`;
the C parser, lifetime handling and validation are first-party. The fixture
`tests/fixtures/qwen-mlx-config.json` is a reserialized copy of factual config
metadata from the read-only snapshot audit, not model weights or runtime code.
Snapshot: `Vontra/Qwen3.8-Flash-Next-MLX-4bit-MTP` at
`dadefa8066e3be900a0d148d0f5a2f4eb1cf6534`; original config SHA-256:
`4efd5f41c47e8de9f55c678df4a237cbbc78e4d517dad42a906889f7d94f79a2`.

Native ARM64 Debug and ASan/UBSan checks pass 7/7. The separate sanitized C probe
opens the actual `.158` snapshot and reports 48 layers, 2560 hidden size, 262144
context, 64 rotary dimensions, one MTP layer, 27 vision layers and two stop IDs.
All 3747 tensors have a validated index/header membership. No weight payload,
GPU context, forward pass or benchmark was run in this increment. See the
[receipt](benchmarks/2026-10-02/dgx-index/verification.json) and
[weight-reader contract](WEIGHTS.md) for bytes, identities and remaining work.
