<!-- SPDX-License-Identifier: MIT -->
# DeepSeek V4.1 Flash integration

The shared LIE code now admits the official 1017 IQ2_XXS/Q2_K GGUF
catalogue and JoyAI tokenizer. The model metadata owner supplies
15,360 expert source records to the generic SSD expert cache contract.
The owner and inspector read metadata and tensor descriptors only.

The Engram layout follows upstream DS4. Both tables are represented as
disk ranges. The first starts at a host page boundary. The model owner
checks that every other tensor ends before that boundary and that the two
tables do not overlap. Future GPU providers can use the returned limit to
exclude both tables from their main weight mapping.

| Official 1017 Q2 descriptor | Value |
|---|---:|
| File size declared by the distribution | 365,713,686,528 bytes |
| GGUF header and directory | 5,832,704 bytes |
| Tensor descriptors | 1,046 |
| Experts per layer / per token | 384 / 6 |
| Layers | 40 |
| JoyAI vocabulary | 129,280 |
| Start of disk-only Engram region | 162,955,640,832 bytes |
| Encoded bytes in the two Engram tables | 202,758,032,400 bytes |

The inspector ran against a sparse test file containing a 12 MiB range
from the official distribution, with the full logical extent. The prefix
SHA256 was `1a1c5d88c3999db3ab3ddcb2dc6790e05036c0e231b4f933624866e09117bcaa`.
Nine DeepSeek and two shared expert cache tests passed with ASan, UBSan
and LeakSanitizer. The tests use sparse synthetic receipts, CPU arithmetic
oracles and a CPU cache transport. Device execution still needs a provider
that binds the V4.1 attention and compression graph, Engram row retrieval,
routed regions and generated token state into the shared LIE model/session
entry points.

## Source references

On 2026-11-24, the official `antirez/ds4` repository advertised
`refs/heads/main` as its default branch and both `HEAD` and
`refs/heads/main` resolved to `b3f50180ec2c7324892be1f50bc83555ccb8d5e7`,
the same revision used for this intake.
[Official DS4 source at b3f50180](https://github.com/antirez/ds4/tree/b3f50180ec2c7324892be1f50bc83555ccb8d5e7).
Its `ds4.c` describes the Flash configuration and disk-only Engram
layout. The ROCm implementation includes the shared V4.1 device definitions
from `ds4_deepseek41_cuda.cuh`. The IQ2 reference grid and earlier numerical
oracles retain their original attribution to the local
[MIT reference snapshot](../../third_party/ds4-spark-top5/reference/SOURCES.json).
The [official Flash-1017 distribution](https://huggingface.co/antirez/deepseek-v4.1-flash-gguf/tree/9dcee51692e6540f697141fc98b097e3c96492a3)
pins the tested GGUF layout.
