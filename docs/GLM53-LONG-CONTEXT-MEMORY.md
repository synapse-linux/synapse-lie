<!-- SPDX-License-Identifier: MIT -->
# GLM original-model long-context memory envelope

This is an offline source audit, not a memory-fit test. The current session
maps the complete 96,505,816,384-byte original GGUF read-only and calls
`hipHostRegisterMapped` on that entire range. Tensor bindings are views of
the resulting device pointer. Persistent state and batched workspace are
separate `hipMalloc` allocations; each such allocation is zeroed at session
open. The state plan omits some smaller live buffers and host/runtime costs.

| Context capacity | Persistent state | Batch workspace | GGUF file + these two plans |
| ---: | ---: | ---: | ---: |
| 16K | 349,447,168 B | 2,783,761,156 B | 92.796 GiB |
| 128K | 1,722,491,904 B | 3,018,642,180 B | 94.294 GiB |
| 256K | 3,291,685,888 B | 3,287,077,636 B | 96.005 GiB |
| 1M | 12,706,849,792 B | 4,897,690,372 B | 106.274 GiB |

At 1M, the score matrix alone is 2 GiB: the planner reserves a full
2,048-query by 262,144-pool F32 matrix before the first token. This equals
the current per-buffer allocation limit. The index score and selection
kernels use a capacity-based row stride, so reducing the allocation in
isolation would make their indexing invalid. The remaining workspace is
about 2.56 GiB; the dominant growing persistent component is the 11-layer
latent cache. The score buffer is allocated and zeroed at session open even
when the next prefill chunk is far below the 1M frontier.

The read-only .157 Q2 R6 admission snapshot reported 131,001,516 kB of
physical memory (124.933 GiB). Subtracting the three nominal byte counts
above leaves 18.659 GiB at 1M. That difference is **not usable headroom**:
the calculation does not establish how the mapped and registered file is
charged, which memory domain backs `hipMalloc`, or how much the driver,
page cache, other processes, one-token buffers and host staging require.
It does not prove that original-model 1M context fits or performs well.

The next admitted GLM run should record peak host and device allocation
while opening the unchanged model at the agreed 128K and 256K capacities.
Only after those points fit should a 1M session-open probe be considered.
If the score matrix is material, a [query-tiled score backing](GLM53-INDEX-SCORE-TILING.md)
can reduce its allocation while retaining the current capacity stride and
numerical kernel bodies. That requires a joint C17 planner and GPU
orchestration change: all score/preview/threshold/refinement/selection stages
must complete per tile, while the original full-batch key maximum and
selector strategy remain fixed. It still calculates every score cell and
adds launches. Exact causal, numerical and lifetime validation is required.

[Exact source hashes and arithmetic](../config/glm53-long-context-memory-budget-audit.json),
[existing CPU workspace probe](../evidence/glm53-index-long-context-layout-r1.json),
[index work analysis](GLM53-INDEX-WMMA-BOUND.md).
