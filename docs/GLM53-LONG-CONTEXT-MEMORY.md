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

The table's 256K row means **capacity 262,144**, which cannot hold a full
262,144-token prompt plus TG128. At the benchmark's required capacity
**262,272**, the original GGUF catalog directly reports 3,293,218,304 bytes
of planned persistent AR state. The tested C17 batch planner reports
3,287,339,780 bytes of 2K-chunk workspace, including 537,133,056 bytes
(512.25 MiB) of index scores. The unchanged 96,505,816,384-byte GGUF plus
these two plans totals about **96.007 GiB** nominally; registration,
allocator/runtime overhead, other live buffers and copies remain excluded.
The model stat identity was unchanged by both catalog-only probes, and no
payload or GPU access occurred. This row is resource geometry, not a
memory-fit or throughput result.
[Original-catalog state receipt](../evidence/glm53-original-catalog-256k-capacity-r1/receipt.json),
[exact-capacity planner fixture](../evidence/glm53-256k-capacity-local-r2/receipt.json).

Twenty-one retained `.155` preflight snapshots from earlier in this boot reported
`MemAvailable` between **112,799,375,360** and **114,071,670,784 bytes**
before their GLM windows. The exact 256K benchmark envelope above sums to
**103,086,374,468 bytes**, 9.713–10.985 GB below those historical values by
simple subtraction. This is not allocatable GPU headroom: the snapshots are
from earlier windows, `MemAvailable` includes reclaimable cache, the file
mapping and registration may be charged differently, and HIP/runtime and
other buffers are excluded. A fresh `.155` admission must observe current
memory and then measure the actual 128K session before attempting 256K.
[All 21 pinned snapshots and arithmetic](../config/glm53-155-256k-historical-memory-audit.json).

With the default-OFF candidate disabled, at 1M the score matrix alone is 2 GiB: the planner reserves a full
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
An experimental default-OFF [query-tiled score backing](GLM53-INDEX-SCORE-TILING.md)
now plans a 512 MiB score buffer at 1M while retaining the capacity stride
and compiled numerical kernel bodies. It can use either the retained F32
scorer or the separate WMMA/bounded-refinement candidate. C17 tile offsets
and HIP orchestration keep the full-batch selector strategy fixed; WMMA also
keeps its full-batch key maximum. It still
calculates every score cell and adds launches. The table above is the
unchanged control envelope; no candidate full-model fit or rate is measured.
Exact causal, numerical and lifetime GPU validation remains required.

[Exact source hashes and arithmetic](../config/glm53-long-context-memory-budget-audit.json),
[existing CPU workspace probe](../evidence/glm53-index-long-context-layout-r1.json),
[index work analysis](GLM53-INDEX-WMMA-BOUND.md).
