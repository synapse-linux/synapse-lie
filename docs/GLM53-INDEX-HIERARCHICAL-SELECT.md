<!-- SPDX-License-Identifier: MIT -->
# GLM long-context hierarchical index selection audit

This is an offline design for the opt-in WMMA plus exact-refinement path,
not an implemented kernel or a measured speedup. The current selector keeps
keys resident through 32,768 pooled rows, then streams scores for both the
approximate preview and final top-512. At 256K it can reread every finite
score up to 68 times across those two selectors if all radix digits are
visited. The actual digit count, cache traffic and selector time at 256K
have not been measured.

A possible exact replacement partitions the visible score row into blocks
of 16,384 pools. One CTA per query and partition finds its local top-512
using the existing finite signed-score/lower-ID order. A second CTA merges
the local winners into the global top-512. At the maximum supported 1M
context, there are 16 partitions and at most 8,192 candidate keys per
query, within the size of the current resident radix specialization. Every
element omitted from its partition's top-512 has 512 elements ranked ahead
of it in that partition; it therefore cannot enter the global top-512.
This argument includes equal finite scores because the packed key uses the
original pool ID to break ties. The merge must retain that global ID.

The existing nonfinite fallback is a separate requirement. Each local CTA
must write a partition flag; the merge CTA ORs those flags per query.
Preview then writes
the current sentinel so exact refinement scans every score; final selection
uses the original scalar strict-comparison path. Local selection must not
mark winners `-Inf`; only the final global selection may perform the current
destructive marking. Partial partitions and causal rows beyond a query's
visible prefix need invalid padding, while the selected buffer must still
contain the same 2,048 selected IDs and up to three tail IDs.

The local candidate list can occupy the existing `GB_EXPERT` workspace
*after* WMMA scoring finishes reading its packed queries and *before* sparse
latent attention reuses that workspace. Exact refinement reads the original
F32 query, pooled keys, scores and thresholds, not `GB_EXPERT`. For a full
2K chunk, the current planner reserves at least 256 MiB in `GB_EXPERT`.
The candidate keys plus one four-byte flag per partition would use 32.031
MiB at 256K capacity and 128.125 MiB at 1M capacity. This is a lifetime
and capacity argument from source, not a GPU alias or memory-fit test.

Across the 128K-to-256K prompt suffix, a 16K-row design could request one
F32 score read per pool if its local CTA combines finite checking and key
packing from that load, plus one 64-bit candidate-key write/read per selector. For two
selectors that is 649.61 GB of source-level score/key traffic, versus the
current finite streaming path's 19.28 TB *worst-case* score-read bound.
The latter assumes all 16 radix digits, and either path may benefit from
cache. The candidate also raises CTA count from 2,048 to as many as 10,240
per selector/layer/chunk at 256K and adds one launch per selector. None of
these counts predicts elapsed time. In particular, a local 16K radix CTA
may be expensive despite fewer global score rereads.

The next admitted original-model long-context diagnostic should first time
preview, exact refinement and final selection separately at the agreed
256K point and count actual radix iterations. If selection is material,
compare a standalone same-input hierarchical component against the existing
streaming selector, requiring byte-identical selected IDs and destructively
marked scores across finite ties, signed zero, causal tails and nonfinite
cases before any complete-model trial. This does not change the canonical
token sequence or add a replacement benchmark point.

[Arithmetic, source hashes and workspace limits](../config/glm53-index-hierarchical-selector-audit.json),
[current dual-selector bound](GLM53-INDEX-WMMA-BOUND.md),
[saved selector component evidence](../evidence/glm53-index-topk-boundary-static-r1.json).
