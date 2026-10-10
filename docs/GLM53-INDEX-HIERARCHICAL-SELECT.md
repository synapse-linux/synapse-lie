<!-- SPDX-License-Identifier: MIT -->
# GLM long-context hierarchical index selection audit

This is an offline design for the opt-in WMMA plus exact-refinement path,
not an implemented kernel or a measured speedup. The current selector keeps
keys resident through 32,768 pooled rows, then streams scores for both the
approximate preview and final top-512. At 256K it can reread every finite
score up to 68 times across those two selectors if all radix digits are
visited. The actual digit count and cache traffic remain unmeasured. A later
original-model 256K kernel trace measures both selectors together at
19.892 s, only 1.308% of its prefill GPU span; this bounds any selector-only
speedup in that run.

The retained `.157` r3 control executable exposes the cost of that dispatch
choice more precisely. Its gfx1151 code object reports 115 VGPR/thread for
the 8,192-pool resident selector, 167 for 16,384 pools, 169 for 32,768 pools,
and 55 for the streaming selector. Preview and final bodies have the same
VGPR count at each size. All four specializations report zero VGPR/SGPR
spills and zero private segment; resident 32,768 and streaming each use
25,960 bytes of LDS. Thus the 128K-resident path has high register demand,
but **there is no observed spill** to eliminate by switching early. The
streaming body has fewer registers because it reloads scores instead of
holding packed keys; fewer registers alone cannot establish a win. The
[frozen-image resource receipt](../evidence/glm53-index-selector-frozen157-isa-r1.json)
pins the executable, source and eight preview/final function bodies. It can
be regenerated without a model read or GPU run:

```sh
python3 tools/glm53-audit-index-selector-isa.py \
  --plan run/glm53-lossless-rate-157-r1/bench-ready/plan.json \
  --binary run/glm53-lossless-rate-157-r1/bench-ready/saved-index-control \
  --output evidence/glm53-index-selector-frozen157-isa-r1.json
```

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

The 16,384-pool local body would still have the saved 167-VGPR resource
profile. An 8,192-pool local body would use the saved 115-VGPR profile, but
double the local CTA count and candidate-key traffic. At a full 2K chunk it
would need 32 MiB of candidate keys at 128K, 64 MiB at 256K, and exactly
256 MiB at 1M; the final case leaves no room for per-partition flags in the
current 256 MiB minimum workspace. This makes an 8K partition a bounded
128K/256K experiment, not an unconditional replacement for the 1M design.
Neither local variant has been timed on the GLM selector workload.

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

The 256K diagnostic now times preview, exact refinement and final selection
separately. Selection is a small part of that run, so prioritize index WMMA
scoring and exact refinement before a hierarchical selector trial. If a later
selector investigation is justified, count actual radix iterations and
compare a standalone same-input hierarchical component against the existing
streaming selector, requiring byte-identical selected IDs and destructively
marked scores across finite ties, signed zero, causal tails and nonfinite
cases before any complete-model trial. This does not change the canonical
token sequence or add a replacement benchmark point.

The offline [depth-trace reader](../tools/glm53-index-depth-trace.py) now
classifies the compiled preview/final specialization for every 2K chunk,
rejects a kernel mode inconsistent with that chunk's ending pooled-row count,
and reports their calls and durations separately for resident 8K/16K/32K
and streaming selection. Its synthetic 256K trace verifies the expected
15/16/32/64 sparse-chunk split. Replaying the saved original-model 16K
trace preserves every earlier stage and layer duration and confirms 77
preview plus 77 final calls in resident-8K mode. The new 256K original-model
trace confirms 165/176/352/704 calls for each selector in resident-8K,
resident-16K, resident-32K and streaming modes. It still does not count
actual radix iterations. [256K analysis and graph](GLM53-256K-PROFILE.md),
[Replay and focused tests](../evidence/glm53-index-depth-trace-v2-local-r1/receipt.json),
[new 16K report](../config/glm53-index-depth-trace-16k-v2.json).

[Arithmetic, source hashes and workspace limits](../config/glm53-index-hierarchical-selector-audit.json),
[current dual-selector bound](GLM53-INDEX-WMMA-BOUND.md),
[saved selector component evidence](../evidence/glm53-index-topk-boundary-static-r1.json).
