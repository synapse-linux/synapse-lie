<!-- SPDX-License-Identifier: MIT -->
# Kyojin DSA query-tile transfer

The pinned [Kyojin indexer](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L1048) scores a tile of queries against a resident tile of keys with matrix dot products and a per-head ReLU/weight epilogue. LIE's original antirez GLM5.3-Flash route instead has F32 queries and head weights, an F16 pooled key, and F32 scores. This trial transferred only query-to-key reuse: four query tokens per CTA, one F16 key load, and the existing F32 dot tree, ordered 32-head sum, causal bounds and score output. It did not copy Kyojin source or narrow the original operands.

On the owner-reserved .155, the direct same-input fixture compares both production kernels. It has no model weights and therefore establishes neither model quality nor whole-request performance. Median HIP event time from three paired launches:

| Shape | Original | Query4 | F32 score differences |
|---|---:|---:|---:|
| Position 2044, 9 queries, 513 pooled keys | 0.06364 ms | 0.06476 ms | 0 / 4,617 |
| Position 14336, 2048 queries, 4096 pooled keys | 97.47174 ms | 105.87126 ms | 0 / 8,388,608 |

The original16K-shaped component is **8.62% slower**. The candidate reduces CTA count and repeated key loads, but serializes four query rows per CTA while retaining scalar F32 dot products; the compiled candidate also uses more registers per thread (54 versus 18 for the original body, with no spills). It does not transfer Kyojin's dominant matrix arithmetic. The result is a measured rejection, so there was no original-weight model run or .157 performance claim. The active source and benchmark binary were restored to the parent; the patch remains reapplicable for review.

The next credible indexer transfer is a matrix-shaped F32-compatible dot implementation, not another scalar grouping factor. Kyojin uses F16 query, weights and scores; any narrowing in LIE must first pass independent score/top-k and original-model output checks because changed selection propagates through sparse attention. The larger original-format routed expert and sparse PV costs also remain higher-priority source review targets. Reactive scheduling was untouched.

The paired GPU child and runner exited 0. The independent closure verifies retired child/group, empty KFD, free original lease and collected artifact hashes. All tests stayed on .155; no foreign process, service, dependency, tuning or model file was changed. Peer start notices were attempted, but the MCP transport failed, so delivery is not claimed.

- [Frozen plan](../config/glm53-index-query4-paired-155-r1-plan.json), [machine-readable decision](../config/glm53-index-query4-trial.json)
- [Exact paired output](../evidence/glm53-index-query4-paired-155-r1/command.stdout), [GPU closure](../evidence/glm53-index-query4-paired-155-r1/strong-closure.json)
- [Reapplicable candidate and fixture](../experiments/glm53-index-query4.patch), [source archive](../evidence/glm53-index-query4-source-r1/source.tar.gz)
