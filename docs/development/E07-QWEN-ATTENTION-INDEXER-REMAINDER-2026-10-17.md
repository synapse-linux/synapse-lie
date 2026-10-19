<!-- SPDX-License-Identifier: MIT -->

# E07 Qwen attention/indexer remainder audit

This is a source-ownership audit of the selected gfx1151 Qwen executor after
E07.QA1. It does not claim an original-model run, numerical equivalence or a
throughput result. The generated source is pinned to Gufo
`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`; the selected composition
is the `ref-e07-qwen-sparse-host-r2-20261017` provider receipt recorded in
[E07.QA1](validation/refactor-e07-qwen-sparse-admission-2026-10-17.json).

| Reached decision | Current owner | Audit disposition |
| --- | --- | --- |
| Sparse admission in isolated AR, isolated MTP, batch MTP and decode batch | `lie_qwen_attention_sparse_admit` in C17; five selected call sites | E07.QA1 closed. The two draft sites deliberately lack the trunk ratio guard. The four direct positions retain 32-bit addition; decode batch retains `size_t` addition. |
| F16 fused QKV admission | `lie_qwen_attention_fused_qkv_select` in C17 | Earlier E07 bounded receipt; executor still performs the selected numerical call and original fallback. |
| Sparse mask bounds, first query, WMMA preference and scalar split | `lie_qwen_attention_host_route_make` in C17 | Earlier E07 bounded receipt; executor still orders the HIP work. |
| Attention preparation, scalar and WMMA launch geometry | `lie_qwen_attention_prepare_plan`, `lie_qwen_attention_scalar_plan` and `lie_qwen_attention_wmma_plan` in C17 | HIP files consume the plans; no duplicate reached launcher choice to move in this block. |
| Indexer pooling and selection grids | `lie_qwen_indexer_pool_plan` and `lie_qwen_indexer_select_plan` in C17 | HIP `indexer.hip` consumes these plans; score then mark ordering stays in the numerical leaf. |
| Indexer raw-row capacity and scratch allocation | `IndexerCapacity`, `select_chunk_` and session scratch in executor | E08 model/resource lifetime and E09 session accounting. Their sizes and allocation failure behavior need lifecycle evidence before ownership changes. |
| Pooling backlog and graph versus eager grid | Isolated AR/MTP and batch session state | E09 session/scheduler ownership. The branch depends on live block counters, graph state, PLE and Vision prefix. Moving it in E07 would cross the session boundary without its rollback/fault tests. |
| KV/indexer rows, mask scoring, last-only output initialization and projections | Executor plus HIP numerical leaves | E09 state lifecycle and E11 original-model acceptance. Keep their order and caller errors; no new algorithm or precision policy is introduced by this audit. |

The selected source has five sparse-admission calls: three in `executor.cpp`
and two in `batch.cpp`. The format-only source has none. The QA1 source
contract, 1,920 differential assertions per normal/sanitizer run, selected
provider rebuild, format-only byte-identity proof and linked product checks
cover that boundary. This audit found no additional *duplicated reached
attention/indexer host selection* to move within E07.QA2. It leaves the
listed resource and session decisions explicitly open in E08/E09, and the
selected/OFF original-model comparison open in E11. E07 overall remains open
for HC/recurrent, GLM, consolidated source/OFF and original-model acceptance.

Audited selected file SHA256 values:

- `executor.cpp`: `76e63254a0c027e4c5ab74a059715798700c26bbf9fead33d14eae0f3d35655a`
- `batch.cpp`: `4e4b2c0fcbbf9b908066aae77c877f4c8f4b7d52246ab6893dcb94ec8743f61c`
- `src/models/qwen_attention.c`: `67fd462275df7b8598853c5fe0408387455f73a0eb6b86805daf11580c2cc5f6`
- `src/models/qwen_indexer.c`: `dca832e3c965b49378fc77087c8629cd180198272a0a87761c575f6d118841c3`
- `kernels/hip/qwen_flash/indexer.hip`: `2f76b02845c9ad6a462ae6fe8fe3682dede85dfccfb06f96bea8896bfdcc9d34`
- `kernels/hip/qwen_flash/attention_prepare.hip`: `650d5b51ca76948ef5af76968652cd1ee4bbd786a35341fb13afbb0f9fd0e5e2`
- `kernels/hip/qwen_flash/attention.hip`: `812060933a254ed4d45e048ffdb7aeeae7670bf82bfaff9251a98f3fca9c0019`
