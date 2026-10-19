<!-- SPDX-License-Identifier: MIT -->

# E07.V1 current dispatch source map

This maps the reached Qwen and GLM host dispatch after E07.G4 on
`feature/core-owner-phase4-integration`. It updates the historical
[E07 inventory](E07-ENGINE-DISPATCH-INVENTORY-2026-10-17.md), which was pinned
before the later host moves. The map is source evidence only: no model weights,
GPU kernels, output parity or throughput were exercised here.

The Qwen source is composed by `cmake/provider/Source.cmake` from the
independently pinned Gufo commit `f783fedb9bea2ec7de941f6da4e02f4a4596b29e`.
With state access, Q2 optimization and F32 prefill selected, the composed
`executor.cpp`/`batch.cpp` SHA256 values are `07a571d4e21a873e9ca84c0dbbd1331401a00e6b319329e1938a61cb2f5f586d` /
`500f1d629b8b2b8d7db62de3b6186f3c0378f16226088e6ea6f517cf708fae9d`.
With state access and Q2 format-only selection, they are
`532e0ddb663561edd9819ecadb708d087c2fdd044e9ba1555a7c25703fc7a1f9` /
`7bad48b7ca95ae478ac0cfaff1b2e63192e0839cb152d9e7bf7bd50518651185`.
The materialized files match these recipe hashes. The format-only pair has no
calls to the selected E07 host selectors listed below; it retains its provider
predicates. The independent pristine control remains a separate source mode.

| Reached family | Current selected source and caller | OFF, unsupported or retained path |
| --- | --- | --- |
| Qwen dense projection | `src/models/qwen_dense.c::lie_qwen_dense_route_make`; composed `Executor::Dense` in `executor.cpp` calls it before Q8 vector/F16/I8, F32 small/BLAS and F16/BF16 small/BLASLt launches. | The format-only executor retains its own `DenseF16Route` and launch choices. The C17 route returns `LIE_UNSUPPORTED` for unknown storage and `LIE_INVALID` for invalid geometry; the selected caller still sets its original error before returning. |
| Qwen attention and indexer | `src/models/qwen_attention.c` owns fused-QKV admission, sparse admission, host mask/WMMA choice and bounded launch plans; `src/models/qwen_indexer.c` owns pool/select grids. Selected `executor.cpp` has fused-QKV and host-route calls and three sparse-admission calls; selected `batch.cpp` has two more sparse-admission calls. | Format-only has none of those selected calls. Failed fused-QKV admission retains the dense projection path; scalar attention and existing WMMA refusal/mask bounds remain. The indexer capacity and scratch owners remain in E08/E09; the numerical mask, tail and split behavior remains in HIP. |
| Qwen experts and routed MoE | `src/models/qwen_moe_vector.c` owns expert/gated route selection and MoE admission/dispatch; selected `Executor::Experts`, `GatedExperts` and `MoeExperts` call it. `src/models/qwen_route.c` and `src/models/qwen_routed.c` retain geometry and route plans. | Unsupported storage/geometry returns a false plan or the existing vector/generic route; the caller retains original fallback, errors, route-hint timing and numerical sequence. Format-only retains its provider predicates. |
| Qwen HC/recurrent | `src/models/qwen_hc.c` owns F16 projection and epilogue selection; `src/models/qwen_hc_state.c` owns next-norm/steering state choice; `src/models/qwen_recurrent.c` owns GDN output host choice and PLE/GDN launch plans. Selected single and batch callers use the reached selectors. | Format-only has no selected E07 HC/GDN host selectors. Failed F16 admission, generic epilogue and dense GDN output remain; batched GDN keeps its original F32 path. State/scratch lifetime stays in E09 and original-model behavior in E11. |
| Qwen token, PLE and MTP | `src/models/qwen_token_ops.c` and `src/models/qwen_recurrent.c` plan bounded launches; composed `Executor::Ple`, `ForwardBody`, `MtpBody` and the batch caller retain launch and graph order. | These numerical and state boundaries were not moved by G1–G4. Invalid launch geometry refuses the plan; session/history acceptance remains E09/E11. |
| GLM single/paired matrix | `src/models/glm53/matrix_plan.c` builds the type/shape/profile catalog at `session_open.c`; `session_matrix.c` consumes single and pair plans. | Disabled profile, unsupported storage, unaligned K, generic member or mismatched pair falls back to the original generic or sequential matrix calls. Invalid HC/low-rank bindings keep explicit errors. |
| GLM batch matrix and per-head binding | `matrix_plan.c` selects Q8 dense/reconstruction, MMQ, BF16 matrix/direct and F32 router matrix/direct; `session_prefill.c` consumes the route. The Q8 pair takes priority; the C17 K_B/V_B and compact expert binders are shared with decode. | Unsupported batch role returns `LIE_UNSUPPORTED`, invalid routed bank returns the existing backend error; disabled BF16/router matrix uses direct mode. `session_decode.c` and `session_prefill.c` retain their original tensor-binding errors. |
| GLM KDA, HC, DSA/indexer | `matrix_plan.c` owns the 512-token KDA half/chunk gate and Q4_K Q/K plus Q8_0 V binding; `hc_plan.c` owns fused/split/regular HC and the 257-token apply gate; `dsa_route.c` owns the 2048-position projection gate and MHA/verify/sparse/ordinary/split-decode selection. `session.c` and `session_prefill.c` consume these decisions. | Ineligible KDA uses the existing pair/single path; HC uses regular mode when special modes are disabled; DSA uses ordinary attention when no special path is eligible. Numerical kernels, mask/tail, scratch, history, first errors and explicit binding failures remain in the callers. |
| GLM routed FFN | `ffn_route.c` selects dense layers 0–2 and routed scalar/fused-decode/batch modes from layer 3; `session.c` and `session_prefill.c` consume it, with `matrix_plan.c` binding IQ2_XXS gate/up and Q2_K down. | Nonfused one-token work retains routed scalar. Invalid eight-slot IDs, nonfinite weights and compact tensor bindings retain caller errors; route tickets and scratch stay with the session. |

Current source/format checks passed for Qwen format, attention/fused QKV,
attention host, sparse admission, experts/MoE, HC projection, HC epilogue,
next norm and GDN output. Each was a CMake source recipe with exit 0 and
reported `NOT-INFERENCE`. The legacy `tests/qwen_optimized_recipe.cmake` exited
1 at `src/models/qwen38_flash_next/CMakeLists.txt`: it compares the current
composed source to an older complete numerical-capsule hash. Twelve files in
that capsule have later exact-edit integrations, including C17 wiring. This
failure is retained for E07.V2; it does not establish a numerical regression
or excuse the current dispatch/error checks. The exact failed command, exit
and composed-hash differences are in the local E07.V1 evidence.

E07.V2 must test unsupported types and caller errors against this map. E07.V3
must rebuild both product variants from the current sources. E07.V4 must
consolidate those results. E11 retains original-model selected/OFF acceptance.
