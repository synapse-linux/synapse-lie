# E07.G0 GLM remaining-dispatch source map

This is a read-only source audit of the reached GLM C17 session and its selected
and OFF build paths. It does not qualify original-model output or performance.
The source files listed here use MIT SPDX markers. E07.G1–G4 remain separate
implementation or no-duplicate audits; a planned C17 route must preserve the
exact predicate and the caller's error/fallback behavior.

| Boundary | Current session choice and existing C17 owner | Next bounded action; behavior that stays with the caller |
| --- | --- | --- |
| KDA decode projection | `session.c::kda` uses the catalog's `kda_qkv_grouped` only in decode when QKV-group and Qwen-decode features are compiled. `matrix_plan.c::lie_glm53_kda_qkv_group_plan_make` already validates Q4_K Q/K and Q8_0 V, rank 2 and 4096x8192. The optional low-rank group is planned at session open with the C17 Q8_0 F_A/BETA/G_A binder. | G1: consolidate the remaining caller route, if it is duplicated with the catalog. Keep the grouped three-projection call, per-role observation, pair/single fallback, and first error in the same order. The KDA update kernel and recurrent state stay numerical/lifecycle work. |
| KDA prefill | `session_prefill.c::batch_kda` selects half QKV at `n >= 512` when compiled, and Kyojin chunk KDA at the same threshold when compiled. The half path repeats original Q4_K Q/K plus Q8_0 V binding checks. The C17 `kda_chunk_layout.c` plans chunk workspace; the optional packed output checks Q8_0 8192x4096 and scratch separately. | G1: put the reached half/chunk/packed admission and typed binding in one C17 host plan without changing the compile-time options. Preserve the exact type/shape and resource errors, `capture_state_history` pointers on the ordinary path, scratch reuse, launch order and non-chunk fallback. Numerical chunk, half and pack kernels stay unchanged. |
| HC decode | `session.c::hc_pre` selects fused decode first, with a catalog HC variant check, then split/collapse decode if compiled, then RMS + matrix + split + collapse. `matrix_plan.c` owns the HC decode type/shape selection. | G2: centralize the route priority and role binding only. Keep the three numerical sequences, `observed_matrix` calls, original residual and scratch ownership, and their exact errors. |
| HC prefill/apply | `session_prefill.c::batch_hc_pre` chooses fused prefill at compile time or its ordinary RMS/matrix/pre-batch/RMS sequence. The layer loop optionally fuses attention apply with FFN HC when `n >= 257`; otherwise it expands HC then calls `batch_hc_pre`. | G2: make the host admission explicit in C17 while preserving the 257 threshold, existing buffer alias/swap order, GPU scope and cancellation semantics. Capacity and lifetime stay with E08/E09. |
| DSA/indexer | `session.c::lie_glm53_session_dsa_state` and `session_prefill.c::batch_dsa` both project index Q_B and PROJ only after position crosses 2048. `index_plan.c` already resolves dense/radix/stream geometry, F32 scores and I32 selected indices. `mha_layout.c` and `latent_prefill_layout.c` own batch eligibility. Prefill additionally chooses MHA, MTP verify, sparse or ordinary DSA; decode optionally selects split-key attention. | G3: reconcile the repeated 2048 projection predicate with the C17 index plan and audit the MHA/verify/sparse/decode selection. Preserve sparse mask, causal tail, history publication, exact precision, candidate diagnostic, head binding and direct/OFF paths. The HIP score, attention and split reductions stay numerical. |
| Routed FFN | `session.c::lie_glm53_session_feed_forward` and `session_prefill.c::batch_ffn` use `layer < 3` for dense FFN; later layers use shared plus routed experts. `matrix_plan.c` already validates compact IQ2_XXS gate/up and Q2_K down bank shapes. `qwen_routed_layout.c` owns compact plan geometry. Decode may use fused experts under scope; otherwise it reads eight IDs/weights and validates them. Prefill owns route ticket begin/end and scratch reuse. | G4: reconcile only the dense/shared/compact and decode/prefill host branch. Preserve eight-slot order, finite weights, expert-ID errors, combine order, ticket lifetime, scratch check and generic fallback. Kernel tiling and routing arithmetic stay numerical. |

Topology and state ownership are distinct from these E07 host choices. The
`layer % 4 == 3` KDA/DSA topology also controls state allocation and MTP
history in `session_open.c` and `session_mtp.c`; any common layer descriptor
belongs to E08/E09. GPU submission scopes, buffer aliases, state mutation,
failure cleanup and cancellation also remain in E08/E09. Source-level
selection does not establish that a compile-time candidate is numerically
qualified; E11 keeps that acceptance gate open.

The selected and OFF product configurations were already linked in
[the GLM product receipt](validation/refactor-e07-glm-linked-products-2026-10-17.json).
That receipt checks source/product composition, not original-model dispatch.
The consolidated reached-source/OFF check remains E07.V after G1–G4. This G0
audit changes no source or launch behavior and requires no GPU run.
