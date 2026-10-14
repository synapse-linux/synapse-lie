<!-- SPDX-License-Identifier: MIT -->
# GLM5.3-Flash matrix DSA index-score transfer

Pinned [Kyojin DSA indexer](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/attention_fn/dsa_triton.py#L1048) uses a query/key matrix dot and a per-head ReLU/weight epilogue. LIE now has a first-party **opt-in, default-OFF** 16×16×16 WMMA experiment for the original antirez GLM5.3-Flash Q2 GGUF. It splits each original F32 query element into two F16 terms, reuses the existing F16 pooled key and retired `GB_EXPERT` scratch, then writes F32 scores with the original F32 head weights. Decode and reactive scheduling are unchanged. No Kyojin source, EXL3 pack, runtime, model conversion or persistent model state is imported.

The component test pairs the existing scalar kernel and WMMA path on identical synthetic inputs. The new time **includes both F32 query packing and WMMA scoring**. The repeated full-top-k test checks all 2,048 queries at the original16K-shaped point:

| Synthetic shape | Scalar median | WMMA + pack median | Maximum score difference | Top-k order / set changed |
|---|---:|---:|---:|---:|
| Position 2044, 9 queries | 0.0428 ms | 0.0292 ms | 1.77×10⁻⁸ | 0 / 0 of 5 queries |
| Position 14336, 2048 queries | 102.470 ms | 7.304 ms | 2.98×10⁻⁸ | 4 / 1 of 2048 queries |

The large component is about **14.0× faster**, but numerical equivalence is false: 51 selected-order positions differ across four queries, and one query changes the selected set. The tiny absolute score error is enough to change a near-tie. The new model kernel uses 248 VGPR/thread without spills in the recorded trace, versus 24 for the prior scalar kernel; this remains a resource limit for future tiling.

One new-only original-weight **16K input / 128 generated tokens** diagnostic on .155 used exactly the same physical IDs, 8×2048 chunks, cache off and profiler contract as two saved controls:

| Original GGUF run | Prefill | Decode | DSA index score + pack |
|---|---:|---:|---:|
| Saved scalar control r1 | 255.230 t/s | 7.228 t/s | 4.928 s |
| Saved scalar control r2 | 238.569 t/s | 4.312 t/s | 5.070 s |
| WMMA candidate | 240.980 t/s | 8.659 t/s | 0.317 + 0.035 s |

The trace verifies 77 WMMA score launches and 77 query-pack launches, with zero scalar PREFILL score launches; DECODE still uses its existing path. The candidate's whole prefill is inside the saved control interval, so no whole-request speedup is established. Other unchanged kernels vary materially: compared with control r2, dense Q8 I8 rises 5.833→8.656 s and dense Q8 F16 rises 1.422→2.599 s. The trace cannot assign that variation to this edit. Generated IDs match the controls for the first 50 tokens and first differ at zero-based output index 50; the later decode rates are therefore not a same-output speed comparison. This is neither independent quality qualification nor canonical .157 performance.

The candidate source remains behind `LIE_GLM53_INDEX_WMMA=ON` for numerical work. The active benchmark binary is restored to the measured parent SHA256 `d450883521781a064f9ee645da8e9be46328fb6718f7ff7aabcd24033de6ebbe`; the model-tested candidate binary is archived separately. The top-k set difference ruled out a simple reordering of the 512 approximate winners and led to the follow-up refinement trial below.

## Selective F32 refinement trial

A subsequent default-OFF experiment previews the matrix top-512 without changing the score matrix, snapshots its rank-512 score, recomputes candidates above that score minus `1e-4` in the original F32 reduction order, and runs the ordinary final selector. It reuses the retired `GB_ATTENDED` buffer for one threshold per query. DECODE and reactive scheduling remain unchanged. The margin is empirical; it is **not** a certified error bound for unseen inputs.

On the direct .155 synthetic 16K shape, 1,086,603 of 7,863,808 live scores (13.8%) were recomputed and matched the scalar result bit for bit. All 2,048 final top-k orders matched the scalar reference, versus four changed orders without refinement. The original antirez GGUF run with unchanged 16K physical IDs, 8×2048 chunks, cache off and TG128 produced all 128 output IDs equal to the saved scalar controls:

| Original GGUF run | Prefill | Decode | Output IDs equal scalar |
|---|---:|---:|---|
| Saved scalar r1 | 255.230 t/s | 7.228 t/s | yes |
| Saved scalar r2 | 238.569 t/s | 4.312 t/s | yes |
| WMMA without refinement | 240.980 t/s | 8.659 t/s | no; first difference at token 51 |
| WMMA with refinement | **225.027 t/s** | 9.613 t/s | **yes, 128/128** |

The refined trace confirms 77 calls each to matrix scoring, query packing, preview selection, threshold capture and exact refinement; 77 final selections remain. Matrix scoring 0.320 s, packing 0.037 s, exact refinement 1.853 s, threshold 0.001 s and both selectors 0.129 s total 2.340 s, compared with 4.928–5.070 s for scalar scoring plus about 0.07 s selection. The complete prefill is slower in this single run. Several untouched stages also have large isolated spikes: expert routing 1.20→3.65 s, KDA 6.51→8.82 s, BF16 matrix 1.56→3.39 s against scalar r1. The trace does not establish their cause. The candidate stays default OFF; neither a whole-request speedup nor independent quality is established. The model test preceded a small correction to the unexercised non-finite preview sentinel, so that fallback still needs device validation before activation.

The direct and model GPU children/runners exited 0, and both independently strongly closed with unchanged six-field original model identity for the model scope, empty KFD and free original lease. The Python trace analyzer's 14 focused tests, four CTest cases, and a native ASan/UBSan session-lifetime case pass. Peer notices were attempted; the MCP transport failed and delivery is not claimed. [Trial decision](../config/glm53-index-wmma-refine-trial.json), [direct GPU result](../evidence/glm53-index-wmma-refine-gpu-155-r1/command.stdout), [original-model attribution](../config/glm53-index-wmma-refine-model16k-attribution.json).

The exact model-tested binary SHA256 `df1b75d2302c3ee9594ba1db2c561c5c429bae1a8560df5d12095ea85393a3dc` is retained under `run/glm53-index-wmma-refine-r1/tested/`. The post-fallback-fix binary SHA256 `d6df7bd4ddbc9265abd1c12d9b734fbed328af321a8b23b897492a490f13a409` is retained separately and has no original-model run. The active build configuration is OFF and the active benchmark executable is restored to the saved parent SHA256 `d450883521781a064f9ee645da8e9be46328fb6718f7ff7aabcd24033de6ebbe`.

The .155 component/model runners exited 0. All four GPU scopes independently strongly closed with model six-field identity unchanged for the original-weight scope, child/group retired, KFD empty and original lease free. Release and native ASan/UBSan/LSan host checks pass. A sandbox-only LeakSanitizer ptrace failure exited 8 and is preserved; the unsandboxed host rerun exited 0. Peer start/final notices were attempted through MCP; the transport failed, so delivery is not claimed. No .157 GPU use, foreign process termination, service/dependency/tuning or model cleanup occurred.

- [Machine-readable decision](../config/glm53-index-wmma-trial.json), [verified model trace attribution](../config/glm53-index-wmma-model16k-attribution.json)
- [Complete top-k component result](../evidence/glm53-index-wmma-paired-155-r3/command.stdout), [model bench](../evidence/glm53-index-wmma-model16k-155-r1/bench.jsonl)
- [Component closure](../evidence/glm53-index-wmma-paired-155-r3/strong-closure.json), [model closure](../evidence/glm53-index-wmma-model16k-155-r1/strong-closure.json), [host sanitizer evidence](../evidence/glm53-index-wmma-host-tests/asan-native-final-exit.json)
