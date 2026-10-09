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

The candidate source remains behind `LIE_GLM53_INDEX_WMMA=ON` for numerical work. The active benchmark binary is restored to the measured parent SHA256 `d450883521781a064f9ee645da8e9be46328fb6718f7ff7aabcd24033de6ebbe`; the model-tested candidate binary is archived separately. The next quality-preserving direction is **exact scalar refinement of ambiguous top-k scores**, with a checked boundary guard and fallback when the matrix estimate cannot certify the selected set. The current top-k set difference rules out a simple reordering of the 512 approximate winners.

The .155 component/model runners exited 0. All four GPU scopes independently strongly closed with model six-field identity unchanged for the original-weight scope, child/group retired, KFD empty and original lease free. Release and native ASan/UBSan/LSan host checks pass. A sandbox-only LeakSanitizer ptrace failure exited 8 and is preserved; the unsandboxed host rerun exited 0. Peer start/final notices were attempted through MCP; the transport failed, so delivery is not claimed. No .157 GPU use, foreign process termination, service/dependency/tuning or model cleanup occurred.

- [Machine-readable decision](../config/glm53-index-wmma-trial.json), [verified model trace attribution](../config/glm53-index-wmma-model16k-attribution.json)
- [Complete top-k component result](../evidence/glm53-index-wmma-paired-155-r3/command.stdout), [model bench](../evidence/glm53-index-wmma-model16k-155-r1/bench.jsonl)
- [Component closure](../evidence/glm53-index-wmma-paired-155-r3/strong-closure.json), [model closure](../evidence/glm53-index-wmma-model16k-155-r1/strong-closure.json), [host sanitizer evidence](../evidence/glm53-index-wmma-host-tests/asan-native-final-exit.json)
