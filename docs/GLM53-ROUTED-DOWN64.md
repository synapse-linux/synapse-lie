<!-- SPDX-License-Identifier: MIT -->
# GLM routed Q2 down-tile experiment

The Kyojin review suggests selecting a matrix tile by actual shape. A bounded
LIE experiment applies that policy to the already-connected, original-format
Qwen IQ2_XXS/Q2_K compact expert path: for prefill chunks of at least 1024
tokens with sufficient assignments, Q2_K down uses 64 instead of 48 token
rows per CTA. IQ2 gate/up, Q2 decoding, affine/scaling, F32 intermediate,
weight bytes and DECODE do not change. This experiment is **not promoted**:
the Q2 down kernel improves on two original-model runs, but complete prefill
is slower on both. The active build has been restored byte-for-byte to the
saved 48-tile parent. The [reapplicable three-file patch](../experiments/glm53-routed-down64.patch)
and exact candidate source archive retain the attempted policy.

The change was made in the first-party C17 compact route plan and HIP launcher;
no Kyojin numerical source, EXL3 pack, executor, model conversion or dependency
was introduced. The 64-wide specialization reuses the existing Qwen numerical
body with a wider token tile. A short bucket still selects 16 or 48. The
planner's worst-case capacity bounds and full-shape layout tests pass.

## Original-model result

The same original antirez GLM5.3-Flash uses 16,384 physical token IDs
(`5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`),
eight exact 2048 chunks, TG128/C1 greedy AR, capacity32768, cache0,
warmups0 and repetitions1. Only the new down64 binary runs twice. The parent
binary and input are saved; neither is rebuilt or replayed as a reference.
All three observations use the same ROCm profiler and include every dispatch.

| Metric | Saved 48-tile parent | Down64 run 1 | Down64 run 2 |
|---|---:|---:|---:|
| Prefill seconds | **68.642213** | 69.729846 | 69.244390 |
| Prefill tokens/s | **238.687** | 234.964 | 236.611 |
| Q2 down, 336 GPU calls, seconds | 6.813290 | **6.172540** | **6.182009** |
| Decode seconds | 13.175762 | 15.682742 | 13.247070 |
| Decode tokens/s | 9.715 | 8.162 | 9.663 |
| First token seconds | 74.083706 | 74.696033 | 76.688065 |
| Complete job seconds | **88.746354** | 91.938045 | 91.550006 |

Q2 down kernel time improves 9.404% and 9.265%; the whole prefill loses
1.088 and 0.602 seconds. Both new runs produce all 128 output IDs exactly
equal to the immediate parent. The older GLM numerical changes still lack
independent quality acceptance, so this exact continuation is not a quality
qualification. DECODE code is unchanged. The first new run includes long
unchanged-stage calls in mHC and Q4, and a longer DSA/IQ2 decode; the second
run also has a long first-chunk mHC call. Setup registration varies. These
durations remain in every result. The traces do not establish whether the
tile change caused any other-stage timing variation; no outlier is removed,
and no median or best-of result substitutes for the three rows above.

## Functional and ownership evidence

The existing compact GPU fixture executes six cases, including original
GLM K4096/FF2048/288 experts/top8 at T2048. T1024 and T2048 select the new
64-wide down tile, complete with zero new sampled FP64 threshold violations.
All six fused intermediate arrays equal the separate projection result.
The fixture exits **1** because 478 high-amplitude IQ2/activation FP64
threshold violations at T8/T65 were already present with the 48-wide path;
its actual exit and stderr are retained. The source-only layout test passes
at the full geometry. Release and native ASan/UBSan/LSan layout tests pass;
Release and native sanitizer graph/lifetime/contract tests pass 4/4 each.
The first sandbox LSan attempt fails under ptrace with exit8; native rerun
passes and the failure is preserved.

The functional and two model .155 windows were independently collected and
strongly closed. Both model children/runners/analyses exit0, original USB
six-field identity is unchanged, all owned processes/groups retire, KFD is
empty and the original lease is free. CPU peaks are 94.875°C or lower for
the model runs. Start/final peer notifications were attempted for each scope;
the outgoing MCP HTTP transport was unavailable, so no delivery is claimed.
The owner-reserved .155 protocol requires notification, not an ACK. No .157
GPU, foreign process, service, dependency, model conversion, tuning or cleanup
is involved. The active `synapse-lie-bench` rebuild is byte-identical to the
saved parent SHA256 `279e1de68a4b6f2d40351191dba4762737a4a1cd2e1d894e75011d4362f782d3`.

- [Machine-readable comparison and limitations](../config/glm53-routed-down64-qualification.json)
- [Functional plan and actual exit](../config/glm53-routed-down64-functional-155-r1-plan.json), [GPU output](../evidence/glm53-routed-down64-functional-155-r1/command.stdout)
- [Model run 1](../evidence/glm53-routed-down64-model16k-155-r1/bench.jsonl), [attribution](../config/glm53-routed-down64-model16k-attribution.json)
- [Model run 2](../evidence/glm53-routed-down64-model16k-155-r2/bench.jsonl), [attribution](../config/glm53-routed-down64-model16k-r2-attribution.json)
- [Verified compressed traces](../evidence/glm53-routed-down64-model16k-155-r1/raw-trace-archive.json), [run 2](../evidence/glm53-routed-down64-model16k-155-r2/raw-trace-archive.json)

The tested down64 binary SHA256 is
`dfc6ab1879bc235ce5d9f62c340c5a51c72c313fdf5e5be6d064d71f3631e9ab`,
retained in `run/glm53-routed-down64-r1/candidate/`. Next work targets the
larger sparse QK/PV and paired IQ2 costs; a Q2 tile promotion would first
need a positive matched complete-request result on the canonical performance
host plus independent quality checks. The current active 48-tile path remains
the reference for that work.
