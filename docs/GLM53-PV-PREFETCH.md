<!-- SPDX-License-Identifier: MIT -->
# GLM sparse PV: bounded next-value prefetch trial

The owned [Qwen attention path](../src/models/glm53/qwen_mha_attention.hip.inc)
loads the next value tile before computing the current tile. We tested the
same scheduling idea in GLM's sparse 16-key PV kernel, which remains a
costly part of the original-model prefill. Each lane loaded its next four
16-byte value fragments into registers before the current tile's WMMA, while
keeping the selected IDs, F16 values, LDS transpose, scores, softmax,
accumulation order and output format unchanged. No reactive code, C17 graph,
resource policy, public ABI or decode kernel changed. This was a first-party
numerical experiment, not a Qwen executor import.

An offline gfx1151 build succeeded. The PV code object used 133 versus 136
VGPR per thread, no private segment/spill, unchanged eight WMMA opcodes and
unchanged LDS. Its function grew from 12,192 to 13,476 bytes. This established
that the prefetch was compiled without a register spill; it did not establish
runtime overlap. [Code-object comparison](../evidence/glm53-pv-prefetch-source-r1/static-analysis.json).

The owner-reserved .155 numerical fixture passed four sparse cases: 150,136,532
checks, zero of 600 sampled FP64 comparisons outside the original threshold,
maximum absolute error 4.478e-6 and exact split selection/state. The synthetic
coupled DSA stage took 0.267 s, versus 0.282 s at the prior QK-vector fixture;
this is only an operator diagnostic. A first sandbox attempt exited 1 before
device open because ROCm was unavailable inside that sandbox. Its process,
KFD and lease were independently closed. The direct-ROCm retry exited 0 and
also strongly closed. The verifier was corrected to compare PID plus process
start time, because this PID namespace reused a supervisor PID immediately.
Neither fixture used original weights.

## Original-weight 16K observation

One new-only run used the original antirez GLM5.3-Flash GGUF on .155 with
the same 16,384 physical IDs, eight 2048-token chunks, TG128 greedy
generation, context capacity 32,768, cache0, warmups0, one repetition and
the same ROCm profiler as the saved controls. Its input SHA256 is
`5fea86e26f8ab3090a397a44fb84a689e08ceb10aee851ad6b0aaa714c7830e5`.
The saved QK-vector references were not rebuilt or rerun. All 128 generated
IDs equal the saved immediate parent; this does not independently qualify
logits, state or task quality.

| Instrumented measure | Saved QK-vector r1 | Saved QK-vector r2 | PV prefetch r1 |
|---|---:|---:|---:|
| Prefill seconds | 64.193 | 68.676 | **98.066** |
| Prefill tokens/s | 255.230 | 238.569 | **167.070** |
| PV, 2464 calls, seconds | 8.107 | 8.749 | **10.022** |
| QK, 2464 calls, seconds | 3.892 | 3.118 | 4.439 |
| Routed IQ2 prefill, seconds | 11.523 | 11.207 | 17.399 |
| KDA prefill, seconds | 6.514 | 6.605 | 13.000 |
| Prefill GPU busy union, seconds | 63.906 | 64.293 | 91.146 |
| Prefill GPU span minus busy, seconds | 0.279 | 4.369 | 6.917 |
| Decode seconds, unchanged code | 17.710 | 29.683 | 15.877 |
| Complete job seconds | 114.083 | 106.477 | 142.241 |

The candidate's PV sum is slower by 1.27–1.92 s, while other unchanged
stages and GPU idle intervals also worsen. Their cause is not isolated by
this trace, so the whole 16K prefill loss cannot be charged to PV alone.
There is no measured original-model benefit and no reason to repeat this
candidate merely because the synthetic stage was faster. The Qwen dense
attention path overlaps next-value loads with QK and other work inside one
kernel; GLM's sparse PV is a separate pass, so that overlap is not inherited.
This is an inference from the source structure and observations, not a
proved single cause of the regression.

The candidate patch, executable, exact source snapshots and compressed raw
trace are retained. Active PV source and rebuilt benchmark binary are
byte-identical to the saved QK-vector parent (SHA256
`02e0cabe253d728258eda0db47c24d46dd3746191c41508ec71956d9ddd2ccf7`
and `d450883521781a064f9ee645da8e9be46328fb6718f7ff7aabcd24033de6ebbe`).
The model child/runner/analyzer exit 0; independent closure verifies unchanged
original model six-stat identity, retired owned processes/groups, empty KFD
and free original lease. CPU peak 95.125 °C is below the agreed 98 °C CPU
limit. Four start/final peer notifications were attempted for each scope;
the MCP transport failed, so delivery is not claimed. No .157, foreign
process, service, dependency, tuning, conversion or cleanup action occurred.

- [Machine-readable trial and all exits](../config/glm53-pv-prefetch-trial.json)
- [Full model trace attribution](../config/glm53-pv-prefetch-model16k-attribution.json)
- [Restored binary check](../evidence/glm53-pv-prefetch-source-r1/restore-build.json)
- [Model strong closure](../evidence/glm53-pv-prefetch-model16k-155-r1/strong-closure.json)
