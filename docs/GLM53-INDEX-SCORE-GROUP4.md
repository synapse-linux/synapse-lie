<!-- SPDX-License-Identifier: MIT -->
# GLM DSA index-score grouping trial

The current original16K trace spends about **5.03 seconds** in DSA index
scoring. Pinned Kyojin groups query/key work for its indexer. Its query and
head weights are F16, whereas the original antirez GGUF route in LIE consumes
F32 query and weights. This bounded trial groups four successive F16 pool rows
per CTA while retaining LIE's original F32 operands, wave reduction tree,
ascending 32-head score sum, causal boundary and score format. It imports no
Kyojin numerical source, model format, runtime or scheduler.

The register-resident version compiles and passes the existing **15-case**
synthetic DSA fixture. Whole, split and token-wise scores, selection, state
and output compare byte for byte; the reported maximum absolute difference
is zero. This covers ragged causal pool boundaries and nonfinite inputs but
does not exercise original model weights or establish complete-model speed.

The first .155 functional preflight exited1 before lease/admission/child:
`pi-live-155-r1` already owned KFD. Its evidence is retained. After that scope
released, a fresh plan ran the synthetic fixture with child/runner0 and an
independent strong closure. The original16K model trial used the same physical
IDs, original GGUF, chunk/cache/profiler contract and one frozen new binary.
It produced **no job record** after more than six minutes; the exact owned
supervisor was interrupted, the child ended `-9` after the runner's graceful
shutdown interval, and the runner returned1. Its reason, actual exit,
unchanged model identity, artifact collection, retired processes/groups,
empty KFD and free original lease are preserved. No prefill/decode rate or
quality result can be calculated from this incomplete run. Immediately
repeating it was not admitted because `pi-live-155-r2` occupied KFD.

Offline code-object inspection explains one risk, without proving a cause:

| Index-scoring body | VGPR/thread | SGPR | LDS/CTA | Spills |
|---|---:|---:|---:|---:|
| Saved parent, one pool row | 18 | 54 | 640 B | 0 |
| Four rows, query in registers | 69 | 22 | 640 B | 0 |
| Four rows, query in LDS with rolled loops | 52 | 18 | 17,024 B | 0 |

The LDS alternative was compiled but **not run on GPU**. Cold GGUF pages
following `pi-live` may also have affected the interrupted model trial; no
trace survived its forced exit, so the delay cannot be assigned to register
pressure or page residency. The four-row change is **not promoted**. Both
reapplicable patches remain in `experiments/`, while the active source and
rebuilt `synapse-lie-bench` are byte-identical to the measured sparse-query
parent, SHA256 `498ef547da6f70acb40a4c5742c65da8984243448272081685ba89897df916a6`.
No .157 use, foreign termination, service/dependency/tuning or model
conversion occurred. Peer start/final notifications were attempted; the MCP
HTTP transport failed, so delivery is not claimed.

- [Machine-readable limits and closures](../config/glm53-index-score-group4-trial.json)
- [Functional output](../evidence/glm53-index-score-group4-functional-155-r2/command.stdout)
- [Incomplete original-model command](../evidence/glm53-index-score-group4-model16k-155-r1/command.json)
- [Register candidate patch](../experiments/glm53-index-score-group4-register.patch), [untested LDS alternative](../experiments/glm53-index-score-group4-shared.patch)

The next DSA indexer attempt should first constrain occupancy or use a
matrix tile with explicit score/selection quality gates, then measure a
complete matched request. No broader context curve follows from this trial.
