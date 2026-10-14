<!-- SPDX-License-Identifier: MIT -->
# GLM prefill logits transfer: pinned-host trial

The input-scaled index-refinement run reported 15.063 seconds between prefill
GPU kernels. The saved HIP API trace locates 14.912 seconds inside the first
2048-token chunk's logits `hipMemcpyAsync`; the corresponding device-to-host
copy lasts only 0.053 ms. The aligned scalar control's API call lasts 5.057 ms
and its device copy 0.062 ms. `prefill_batch` returns logits after each call,
and the existing benchmark makes eight separate 2048-token calls. The trace
therefore does not identify an index-kernel cost or prove whether pageable
memory, ROCm runtime work, or host scheduling caused the long API interval.
The complete 92.288-second index candidate prefill remains unchanged in its
report; no interval is excluded.

An opt-in, default-OFF experiment allocated the session's 619,520-byte
`pending_logits` staging buffer with `hipHostMalloc`. It kept the numerical
kernels, logits publication, frontier contract, eight chunks, input IDs,
context, cache policy and decode path unchanged. The allocation was owned by
the GPU context and released only after its stream drained. The exact source
is retained as [a reapplicable patch](../experiments/glm53-pinned-logits.patch);
the active source has been restored.

| Original model 16K/TG128 on .155 | Saved scalar control | Pinned staging |
|---|---:|---:|
| Complete prefill, seconds | 67.483 | 69.856 |
| Prefill, tokens/s | 242.789 | 234.538 |
| Decode, tokens/s | 8.489 | 7.544 |
| Prefill GPU busy union, seconds | 67.314 | 69.037 |
| Prefill GPU span minus busy, seconds | 0.152 | 0.817 |
| Prefill `hipMemcpyAsync` API sum, seconds | 0.0096 | 0.6720 |
| First chunk logits copy, HIP API / device copy, ms | 5.057 / 0.062 | 668.926 / 0.019 |
| Generated greedy IDs equal control | 128/128 | 128/128 |

The pinned run's prefill is 3.40% slower; the decode path was not changed,
so its 11.12% rate decrease is not assigned to this edit. The pinned buffer
did not prevent a long host API call even though the actual GPU copy was
brief. These are one instrumented .155 observation per column, not a .157
performance qualification or proof of the cause of the earlier 14.9-second
call. The patch is rejected from the active branch; no numerical or semantic
quality improvement is claimed from matching 128 greedy IDs.

The first planned run exited 1 before opening the GPU because sandboxed ROCm
reported no capable device. Its artifacts, actual exit, release and
independent strong closure are retained. The direct-device retry used the
same executable and physical IDs; child/runner/analyzer exited 0 and strong
closure verified retired owned processes/groups, empty KFD, free original
lease and unchanged six-field model identity. CPU peak was 94.875°C against
the 98°C CPU limit. Release focused CTests pass 3/3. The sandboxed sanitizer
run exited 8 because LeakSanitizer cannot operate under ptrace; ASan/UBSan
with leak detection disabled pass 2/2. This is not a LeakSanitizer pass.
Four peer start and four final notices were attempted but the local MCP
transport failed; delivery is not claimed. No .157 GPU/model access, foreign service/process,
dependency installation, tuning, conversion or cleanup occurred.

The next high-cost work remains on repeated numerical kernels: paired IQ2
(10.55 s), sparse PV (8.18 s), Q2 down (6.81 s) and scalar index scores
(5.08 s) in the saved control. A new candidate needs a specific original-format
load/compute mechanism and a same-input quality check before another model
run. Pinned host staging is not a substitute for those kernel improvements.

- [Frozen first plan and failed output](../config/glm53-pinned-logits-model16k-155-r1-plan.json),
  [direct retry plan](../config/glm53-pinned-logits-model16k-155-r2-plan.json)
- [Machine-readable decision](../config/glm53-pinned-logits-trial.json)
- [Verified retry trace attribution](../config/glm53-pinned-logits-model16k-attribution.json),
  [benchmark output](../evidence/glm53-pinned-logits-model16k-155-r2/bench.jsonl)
- [Failed-run closure](../evidence/glm53-pinned-logits-model16k-155-r1/strong-closure.json),
  [direct-run closure](../evidence/glm53-pinned-logits-model16k-155-r2/strong-closure.json)
