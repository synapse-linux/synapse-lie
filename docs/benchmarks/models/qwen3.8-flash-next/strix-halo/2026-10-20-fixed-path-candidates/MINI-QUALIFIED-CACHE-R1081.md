<!-- SPDX-License-Identifier: MIT -->
# Original Mini: qualified C17 cache, 2026-11-14

R1081 runs exactly two original Mini tasks once each with unchanged Harbor,
Terminus, parser, task and verifier sources. Both PASS with reward 1 and no
exception. This is a selected two-task result, not a full Core-19 score.

| Original task | Native task wall | Whole runner wall | Core PP, token/s | Core TG, token/s | Reasoning tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| break-filter-js-from-html | 977.679944 s (16m18s) | 982.761556 s | 1135.138 | 36.760 | 25,167 |
| llm-inference-batching-scheduler | 2018.762018 s (33m39s) | 2023.944940 s | 1189.570 | 37.219 | 47,076 |

Task wall time comes from original trial timestamps. Runner wall includes its
complete CLI invocation. PP/TG are independently recomputed shared-core token/
executor-duration deltas over each task; they exclude external command waits
and are not fixed-prompt kernel benchmarks. MTP drafts are not output tokens.

The previous R1069 selected tasks passed in 1929.203424 s (32m09s) and
3418.245346 s (56m58s), with 51,015 and 73,051 reasoning tokens. Those are
single application observations with different generated work. The reduction
does not isolate a causal cache speedup. The separate R1079 fixed-input cache
qualification established bit-identical initial rows, equal outputs and saved
prefill in its bounded cases; it is not universal live-state equivalence.

## Remaining generated-content errors

The fully retired audit decodes and joins all 43 physical/native turns:

| Task | Turns | Parser rejections | Empty finals | Accepted commands |
| --- | ---: | ---: | ---: | ---: |
| break-filter-js-from-html | 11 | 0 | 0 | 20 |
| llm-inference-batching-scheduler | 32 | 16 | 3 | 30 |

Scheduler's rejections are 12 `NO_JSON_OBJECT`, three `EMPTY_FINAL` and one
`INVALID_JSON`. Physical answers match the native parser in every turn; no
reply, command, channel or task verdict was repaired. The three empty replies
are real end-of-turn STOPs after 3716/754/2591 reasoning tokens, with no thinking
cap or requested stop string. They have RAM prefix hits of 12288/18432/18432
tokens and zero resident-prefix hits. Earlier empty stops also occurred without
cache reuse. Their original terminal logits/RNG remain uncaptured; neither
universal cache blame nor a complete sampler/neural explanation is established.

The exact accepted-token loop detector reports zero episodes. The bounded
nonempty command/feedback three-copy search also finds no cycle. Neither
observation proves freedom from semantic loops. The anomaly checklist remains
three closed and five open; both PASSes do not close generation-quality items.

## Frozen configuration and retirement

Server SHA256 `563096bf189f271c186dcd71896711b2849275c0994f68c6c2407579aaee66b6`,
C17 cache commit `da5e994d0`, unchanged numerical archives and original read-only
Qwen Q2 weights. C1, context 262144, chunk2048, F16 KV/native RoPE, automatic RAM,
live-session cache on, SSD off, embedded MTP, ROCm10. Medium reasoning, no numeric
cap; T1/K20/P0.95, DRY1/base1.75/allowed4/window64 with colon/asterisk/quote
breakers. Original agent timeout 10800 s per task, window 25200 s, CPU ceiling 100 C.

Plan SHA256 `41c36f60f8cbe1cdd57e1d1dac9dfe2a4dcefb181b77a9f586eadf2bc1cb8ad8`.
Admission 13:07:54 UTC, release 13:58:46 UTC. All 527 collected inventory hashes,
review, strong closure and independent external retirement checks pass. Two
owned-process/group/KFD scans are empty and owned containers are absent. The
owner-waived five-FD policy remains explicit; no acquired locks or peer ACKs
are claimed. No policy default, production deployment or future window follows.

Strong SHA256 `c81019fca4b632048c1b54b8c020737b714a08c059c62235a9e5b5605e6106cd`;
release SHA256 `88f64b2181a46f55920fe9832fd57b53756f843c200322d134f218cd556557dd`.

[Final source/receipt-bound result](../../../../../development/validation/mini-qualified-cache-original-result-r1081-2026-11-14.json) ·
[Closed physical/native audit](../../../../../development/validation/mini-qualified-cache-completed-native-audit-r1085-2026-11-14.json).
