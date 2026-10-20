<!-- SPDX-License-Identifier: MIT -->

# Shared-core cache OFF and literal benchmark catalog — October 18, 2026

The single `--kv-cache-ram-mb 0` setting now disables RAM snapshot and idle
live-session retention in the shared C17 core. Previously resident GPU KV
could survive a zero RAM snapshot budget. The fix is one shared eligibility
check used by bench and server; it does not change target/predictor arithmetic,
kernel selection, RNG, or active attention KV. SSD remains a separate explicit
tier and was not requested here. No legacy-policy/capture/alignment workaround
is necessary.

The cache-OFF physical corpus walk also accepts this option without another
cache flag. It performs full-prefix prefill at every point and declares
`core-cold-corpus-walk-v1`. The existing cache-ON incremental reference,
`core-corpus-walk-v1`, is unchanged. Full8K prefill is not incremental PP2048.

## Catalog source and scope

The bounded C17 YAML loader and thirteen literal prompt strings come from
committed `feature/develop-features@c3628496`. The other worktree was read-only;
none of its pending source, SSD-streaming or per-job telemetry was imported.
The original catalog, provenance and licenses are byte-identical. Mixed
third-party licenses remain recorded; the complete dataset is not MIT-only.

`--suite core --prompt-type KEY` uses the raw-text core input. The loader
supports an explicit `--prompt-catalog` or the executable-relative bundle,
rejects duplicate/nonliteral/oversized YAML and records exact text/source
hashes. It does not generate, pad or wrap text. The frozen runner binds a
catalog to its staged hash before use. Slots51/52 avoid the current physical
walk's existing option bits48/49/50.

The literal `repetitive` string is Gufo's seeded passage plus its explicit
copy instruction, materialized with2048 words. It produces2376 physical IDs
here; the same text in an OpenAI Chat request produces2388 IDs. Greedy,
neutral penalties and thinking-OFF are explicit for Chat. This tests the copy
request through the shared parser/core, with no HTTP transport. It is not the
calibrated official Gufo pp2048/cached-history benchmark or its Q4 model.

## Qualification

Three focused CTests and five CLI/runner methods pass normally and under
ASan/UBSan (leak detection disabled). They cover all thirteen catalog entries,
source hashes, file/parser refusals, immutable staging, raw MTP selection,
cache-OFF and unchanged cache-ON walks. The resident fixture tests a complete
compatible continuation with **only** the zero budget changed from defaults:
both requests create/close independent sequences and reuse zero tokens.
The initial old fixture assertion that EOS lacked embedded MTP was contradicted
by the current accounting backend; acceptance on EOS and refusal on its actual
non-MTP binding are both checked. Initial nonzero logs remain preserved.

Both original-provider bench and server link in productr86, reusing the exact
qualified r81 numerical provider with F32 prefill attention OFF. No new provider
or numerical build was needed. The initial configure failure from an omitted
reference-target OFF flag is preserved; the correction matches r81's actual
configuration. Local compilation stays below98 C (observed peak79.875 C).

## Original-Q2 GPU window

Windowr87 runs AR/MTP/MTP/AR. Each arm executes one physical2/4/6/8K cold walk,
one raw repetitive-catalog command and one Chat-copy command. Chunk2048,
context133760, TG128 and C1 are fixed. Raw and Chat commands each have one
warmup and one measured request; the cold walk has no warmup. Chat retains
natural EOS, while raw/physical tests use the existing ignore-EOS contract.
All three forms use only the zero RAM budget to disable cross-request KV.

All12 commands,32 jobs including warmups and the independent review pass.
Complete128-ID outputs and physical inputs match between modes within each
workload. Every job has zero cached/live/SSD tokens and zero capture/restore
work. Original-model execution, not the synthetic tests, supplies this evidence.
Independent saved-token comparison shows the Chat output copies all128 tokens
from the passage starting at prompt index3; the raw output's longest source
span is53 tokens. Raw continuation and Chat instruction following are distinct.
These are output witnesses, not a Terminal Bench quality-suite qualification.

Rates below pool equal-token phase times across the two arms per mode. PP uses
the recorded core prefill boundary; no profiler is active. Copy PP variation is
observed, not attributed to a head kernel. The normal6/8K MTP decode deficit
persists. Prompt lookup and wider copy verification remain unfinished.

### Cold physical corpus

| Physical prompt / actual prefill | AR PP | MTP PP | AR TG | MTP TG | TG delta |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1585.33 | 1583.65 | 27.910 | 29.120 | +4.33% |
| 4096 | 1555.17 | 1554.91 | 27.941 | 30.084 | +7.67% |
| 6144 | 1538.16 | 1534.31 | 27.999 | 27.468 | -1.89% |
| 8192 | 1514.81 | 1514.66 | 27.939 | 27.368 | -2.04% |

### Literal repetitive request

| Input | Physical prompt | AR PP | MTP PP | AR TG | MTP TG | TG delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| catalog-repetitive | 2376 | 1509.56 | 1509.61 | 28.004 | 36.642 | +30.85% |
| chat-repetitive | 2388 | 1410.60 | 1481.95 | 27.983 | 35.390 | +26.47% |

All rates are tok/s. The workload, physical counts and format differences
preclude claiming a matched comparison to Gufo's published116.94 tok/s.

All57 collected hashes verify. Strong closure and external release verification
pass, with two empty owned-process/KFD scans and a matching registry release.
No owned job, lease, waiter, reservation or future grant remains. The standing
owner lock/GLM-off waivers and100 C remote ceiling are recorded in the frozen
plan. PhaseE09.V and E10–E13 remain open; no merge or publication was performed.

[Machine-readable receipt](validation/refactor-e09-v-cacheoff-catalog-2026-10-18.json)
records source/product hashes, initial failures, tests, counts and exact closure.
