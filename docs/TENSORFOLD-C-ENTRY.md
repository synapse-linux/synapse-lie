# Complete TensorFold v0.6.1 C-entry comparison

The full imported numerical engine, its official patch and the original recipe
profile run unchanged behind the C17 entry. Both entries complete 60 groups and
100 requests each on the dedicated .158 GPU. All 200 complete token-ID sequences
equal the previously qualified original HTTP witnesses. This is in-process
delegation to Python/Torch/Triton, not an autonomous C17 numerical port.

The checked [profile](../adapters/tensorfold/profile-v061.json) fixes five
262144-token windows, int8 KV, SSD PLE/ngram tables, vision on, MTP6/0.60, copy
lookup and 2048-row prefill pieces. Sampling, physical inputs, imported module
hashes and source/profile values match between the entries. The C release
executable SHA-256 is
`929d59e009f988a1088aadc23af62b30de4ef8b78b289723739ab5366a7493f9`.
Debug/Release/ASan/UBSan and separate metadata CPU qualification are recorded
in the [CPU receipt](benchmarks/2026-10-03/tensorfold-v061-c-entry/cpu.json).

## Context and published rows

The recipe README's prefill labels are 8K,16K,32K,64K,128K. Their physical
counts are 8228,16423,32805,65571,131110; these labels do not mean chunk size.
Our rows use exact physical chat-token counts 8192,16384,32768,65536.
The current comparison qualifies prompts through65536 only. Context262144 is
the configured prompt-plus-reply capacity; 2048 is the prompt-piece size and
also the separately selected maximum output count. These are distinct values.
The upstream five236K capacity and195K needle observations have not been
replicated in this comparison.

The prompt text comes from the unchanged recipe smoke inputs and synthetic
prose, rendered with the original checkpoint's tokenizer/template. The added
occupied-context workload's long-tutorial instruction is first-party and is
reported separately. EOS is honored; the requested output cap is not an
assertion that every request generates that many tokens.

## Completed matched campaign

Fresh prefill: three distinct physical inputs per point,16 output tokens and
zero model prefix hits. Values are medians; all individual values and observed
ranges are retained. The external20/30-second idle intervals are excluded from
request and group timing. C executes before Python in this campaign.

| Physical prompt | C prefill s | C tok/s | Python prefill s | Python tok/s | C speed difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8192 | 4.5085 | 1817.01 | 4.0725 | 2011.54 | -9.67% |
| 16384 | 7.1775 | 2282.69 | 7.0104 | 2337.10 | -2.33% |
| 32768 | 13.6798 | 2395.36 | 13.5745 | 2413.94 | -0.77% |
| 65536 | 27.1648 | 2412.53 | 27.1380 | 2414.92 | -0.10% |

The 8K difference prompted a focused repetition before accepting performance
continuity. Its three C timings are4.1500/4.5525/4.5085 seconds; Python gives
4.2175/4.0725/4.0461. No causal attribution to embedding, SSD, page cache or
temperature is established by these observations. OS page cache is uncontrolled.
The reverse-order control uses the same qualified executable and numerical
source, with six distinct8K inputs and fresh model-prefix state,16 outputs each.
The first campaign remains separate and is not overwritten or averaged away.

The completed repetition has seven requests per entry (one excluded warmup),
all14 generated sequences equal the corresponding original HTTP IDs, both
arms/controller0. For the added tutorial instruction this checks the first16
IDs of the original2048-token witness; it is not a second HTTP run at cap16.

| Fresh8K instruction | C prefill s | Python prefill s | C tok/s | Python tok/s | C speed difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original summary | 4.5481 | 4.5471 | 1801.19 | 1801.59 | -0.022% |
| Added long tutorial,16 outputs | 4.3090 | 4.3083 | 1901.14 | 1901.45 | -0.016% |

Each row is three distinct inputs per entry. These short controls qualify
prefill, not sustained decode. The earlier8K speed difference does not repeat
as a fixed entry penalty; its cause remains unproven. The complete-path entry's
performance continuity is accepted for these tested inputs and lengths, based
on this repetition and the completed8K–64K campaign. This is not a statistical
speedup claim or reproduction of the historical README headline workloads.
[Repeat CSV](benchmarks/2026-10-03/tensorfold-v061-prefill-repeat/requests.csv),
[all values and source continuity](benchmarks/2026-10-03/tensorfold-v061-prefill-repeat/summary.json),
[repeat graph](benchmarks/2026-10-03/tensorfold-v061-prefill-repeat/prefill.svg).

Five measured homogeneous groups per concurrency. Decode uses actual completed
token count divided by upstream `decode_s`; aggregate group throughput also
includes prefill and dispatch. These are different denominators.

| Workload | Clients | Actual output / request | C decode tok/s | Python decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Original prose | 1 | 296 | 53.52 | 53.77 |
| Original prose | 2 | 296 | 48.86 | 49.18 |
| Original prose | 4 | 296 | 41.67 | 42.01 |
| Original code, thinking on | 1 | 2048 | 65.17 | 65.28 |
| Original code, thinking on | 2 | 2048 | 59.64 | 59.87 |
| Original code, thinking on | 4 | 2048 | 51.16 | 51.72 |
| Original code, thinking off | 1 | 916 | 85.98 | 86.34 |

All outputs include reasoning and EOS. The2048-token code outputs are entirely
reasoning; thinking-off produces the916-token visible reply. MTP counters are
retained and enabled in both controls. This campaign preserves the previously
measured original workload, not the README's incompletely specified historical
63.6/96.9 headline request manifest.

Added occupied-context controls: three fresh requests per point,2048 actual
output IDs each, default thinking, no prefix hits.

| Physical prompt | C decode tok/s | Python decode tok/s |
| ---: | ---: | ---: |
| 8192 | 48.51 | 48.81 |
| 16384 | 48.91 | 49.16 |
| 32768 | 47.66 | 47.58 |
| 65536 | 44.63 | 44.95 |

[Every request in CSV](benchmarks/2026-10-03/tensorfold-v061-c-entry/requests.csv),
[all distributions, IDs hashes, timings, counters and source identities](benchmarks/2026-10-03/tensorfold-v061-c-entry/summary.json),
[prefill graph](benchmarks/2026-10-03/tensorfold-v061-c-entry/prefill.svg),
[occupied-context graph](benchmarks/2026-10-03/tensorfold-v061-c-entry/occupied-context.svg),
[prose concurrency graph](benchmarks/2026-10-03/tensorfold-v061-c-entry/prose.svg),
[code concurrency graph](benchmarks/2026-10-03/tensorfold-v061-c-entry/code.svg).
The [report tool](../tools/tensorfold-c-entry-report.py) verifies full original
HTTP IDs, exact geometry, complete exits and matching imported module hashes.

## Retirement and next gate

Both GPU arms and their controller exit0. GPU/ACPI peaks are73/84.4 C for C
and72/84.3 C for Python; minimum firmware headroom12 C in both, no thermal
violations. No host setting, fan configuration, dependency or reference service
is changed. The reference remains stopped with its full configuration preserved.

Collection verifies114 raw files,65 recorded owned identities absent, all five
source capsules unchanged and the lease available before acquisition. A fresh
postflight also verifies the collector absent, GPU free and the same lease free.
Archive SHA-256:
`7089e9bc0ea51a54b5784cc0f326c9dfc558447cf40497f850e0e9cfde277df9`.
Sources, builds, private caches and evidence are persistent outside `/tmp`.

The repetition closes the complete-path C-entry baseline gate. This C boundary returns
completed JSON and preserves upstream scheduling. Its output callbacks do not
apply owned C demand before GPU rounds. Genuine shared-core integration must
own bounded admission, credit gating, cancellation, retirement and metrics,
while retaining the whole numerical MTP/vision path inside the adapter.
Mapping it to the AR one-token executor ABI would change that path. Neither
additional callbacks nor this completed comparison qualify production reactive
inference, HTTP serving,128K/256K physical inputs or the autonomous C17 port.

Shared integration starts with the [C17 confirmed-window gate](ROUND.md).
Its numerical TensorFold admission/round hooks now pass a separate
[original-weight demand/performance campaign](TENSORFOLD-REACTIVE.md).
The production shared-core client binding remains open. The original benchmark
above did not use that new gate.

Final collection including the repetition and new core CPU qualification
verifies158 raw files,130 recorded identities absent, all eight source capsules
unchanged, GPU free and reference preserved. A fresh postflight additionally
checks the collector absent and the same lease available. Final archive SHA-256:
`373a2dea50002e03202fc5e048f27ed116ba52af1b75def1d0b1b2a733a9b7e2`.
[Final verification](benchmarks/2026-10-03/tensorfold-v061-prefill-repeat/verification.json),
[independent postflight](benchmarks/2026-10-03/tensorfold-v061-prefill-repeat/postflight.json).
