<!-- SPDX-License-Identifier: MIT -->
# Original break-filter capture: PASS with generation anomalies

R917's single original task completes with reward1, no native exception, in
**4125.030831s (68:45)**. The original R913 result remains PASS3031.914219s
(50:32); these are separate attempts, not a merged score or isolated speed test.
R917 uses the same saved original-F32 server, medium/budget0, embeddedMTP,
portable AMD ROCm10, context262144/chunk2048/autoRAMKV/liveON and16K output cap.
Original Mini/Harbor/parser/verifier and inputs are unchanged.

| Observation | R917 retained result |
| --- | ---: |
| Scored completed core requests | 29 |
| Unscored admission requests | 4 |
| Primary native agent steps | 20 |
| Reasoning LENGTH at16384 output tokens | 9 |
| Natural STOP with no final answer | 5 |
| Original-parser rejection: empty final | 5 |
| Original-parser rejection: invalid JSON | 1 |
| Exact repeated-output responses / episodes | 8 / 9 |
| Complete retired physical-ID captures | 33 |
| Collection hashes verified | 444 |

The canonical C17 detector is replayed on accepted physical output IDs with
max_period256/min_repetitions4/min_tokens128. Counts agree with the saved core
counters. Repetition is a symptom, not a semantic or task-quality verdict.
Fourteen accepted primary turns are normalized prose, not raw JSON; only the
six genuine rejected raw responses are passed to the original parser. The
previously unbound companion parser is now hash-pinned on the original host.
Nine original recursive LENGTH recoveries explain29calls versus20primary steps.
The invalid nonempty JSON reaches a native property-name syntax error inside
the final content; a byte-level model-output/HTTP reconstruction remains open.

All five natural answerless STOPs have known selected terminal metadata, open
reasoning, no closing marker, no pending close fragment and no stop-string
match. The first anomalous request has2100physical input IDs and zero cached/
live-cached tokens. Its predecessor is a successful875-token original task
turn. These complete captures permit a matched replay; they do not prove an
MTP, cache, numeric-kernel or template cause. No gold answer is supplied.

## Serving defaults must be distinguished from the original benchmark

The original requests contain model/messages and omit numeric sampling/output
limits. LIE resolves missing sampling to greedy0 and this serving composition
explicitly applies a16384output limit. Nine observed truncations hit that cap.
The independently fetched MIT Gufo source atf783fedb sets an omitted output
limit to EOS/remaining context; its Qwen thinking preset is temperature1,
top-k20/top-p0.95 and preserves explicit overrides, including zero. Source
hashes and exact locations are bound in the validation record. The published
Gufo comparison run does not record actual sampling or output cap, so these
source defaults cannot be presented as that run's proven configuration.

R920 is a separate bounded AR/MTP diagnostic on the same saved warmup/target
HTTP requests and physical inputs. It changes only MTP mode, not the prompt,
numeric sampling or16K cap. It does not execute tasks or change the R917 score.
No generation-policy fix or default promotion has yet been qualified. The
seven remaining stable anomaly items stay open.

[Source-bound validation](../../../../../development/validation/mini-capture-audit-r919-2026-11-12.json).

## R920: same anomaly and bit-identical accepted output without MTP

The controlled replay is complete: four requests, independent review pass,
63verified hashes and external strong retirement/release pass. Both modes
receive the exact875-token warmup and2100-token target. Physical IDs match the
original capture; reported cached/live-cached tokens remain zero in each arm.

| Request | AR accepted output | MTP accepted output | Completion |
| --- | ---: | ---: | --- |
| Warmup | 223 | 223 | STOP, final answer present in both |
| Target | 16384 | 16384 | LENGTH, all reasoning, no final in both |

All16384target IDs are identical between AR, MTP and the original R917 response.
The target does not contain an exact periodic run meeting the canonical
256/4/128detector policy. Its long reasoning/truncation is distinct from the
other eight repeated-output responses in R917. This reproduces the first
truncation without requiring MTP or a prefix-cache hit; it does not classify
all later answerless EOS/invalid-JSON cases or prove every kernel correct.
No generation token is forced and the original score remains unchanged.

R921 now separates two settings on the same captured message values: one arm
keeps greedy sampling and changes only the output bound to context262144;
two other arms retain16K and use the pinned Gufo Qwen thinking preset with
predeclared seeds42/43. These are controlled diagnostic replications, not
benchmark retries or a new default. Kernel/binary/message inputs remain fixed.
Results and original-task requalification are still required before promotion.

[R920 validation](../../../../../development/validation/mini-ar-mtp-matched-r920-2026-11-12.json).
