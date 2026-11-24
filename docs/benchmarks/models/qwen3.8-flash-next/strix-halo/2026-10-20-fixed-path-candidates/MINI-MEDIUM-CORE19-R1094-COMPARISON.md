<!-- SPDX-License-Identifier: MIT -->
# Core-19 with medium thinking, embedded MTP and ROCm 10

R1094 completed one original attempt on each of the 19 tasks. LIE used the original antirez Q2 model with a 262144-token context. The published Gufo run used UD-Q4_K_XL with a 133760-token context and MTP-7. The Gufo record does not specify thinking effort. Durations include the agent, environment and verifier.

| Task | LIE | LIE wall time | Gufo wall time | LIE parser rejections | LIE empty terminal waits |
|---|---|---:|---:|---:|---:|
| break-filter-js-from-html | PASS | 0:17:15 | 0:17:24 | 0 | 0 |
| fix-ocaml-gc | PASS | 0:24:35 | 1:07:54 | 0 | 4 |
| pypi-server | PASS | 0:05:55 | 0:16:32 | 0 | 0 |
| nginx-request-logging | PASS | 0:05:24 | 0:06:16 | 1 | 0 |
| git-leak-recovery | PASS | 0:03:01 | 0:05:47 | 0 | 0 |
| fix-git | PASS | 0:04:05 | 0:05:04 | 0 | 0 |
| cobol-modernization | PASS | 0:07:16 | 2:25:22 | 0 | 0 |
| regex-log | PASS | 0:13:23 | 0:16:44 | 0 | 0 |
| headless-terminal | FAIL | 1:05:12 | 1:23:50 | 29 | 31 |
| mailman | FAIL | 1:09:02 | 1:06:24 | 0 | 0 |
| sqlite-with-gcov | PASS | 0:06:36 | 0:15:38 | 0 | 2 |
| sparql-university | PASS | 0:08:55 | 0:20:56 | 0 | 0 |
| llm-inference-batching-scheduler | PASS | 0:40:20 | 2:02:20 | 0 | 3 |
| configure-git-webserver | PASS | 0:05:58 | 0:24:34 | 0 | 0 |
| build-cython-ext | PASS | 0:24:39 | 1:34:07 | 0 | 0 |
| extract-elf | PASS | 0:19:06 | 1:00:04 | 0 | 0 |
| openssl-selfsigned-cert | FAIL | 0:04:34 | 0:10:44 | 1 | 0 |
| overfull-hbox | PASS | 0:15:14 | 0:14:50 | 0 | 0 |
| mteb-retrieve | PASS | 0:18:18 | 0:34:07 | 1 | 4 |
| **All 19 tasks** | | **5:58:48** | **13:48:35** | **32** | **44** |
| **16 tasks passed by both** | | **3:39:59** | **11:07:38** | | |

Times are rounded to seconds after aggregation. Gufo passed all 19 tasks. The end-to-end times depend on the generated solutions and the two runs used different configurations.

### Failures and warnings

- **headless-terminal** left the output file present after the cancellation test.
- **mailman** failed to deliver the expected announcement in the join/announce/leave test.
- **openssl-selfsigned-cert** generated a verification script whose Python process could not import cryptography.

Harbor recorded zero task exceptions. Across 401 native replies the parser rejected 32, including two empty final answers. The agent sent 44 terminal calls with an empty keystroke string. It also sent 32 single newlines during `headless-terminal`. The original LIE audit grouped both under 76 empty waits. One token repetition episode was recorded. [Corrected counts for each task](../../../../../development/validation/mini-native-terminal-waits-r1248-2026-11-19.json).

The native parser returned warnings on 57 of the 401 replies. It accepted 26 of these replies and rejected 31. The `headless-terminal` task accounted for 47 of the 57 warning-bearing turns. [Verified native warning counts](../../../../../development/validation/mini-native-warning-feedback-2026-11-19.json).

In `headless-terminal`, 26 of 29 rejected answers stopped just after opening
another command object. Turns 47–54 spent 2 min 14 s in decode on eight
consecutive rejected replies. Turn 55 produced an accepted reply. The 31
headless replies that requested only an empty terminal poll consumed 2 min
55 s of model decode. Their terminal calls requested a total of 4 min 41 s
of minimum waiting time. The actual time spent waiting at the terminal was
not recorded per call. Across all
medium tasks, the 32 rejected replies accounted for 7 min 43 s of decode.
These intervals are already included in the wall times above.
[Recovery audit](../../../../../development/validation/mini-parser-recovery-inputs-r1244-2026-11-19.json).

The medium headless terminal recording shows a 36 min 41 s gap between a
filesystem-wide search and the next shell prompt. During the gap the PTY
received 80 literal `C-c` strings followed by Enter and 13 Ctrl+C bytes.
Four parser messages advised the agent to add Enter to ten correctly encoded
Ctrl+C inputs. After each message the next PTY input was the literal spelling.
Twenty-five of the 31 poll turns had no terminal output. These intervals
include model inference and overlap the times above.
[Native input and output audit](../../../../../development/validation/mini-headless-terminal-polls-r1249-2026-11-19.json).

### November 19 follow-up on two original tasks

R1246 used the same LIE server binary, original Q2 weights, medium thinking
and embedded MTP. It moved the repetition penalty onset from 8 to 11 tokens
and adjusted the multiplier from 1 to 5.359375. Each task ran once.

| Task | LIE medium R1094 | LIE medium R1246 | Gufo published | R1246 core PP / TG (tok/s) |
|---|---:|---:|---:|---:|
| headless-terminal | FAIL · 1:05:12 | PASS · 0:04:39 | PASS · 1:23:50 | 1178.20 / 39.84 |
| sparql-university | PASS · 0:08:55 | PASS · 0:08:21 | PASS · 0:20:56 | 1136.87 / 40.17 |

Headless took 7 agent replies, down from 135. Parser rejections went from 29
to zero and empty waits from 31 to zero. SPARQL took 9 replies, down from 10.
It had zero parser rejections in both runs. Task order, container hostnames
and unseeded generation limit causal timing comparisons. R1246 measured 2/2.
The full-suite result above is 16/19.
[Task and verifier evidence](../../../../../development/validation/mini-dry-onset11-original-result-r1246-2026-11-19.json).

### November 19 transfer to the other medium verifier failures

R1247 used the same compensated profile as R1246. Both original tasks
finished in one attempt. Wall times include setup, agent and verifier.

| Task | LIE medium R1094 | LIE medium R1247 | Gufo published | R1247 core PP / TG (tok/s) |
|---|---:|---:|---:|---:|
| openssl-selfsigned-cert | FAIL · 0:04:34 | PASS · 0:02:45 | PASS · 0:10:44 | 1167.65 / 43.57 |
| mailman | FAIL · 1:09:02 | PASS · 0:47:28 | PASS · 1:06:24 | 1160.02 / 37.98 |

OpenSSL passed all six checks. Mailman passed all three, including delivery
of the announcement and confirmation of unsubscription. The two tasks produced
34 replies, zero parser rejections and one empty terminal poll. Mailman's verifier
reported nine deprecation warnings. Its agent encountered errors configuring
the service, including an undefined list variable. The final verifier passed.

Mailman generated 71,965 tokens, of which 62,220 were reasoning tokens. The
earlier medium trial generated 138,089, of which 128,318 were reasoning tokens.
Model decode took 31 min 35 s versus 59 min 49 s. In both tasks the first different
accepted token preceded any target repetition penalty. The observations support
a shorter generated trajectory. Attribution to the profile requires replication.
[Task receipts, timings, errors and closure](../../../../../development/validation/mini-original-transfer-result-r1247-2026-11-19.json).

### November 19 regression on regex-log and build-cython-ext

Both original tasks passed on the first attempt with embedded MTP and ROCm 10.
The two Gufo trials also passed on their first attempt.

| Task | Earlier LIE medium | Updated LIE medium | Gufo | Updated core PP / TG (tok/s) |
|---|---:|---:|---:|---:|
| regex-log | 0:13:23 | 0:25:10 | 0:16:44 | 1229.11 / 41.58 |
| build-cython-ext | 0:24:39 | 0:43:20 | 1:34:07 | 1164.28 / 41.30 |

Regex took 5 replies and generated 56,049 tokens. Gufo reported 7 replies
and 18,071 output tokens. The first LIE reply alone used 41,879 reasoning
tokens. Its additional decode time accounted for 9 min 02 s of the 11 min
47 s difference from the earlier medium trial.

Cython took 40 replies and generated 53,928 tokens. Gufo reported 58 replies
and 60,642 output tokens. Harbor rejected one empty reply and accepted the
next. The agent spent 23 min 18 s in model API calls. It requested 14 min
50 s of terminal command intervals across 126 commands. A separate PTY check
measured 2 min 53 s with a quiet prompt between consecutive commands in the
same reply. Requested intervals can include useful background work.

The updated configuration has six first-attempt passes across the three
selected two-task windows. The latest full medium score is 16/19. Attribution
of time or quality differences to DRY remains open with unseeded runs.
[Two-task measurements and linked verifier evidence](../../../../../development/validation/mini-heldout-medium-regression-r1250-2026-11-19.json).

### Selected medium profile across six November 19 windows

Each row reports the first original attempt for the selected profile. The time includes setup, model calls, terminal commands and verification. Gufo passed all 17 tasks shown.

| Task | LIE outcome | LIE wall time | Gufo wall time |
|---|---|---:|---:|
| fix-ocaml-gc | Setup exception | 0:02:36 | 1:07:54 |
| pypi-server | PASS | 0:04:44 | 0:16:32 |
| nginx-request-logging | PASS | 0:03:23 | 0:06:16 |
| fix-git | PASS | 0:04:04 | 0:05:04 |
| cobol-modernization | PASS | 0:11:26 | 2:25:22 |
| regex-log | PASS | 0:25:10 | 0:16:44 |
| headless-terminal | PASS | 0:04:39 | 1:23:50 |
| mailman | PASS | 0:47:28 | 1:06:24 |
| sqlite-with-gcov | PASS | 0:09:15 | 0:15:38 |
| sparql-university | PASS | 0:08:21 | 0:20:56 |
| llm-inference-batching-scheduler | PASS | 1:17:35 | 2:02:20 |
| configure-git-webserver | Verifier failed | 0:08:46 | 0:24:34 |
| build-cython-ext | PASS | 0:43:20 | 1:34:07 |
| extract-elf | PASS | 0:08:21 | 1:00:04 |
| openssl-selfsigned-cert | PASS | 0:02:45 | 0:10:44 |
| overfull-hbox | Setup exception | 0:02:36 | 0:14:50 |
| mteb-retrieve | Verifier failed | 0:25:39 | 0:34:07 |
| **Tasks both passed** | **13** | **4:10:33** | **11:03:59** |

LIE completed 12 of the 13 shared passes faster. On `regex-log`, LIE took 25:10 and Gufo took 16:44. The two setup exceptions occurred before model inference. [Per-task receipts and exact durations](../../../../../development/validation/mini-selected-medium-core19-2026-11-19.json).

The Gufo first-input count matched the pinned `xhigh` rendering for every task. Gufo did not publish its deployment arguments. On the 15 tasks with model replies in both runs, Harbor rejected four intermediate LIE replies and seven Gufo replies. Both systems recovered on the next turn in all eleven cases. [Per-task prompt and parser comparisons](../../../../../development/validation/mini-gufo-first-effort-and-parser-2026-11-19.json).

[Original LIE receipts and exact seconds](../../../../../development/validation/mini-dry-length8-full-original-result-r1094-2026-11-15.json) · [Anomaly register](../../../../../Q2-TERMINAL-BENCH-ANOMALIES.md) · [Published Gufo data at the compared revision](https://github.com/kyuz0/terminal-bench-mini/blob/60739af26cf4714792e215675a0e033eff042c12/docs/data.json).
