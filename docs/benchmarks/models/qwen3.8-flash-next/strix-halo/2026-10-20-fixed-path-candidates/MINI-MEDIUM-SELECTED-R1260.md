<!-- SPDX-License-Identifier: MIT -->
# Original Mini tasks with the selected medium profile

10 of 10 distinct tasks passed on their first attempt across five runs. All five runs used the same Q2 weights, LIE binary, embedded MTP and ROCm 10. DRY used allowed length 11, multiplier 5.359375, base 1.75 and a 64-token history. The previous full medium campaign used different DRY settings and scored 16/19.

| Original task | LIE | LIE wall | Gufo wall | LIE parser rejections | LIE warning-only turns | LIE empty terminal inputs |
|---|---|---:|---:|---:|---:|---:|
| headless-terminal | PASS | 0:04:39 | 1:23:50 | 0 | 0 | 0 |
| sparql-university | PASS | 0:08:21 | 0:20:56 | 0 | 0 | 0 |
| openssl-selfsigned-cert | PASS | 0:02:45 | 0:10:44 | 0 | 0 | 0 |
| mailman | PASS | 0:47:28 | 1:06:24 | 0 | 1 | 1 |
| regex-log | PASS | 0:25:10 | 0:16:44 | 0 | 2 | 0 |
| build-cython-ext | PASS | 0:43:20 | 1:34:07 | 1 | 0 | 0 |
| fix-git | PASS | 0:04:04 | 0:05:04 | 0 | 2 | 0 |
| nginx-request-logging | PASS | 0:03:23 | 0:06:16 | 1 | 0 | 0 |
| pypi-server | PASS | 0:04:44 | 0:16:32 | 0 | 0 | 0 |
| sqlite-with-gcov | PASS | 0:09:15 | 0:15:38 | 1 | 0 | 0 |

The Cython, nginx and SQLite rejections each included a warning in the parser’s repair message. The warning-only column counts accepted replies with a warning. [Both warning counts per task](../../../../../development/validation/mini-sqlite-live-stop-r1262-2026-11-19.json).

On these same ten tasks, the previous medium run passed 7/10 and the selected profile passed 10/10. Across 262 and 137 replies respectively, parser rejections fell from 31 to 3 and turns with warnings fell from 52 to 8. Headless alone accounted for 29 of the earlier rejections. Each run used unseeded generation. [Matched-task replay and trajectory hashes](../../../../../development/validation/mini-native-warning-feedback-2026-11-19.json).

The server recorded 0 token-loop episodes across 137 scored agent replies. Wall time summed over these ten tasks was 2:33:11 for LIE and 5:36:14 for Gufo. Durations include environment setup, the agent and the verifier. An empty terminal input is a zero-length keystroke string.

The published Gufo run used UD-Q4_K_XL, MTP-7 and a 133760-token context. Its published metadata omits thinking effort. LIE used Q2 and a 262144-token context. Both model and trajectory can affect elapsed time. [Gufo Core-19 results](https://kyuz0.github.io/terminal-bench-mini/).

## Evidence

Each record gives the native result, wall time and parser diagnostics for its two original tasks.

- [Headless and SPARQL](../../../../../development/validation/mini-dry-onset11-original-result-r1246-2026-11-19.json).
- [OpenSSL and Mailman](../../../../../development/validation/mini-original-transfer-result-r1247-2026-11-19.json).
- [Regex and Cython](../../../../../development/validation/mini-heldout-medium-regression-r1250-2026-11-19.json).
- [Git and nginx](../../../../../development/validation/mini-heldout-medium-r1257-2026-11-19.json).
- [PyPI and SQLite](../../../../../development/validation/mini-heldout-medium-r1260-2026-11-19.json).

[Previous full medium run and all 19 reference times](MINI-MEDIUM-CORE19-R1094-COMPARISON.md).
