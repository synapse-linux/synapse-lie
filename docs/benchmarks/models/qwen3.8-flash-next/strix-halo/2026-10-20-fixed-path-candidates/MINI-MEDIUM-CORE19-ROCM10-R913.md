# Original Core-19 medium / MTP / ROCm10 — R913

**COMPLETE: 19/19 original tasks collected; 17 PASS; 1 native exceptions.**

This is a new complete-suite attempt. Earlier R908 scores and the R910/R911/R912
single-task diagnostic outcomes are not substituted into this score. The same
saved original-F32 server, embedded MTP, portable official AMD ROCm10 runtime,
context262144/Yarn2/chunk2048/auto RAM KV/liveON and medium effort are used.
One original attempt per task, C1, no manual reasoning cap, original Mini/Harbor
prompts/history/sampling/verifiers/timeouts; no benchmark or model/kernel patch.

| Original task | LIE verdict | LIE agent | LIE verifier | LIE total | Gufo verdict | Gufo total | Total change, both PASS |
|---|---|---:|---:|---:|---|---:|---:|
| break-filter-js-from-html | PASS | 00:49:26 | 00:00:14 | 00:50:32 | PASS | 00:17:24 | +190.4% |
| fix-ocaml-gc | FAIL | — | — | 00:02:36 | PASS | 01:07:54 | — |
| pypi-server | PASS | 00:02:52 | 00:00:13 | 00:04:00 | PASS | 00:16:32 | -75.8% |
| nginx-request-logging | PASS | 00:01:54 | 00:00:13 | 00:03:02 | PASS | 00:06:16 | -51.6% |
| git-leak-recovery | PASS | 00:01:38 | 00:00:20 | 00:02:54 | PASS | 00:05:47 | -49.9% |
| fix-git | PASS | 00:03:36 | 00:00:11 | 00:04:43 | PASS | 00:05:04 | -6.9% |
| cobol-modernization | PASS | 00:09:03 | 00:00:14 | 00:10:11 | PASS | 02:25:22 | -93.0% |
| regex-log | PASS | 00:12:56 | 00:00:19 | 00:14:17 | PASS | 00:16:44 | -14.7% |
| headless-terminal | PASS | 00:26:26 | 00:00:31 | 00:27:50 | PASS | 01:23:50 | -66.8% |
| mailman | PASS | 00:34:04 | 00:00:38 | 00:35:39 | PASS | 01:06:24 | -46.3% |
| sqlite-with-gcov | PASS | 00:07:13 | 00:00:18 | 00:09:26 | PASS | 00:15:38 | -39.7% |
| sparql-university | PASS | 00:17:11 | 00:00:22 | 00:19:06 | PASS | 00:20:56 | -8.8% |
| llm-inference-batching-scheduler | PASS | 00:27:35 | 00:00:14 | 00:28:46 | PASS | 02:02:20 | -76.5% |
| configure-git-webserver | FAIL | 00:05:07 | 00:00:18 | 00:06:23 | PASS | 00:24:34 | — |
| build-cython-ext | PASS | 00:33:42 | 00:00:11 | 00:34:48 | PASS | 01:34:07 | -63.0% |
| extract-elf | PASS | 00:05:28 | 00:00:21 | 00:08:29 | PASS | 01:00:04 | -85.9% |
| openssl-selfsigned-cert | PASS | 00:02:32 | 00:00:13 | 00:03:40 | PASS | 00:10:44 | -65.8% |
| overfull-hbox | PASS | 00:09:41 | 00:00:41 | 00:11:21 | PASS | 00:14:50 | -23.5% |
| mteb-retrieve | PASS | 00:09:40 | 00:07:51 | 00:18:13 | PASS | 00:34:07 | -46.6% |

Sum of collected LIE task wall times: **04:55:54**.
Published Gufo sum of all19task wall times: **13:48:35**.
Tasks passing in both: 17; summed wall LIE04:46:55, Gufo12:16:08.

Agent intervals include tool execution. Verifier intervals include the original
bootstrap and check work. The sum of task times is distinct from campaign
elapsed time: Gufo declares two endpoints and this LIE run one. These are
descriptive end-to-end timings, not isolated GPU engine speedups. Failed-task
shorter durations do not establish gains. Exact seconds are in the adjacent CSV.

The fixed public Gufo reference is the Qwen UD-Q4_K_XL/mtp-7/ROCm10 run
exported2026-09-26, engine439a73a3, in the dataset generated2026-10-27. It
records19first-attempt passes, matching all19task-content digests. Its thinking
effort is not explicitly recorded. Quantization, context, topology and generated
work differ, so this is not a matched precision/engine or statistical quality test.
[Public source](https://raw.githubusercontent.com/kyuz0/terminal-bench-mini/main/docs/data.json).

Operational review: True; 790collection hashes verified.
External two-scan retirement passes: owned PID/groups and KFD empty, containers
absent, model metadata unchanged. FD/port locks are owner-waived; temporary bind
availability probes remain. No future GPU window is granted. Full receipt hashes
and sanitized counts are in
[the validation record](../../../../../development/validation/qwen-mini-medium-core19-rocm10-r913-2026-11-10.json).
