<!-- SPDX-License-Identifier: MIT -->
# Original Mini: no-quote DRY experiment R1035

Completed2026-11-14: **16 PASS / 3 FAIL / 1 exception**, all19original tasks,
one attempt each, original order, concurrency1. The exception overlaps the
three failures. Mini, Harbor, tasks and verifier were not patched or retried.
The retained baseline is17PASS/2FAIL/no exception; this independent generated
trajectory is not an isolated causal quality comparison. The candidate is
**not promoted**.

Profile: original Q2, saved F32 server, retained ROCm10 runtime/native RoPE,
context262144, chunk2048, embedded MTP, medium thinking without a numeric cap,
auto-RAM KV. The sole generation-policy delta removes the double-quote DRY
breaker; newline/colon/asterisk remain. PP/TG below are canonical phase rates
for each task's actual varying workload, not a fixed-input throughput benchmark.

| Task | Outcome | Task wall mm:ss | PP tok/s | TG tok/s |
| --- | --- | ---: | ---: | ---: |
| break-filter-js-from-html | PASS | 7:42 | 1265.9 | 36.70 |
| fix-ocaml-gc | PASS | 23:38 | 1293.8 | 38.44 |
| pypi-server | PASS | 5:12 | 1215.8 | 42.53 |
| nginx-request-logging | PASS | 3:05 | 1233.0 | 45.70 |
| git-leak-recovery | FAIL | 8:03 | 1279.5 | 38.59 |
| fix-git | PASS | 4:15 | 1284.4 | 37.69 |
| cobol-modernization | PASS | 17:58 | 1296.0 | 38.03 |
| regex-log | PASS | 66:07 | 1291.1 | 37.39 |
| headless-terminal | PASS | 22:23 | 1203.9 | 39.63 |
| mailman | PASS | 47:05 | 1271.8 | 36.81 |
| sqlite-with-gcov | PASS | 8:09 | 1204.6 | 40.64 |
| sparql-university | PASS | 111:45 | 1262.5 | 46.34 |
| llm-inference-batching-scheduler | FAIL / timeout | 181:08 | 1205.4 | 39.49 |
| configure-git-webserver | FAIL | 7:30 | 1174.9 | 40.05 |
| build-cython-ext | PASS | 62:32 | 1257.8 | 38.33 |
| extract-elf | PASS | 38:56 | 1260.4 | 37.03 |
| openssl-selfsigned-cert | PASS | 18:48 | 1262.1 | 40.44 |
| overfull-hbox | PASS | 17:13 | 1241.7 | 37.36 |
| mteb-retrieve | PASS | 23:33 | 1275.4 | 37.60 |

Task walls come from the original Harbor start/finish receipt. Whole CLI time,
model phase time, requested tool durations and actual tool execution are
separate quantities. A task PASS does not establish absence of loops or
malformed replies: the saved SPARQL reasoning cycle and Cython parser rejects
remain retained. The scheduler failure includes58rejected received replies,
35consecutive rejections and a final cancelled call; the task timed out.
Git-leak and configure retain their original zero rewards without exceptions.

All2784inventoried artifacts hash-verify; external process/group/container,
KFD, port and model-metadata retirement checks pass. The original frozen review
exits1at its all-captures-complete assertion. There are496complete captures and
one incomplete zero-job-ID metadata record, alongside an independently counted
retired cancellation. Its missing IDs are not reconstructed and its identity
is not joined to that cancelled job. The original failed review, failed strong
operational flag and release flag remain unchanged. The supplemental review
qualifies native receipts and external release readiness only.

[Final results and receipt hashes](../../../../../development/validation/mini-no-quote-suite-final-r1056-2026-11-14.json).
[Stable anomaly register](../../../../../Q2-TERMINAL-BENCH-ANOMALIES.md):3closed/5open.

## Anomalies retained in the original attempts

491native primary replies match physical generation exactly. The original
SPARQL output-length recovery accounts for one additional physical response;
the cancelled final response has no retained complete vector. The original
parser rejects87responses, including26empty finals, and emits89warning turns.
28rejections occur in passing tasks. These are generated-content findings,
not UTF8/channel corruption or permission to alter the original harness.

| Task | Received native turns | Parser rejects | Warning turns | Empty STOP finals |
| --- | ---: | ---: | ---: | ---: |
| break-filter-js-from-html | 9 | 1 | 0 | 0 |
| fix-ocaml-gc | 21 | 0 | 0 | 0 |
| pypi-server | 7 | 0 | 0 | 0 |
| nginx-request-logging | 3 | 0 | 0 | 0 |
| git-leak-recovery | 14 | 1 | 0 | 0 |
| fix-git | 8 | 0 | 1 | 0 |
| cobol-modernization | 22 | 3 | 8 | 0 |
| regex-log | 20 | 7 | 6 | 6 |
| headless-terminal | 24 | 0 | 4 | 0 |
| mailman | 36 | 2 | 1 | 0 |
| sqlite-with-gcov | 18 | 0 | 0 | 0 |
| sparql-university | 20 | 5 | 3 | 2 |
| llm-inference-batching-scheduler | 115 | 58 | 59 | 13 |
| configure-git-webserver | 11 | 0 | 0 | 0 |
| build-cython-ext | 68 | 5 | 2 | 1 |
| extract-elf | 22 | 5 | 5 | 4 |
| openssl-selfsigned-cert | 25 | 0 | 0 | 0 |
| overfull-hbox | 23 | 0 | 0 | 0 |
| mteb-retrieve | 25 | 0 | 0 | 0 |

[Count-only reconciliation](../../../../../development/validation/mini-final-anomalies-r1058-2026-11-14.json). No exact nonempty command-feedback three-cycle is detected; semantic loops are not excluded and the SPARQL reasoning cycle remains retained.
