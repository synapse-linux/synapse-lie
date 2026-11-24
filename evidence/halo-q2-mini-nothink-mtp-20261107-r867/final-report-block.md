<!-- SPDX-License-Identifier: MIT -->
# Original Terminal Bench Mini, no thinking and MTP: R867

**Completed: 19/19 tasks, 12 PASS, 6 verifier FAILs and 1 exception.**
Released on 2026-11-07 at 15:18:52 UTC. All792 collected artifact hashes,
independent operational review and both external retirement scans pass.
This verifies complete execution and retirement; the suite does not pass every task.

Original Mini/Harbor/tasks/sampling/timeouts remain unchanged, with one attempt
per task. `--thinking off --mtp` uses the embedded predictor. All19 tasks
have zero reasoning tokens and actual MTP drafts: 182257 drafted /
161249 accepted tokens in their original task diagnostics.
Draft/acceptance counters do not establish causal throughput or quality gains.

| Original task | Native outcome | Task wall time |
| --- | --- | --- |
| break-filter-js-from-html | BadRequestError | 62m50.376s |
| fix-ocaml-gc | PASS | 23m09.716s |
| pypi-server | PASS | 4m01.667s |
| nginx-request-logging | PASS | 4m31.159s |
| git-leak-recovery | PASS | 3m26.878s |
| fix-git | PASS | 2m54.362s |
| cobol-modernization | PASS | 4m50.418s |
| regex-log | FAIL | 8m38.484s |
| headless-terminal | PASS | 4m04.945s |
| mailman | FAIL | 13m29.058s |
| sqlite-with-gcov | PASS | 6m13.534s |
| sparql-university | FAIL | 11m15.280s |
| llm-inference-batching-scheduler | FAIL | 18m00.429s |
| configure-git-webserver | FAIL | 3m41.190s |
| build-cython-ext | PASS | 27m12.769s |
| extract-elf | PASS | 6m51.602s |
| openssl-selfsigned-cert | PASS | 2m43.245s |
| overfull-hbox | FAIL | 3m51.664s |
| mteb-retrieve | PASS | 15m21.754s |

Sum of original task wall times: **227m08.531s**.
Admission-to-release scope: **229m21.700s**. These are different
timing intervals and include task execution beyond inference. Per-task server
PP/TG diagnostics are retained in the CSV; they are heterogeneous request
measurements, separate from canonical PP2048/TG128 corpus-walk throughput.

Plan SHA256: `5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3`.
Strong closure SHA256: `94bfbfdfeb4ed3e5c6a893ceda3212cf7d1832ca260c82ee71b8fc8ed0412193`.
Release SHA256: `5b849664b8ad1a59fbbc23711ccd721c7f15c21597fe09db245ea413e9e3e7a4`.
Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r867/`, including
`final-summary-projection.json` and `final-task-results.csv`. Original failures
and native task receipts remain unchanged. No retry or future grant.
R848 remains preserved as a separate free-generation trial; these results
do not isolate a causal gain from the HTTP-only relink.

## Earlier observations during the run
