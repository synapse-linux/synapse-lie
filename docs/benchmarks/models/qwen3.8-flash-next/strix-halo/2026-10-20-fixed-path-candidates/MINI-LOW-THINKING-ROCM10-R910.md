# Named thinking levels and original MTEB diagnostic — R910

The requested lower-thinking run used `--reasoning-effort low`, embedded MTP
and a portable ROCm10 runtime on `.157`. One original `mteb-retrieve` attempt
finished with reward0 and no native exception. Its result file exists, but the
original data comparison fails. This does not close the task-quality gap or
replace the earlier complete R908 score of18/19.

## Named effort contract

| Level | Current Qwen rendering |
|---|---|
| `none` | Thinking disabled |
| `minimal` | Short-reasoning instruction, identical to `low` |
| `low` | Short-reasoning instruction |
| `medium` | Thinking enabled, no additional effort instruction |
| `high` | Detailed-reasoning instruction, identical to `xhigh` |
| `xhigh` | Detailed-reasoning instruction; existing default |

These are prompt policies, not six numeric token budgets. The API already
accepted these spellings. The additive startup option uses the same C17 parser;
`--reasoning-budget` is separate and remains0 (no manual cap) in this diagnostic.
Chat Completions uses `reasoning_effort`; Responses uses `reasoning.effort`.
No global default, model template, numerical algorithm or kernel is changed.

Three actual remote CPU CTests pass for the named-level parser, ASan/UBSan
execution and the server's resolved six startup policies. The complete current
`test_chat` executable also passes normal and ASan/UBSan local checks, including
both API forms and malformed effort values. It links current C17 sources, with
no historical core/provider archive. Local leak detection is disabled because
LeakSanitizer cannot run under this sandbox's ptrace restrictions; that earlier
failure and three incomplete direct-build recipes remain preserved. The root
project was not fully configured or rebuilt for these focused controls.

## Original task result

| Configuration | Native verdict | Task wall | Reasoning tokens |
|---|---|---:|---:|
| R895, thinking ON, host ROCm7.2.4 | PASS | 00:56:34 | See retained R895 report |
| R908, xhigh, saved original-F32, host ROCm7.2.4 | FAIL | 00:31:13 | 14,133 |
| R910, low, same numerical archives, ROCm10 | FAIL | 00:14:15 | 1,513 |

R910 native checks: `test_result_exists` passes; `test_data_matches` fails.
The original runner exits0 because it completed the evaluation; that is not
a passing task verdict. There are nine scored model requests, zero backend
failures, cancellations or output-validation errors, zero detected exact-token
repeat episodes, and no forced reasoning tokens. These counters do not establish
semantic correctness or exclude every kind of semantic loop.

Task wall is855.388878s; the original CLI duration is860.250823s. Shared-core
phase rates for this generated task are PP1290.340417 and TG44.990791tok/s,
with45,463prefill tokens and4,375accepted output tokens. MTP drafts3,649and
accepts2,920are separate proposal counters, not extra output tokens. These
rates are descriptive agent work, not the canonical fixedPP2048/TG128 benchmark.

Both runtime and effort differ from R908, and generated histories differ. The
shorter single attempt is not an isolated ROCm speedup or proof that `low`
improves quality. Lower thinking did not resolve this particular content error.
No further automatic retry or full-suite rescore was performed.

## Runtime, failures and retirement

Host ROCm remains7.2.4. The server actually maps the separately staged official
AMD ROCm10 libraries; five loaded AMD library paths and hashes are verified from
`/proc/PID/maps`. The runtime contains the official
`amdrocm-core-devel10.0-gfx1151-10.0.0-4` package plus a hash-bound system-library
seed.314runtime files and three GPU-masked loader checks bind. The official
ROCm10 package's HIP component reports7.15; this is not the host7.2runtime.
No system installation, DS4 source import or DS4 container-state change occurred.

R909 is preserved as a separate failed application-admission attempt. It pointed
rocBLAS/hipBLASLt at the parent library directory rather than `library/gfx1151`.
The architecture data were already present. Its first unscored inference probe
failed, followed by the preserved n-gram retirement diagnostic; no original
MTEB attempt began. R910 corrects the runtime paths, reuses the same server, and
passes real inference/MTP/cache admission before its one task.

R910 operational review,310collected hashes and external retirement pass.
Two owned-process/group scans and KFD checks are empty; owned containers are
absent and model metadata is unchanged. The owner waived FD/port locks; no
lock acquisition/release is claimed. The retained freezer/session still perform
temporary bind availability checks on8000/19880; these are not port leases.
The later progression audit corrects the derived validation record that had
incorrectly marked port probes absent. Original run evidence and reward remain
unchanged.

- Plan: `090270c2ee32de9560d035fac131a78217ad9e54579cd4bafbdd5729b78df919`
- Strong: `c6f01b2fecbd96e7fe2a4cc05ec84f920a4b507ee464d6ad5ec8a7855033ebde`
- Release: `168b432e52b8b9ad40d2b8500d42c0c7cf66b2f5646b6cc686cb6d7b6563756b`
- External: `971bd8f644c62a6663d40e2ccf8adfeb9ca3002ed74b790e3fbdc36124006f15`

Raw private task artifacts remain local under
`evidence/halo-q2-mini-low-thinking-rocm10-20261110-r910/`.
Sanitized results and evidence hashes are in
[the validation record](../../../../../development/validation/qwen-mini-low-thinking-rocm10-r910-2026-11-10.json).

## Public Gufo comparison

The [published Mini dataset](https://raw.githubusercontent.com/kyuz0/terminal-bench-mini/main/docs/data.json)
was generated on2026-10-27; the Gufo run was exported on2026-09-26 and records
engine439a73a3, Qwen UD-Q4_K_XL, `mtp-7`, ROCm10 and context133760.
All19task content digests match our retained original suite. Gufo records19
first-attempt passes despite allowing a maximum of two attempts; all19actual
result lists contain one attempt. Its thinking level is not explicitly recorded.

| Original task | Gufo | LIE R895 | LIE R908 |
|---|---:|---:|---:|
| break-filter-js-from-html | 00:17:24 | 01:11:17 | 00:32:34 |
| fix-ocaml-gc | 01:07:54 | 00:36:34 | 00:35:31 |
| pypi-server | 00:16:32 | 00:14:06 | 00:29:22 |
| nginx-request-logging | 00:06:16 | 00:05:59 FAIL | 00:08:04 |
| git-leak-recovery | 00:05:47 | 00:04:36 | 00:04:54 |
| fix-git | 00:05:04 | 00:05:23 | 00:04:46 |
| cobol-modernization | 02:25:22 | 02:03:29 | 01:21:05 |
| regex-log | 00:16:44 | 00:12:10 | 00:22:55 |
| headless-terminal | 01:23:50 | 01:00:20 | 02:36:18 |
| mailman | 01:06:24 | 01:23:13 | 02:32:00 |
| sqlite-with-gcov | 00:15:38 | 00:10:41 | 00:12:28 |
| sparql-university | 00:20:56 | 00:19:14 | 00:23:55 |
| llm-inference-batching-scheduler | 02:02:20 | 02:33:20 | 01:33:14 |
| configure-git-webserver | 00:24:34 | 00:16:25 | 00:13:27 |
| build-cython-ext | 01:34:07 | 01:38:18 | 01:15:11 |
| extract-elf | 01:00:04 | 01:21:44 | 00:28:46 |
| openssl-selfsigned-cert | 00:10:44 | 00:10:14 | 00:11:56 |
| overfull-hbox | 00:14:50 | 00:17:57 | 00:20:28 |
| mteb-retrieve | 00:34:07 | 00:56:34 | 00:31:13 FAIL |
| **Sum of task wall times** | **13:48:35** | **14:41:34** | **13:58:07** |

Gufo scores19/19; both complete LIE runs score18/19 with zero native exceptions.
R908's summed task wall is9min32s (+1.1503%) longer than Gufo; R895 is+6.3943%.
Do not count R908's shorter failed MTEB as a successful-task speed gain.

These are sums of native task durations, not campaign elapsed time: Gufo declares
two endpoints, while these LIE runs use one. Quantization, context, engine/runtime,
generated work and incompletely documented thinking/sampling differ. The table
is not a controlled engine-performance or precision-quality comparison. The
published run is historical, not a measurement of the latest Gufo release.

Exact seconds, content-digest comparisons and public source hashes remain in
`evidence/gufo-core19-duration-comparison-20261110-r1/`. Public dataset SHA256:
`576cbc9175ca08e2b531458d6da138d82a0c61a2727a23c3471106a4343f4761`.
