# Original Mini thinking progression — low / medium / high

The same original `mteb-retrieve` task is evaluated once at each named level,
with the same saved original-F32 server, embedded MTP, portable official AMD
ROCm10 runtime, context262144/Yarn2/chunk2048/auto RAM KV/liveON. Only the
named effort changes; original Mini/Harbor prompts, history, sampling, verifier
and10800s agent timeout are unchanged. No manual reasoning-token cap.

| Effort | Original verdict | Agent time | Verifier time | Native task wall | Reasoning tokens | Model requests | Backend errors |
|---|---|---:|---:|---:|---:|---:|---:|
| low | FAIL | 05:30 | 08:03 | 14:15 | 1,513 | 9 | 0 |
| medium | PASS | 07:10 | 07:55 | 15:47 | 3,725 | 13 | 0 |
| high | PASS | 12:33 | 07:56 | 21:11 | 9,307 | 18 | 0 |

Both medium and high pass `test_result_exists` and `test_data_matches` with no
native exception. Medium obtains the same observed success with less agent time
and reasoning. Backend failures, cancellations, output-validation errors, forced
reasoning tokens and detected exact-token repeat episodes are zero in both;
these counts do not exclude every semantic anomaly.

`minimal` shares the low instruction and `xhigh` shares the high instruction
in the current Qwen renderer. `medium` enables thinking without an extra effort
instruction. The default remains xhigh; none disables thinking. The two alias
spellings were not run again as separate prompt policies.

All native rewards and failed checks remain unchanged. This is three independent
diagnostic attempts, not a replacement full19-task score and not pass-at-three.
Differences in generated histories/tool work/routing prevent treating task time
as an isolated GPU speedup. Agent time includes tool execution; verifier time
comes from the separate native verifier interval, including original setup
and bootstrap work. These are not all GPU inference time. Single attempts do
not establish statistical quality
or a general best preset. Native checks, exact seconds, count-only anomalies,
phase rates and source/retirement hashes are in the
[validation record](../../../../../development/validation/qwen-mini-thinking-progression-r911-r912-2026-11-10.json).

Each scope is collected, independently reviewed and strongly retired before the
next fresh live admission. The owner waived FD/port locks; no lock acquisition
is claimed. Temporary bind availability checks remain, without retained locks.
No benchmark patch, model/kernel change, system
ROCm install, foreign cleanup, further automatic task retry or future grant.

Medium and high each verify310collection hashes and their original loaded
ROCm10 library bindings. External two-scan checks find owned PID/groups and KFD
empty, containers absent and model metadata unchanged. Exact plan/strong/
release/external hashes are in the validation record.

Preserved preparation failures are separate from native trials:medium's first
read-only SSH preflight encountered the local sandbox network restriction;
high's first read-only preflight refused an occupied bind before stage/admission.
A subsequent socket observation found no sockets; fresh unchanged gates then
passed. No original high task ran during that first refusal. The automatic
advancement error and a medium observer refusal after actual retirement remain
in local evidence. Original task attempts remain exactly one per level.
