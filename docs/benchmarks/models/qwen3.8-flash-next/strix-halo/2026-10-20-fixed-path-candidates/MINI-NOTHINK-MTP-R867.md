<!-- SPDX-License-Identifier: MIT -->
# Original Terminal Bench Mini, no thinking and MTP: R867

Status at 2026-11-07 11:30:30 UTC: **running, 0/19 terminal results**.
First original task `break-filter-js-from-html` started at 11:29:59 UTC.
This is a fresh execution; R848 results and failures remain preserved.

| Setting | Frozen value |
| --- | --- |
| Target/model | .157, original read-only Qwen3.8-Flash-Next Q2 |
| Thinking/MTP | `--thinking off --mtp`, embedded predictor |
| Context | 262144, Yarn2 |
| Prefill chunk/capacity | 2048/2048 |
| Concurrency/attempts | C1, one attempt per original task |
| RAM KV | Automatic, live session cache ON |
| Output cap | 16384 tokens per request |
| Task timeout | Original 10800 seconds |
| Thermal bound | CPU100C, exposed GPU limits |

Admission at 11:29:31 UTC: keeper1102428/start145214081; both masked
preflights exit0. Original Mini doctor exit0. Initial application telemetry
confirms actual MTP366drafts/363accepts and zero reasoning tokens. These counters
include the unchanged unscored admission probes; they are not task quality
or canonical performance evidence. No task verdict is available yet.

R866 links only the already committed HTTP response classification fix
`525639a18` into the qualified R790 server. Two actual normal/sanitized CTests
pass with ASan/UBSan/LSan. The complete numerical fatbin and all39 GPU images
are byte-identical; original model archives remain unchanged. Experimental
Q8 hints and the incomplete R865 host repair are not selected in this run.
HTTP recovery and task improvement remain unproven until actual results.
Original Mini, Harbor, tasks, prompts, verifiers, sampling and timeouts are
unchanged; no retries or harness patch.

Plan SHA256: `5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3`.
Server SHA256: `42263a12997be5119f20f0972fcb9d518582f19d1d05bdc3c1b3d92c677b26a6`.
Evidence: `evidence/halo-q2-mini-nothink-mtp-20261107-r867/`.
The bounded remote keeper owns retirement/strong closure/release/external
verification. Local observers have ended between goal turns; their missing
handles do not imply a workload stop. Bounded read-only checks independently
confirm the same keeper/server/task live at11:41:25UTC. The active goal checks
these identities and invokes the unchanged collector only after verified
release. No server/task restart or extra GPU scope. Standing owner-waived
FDs/ports remain explicit; no future grant.
