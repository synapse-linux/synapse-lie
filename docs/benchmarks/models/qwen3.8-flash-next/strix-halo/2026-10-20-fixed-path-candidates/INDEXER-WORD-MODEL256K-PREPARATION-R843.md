<!-- SPDX-License-Identifier: MIT -->
# Indexer canonical model comparison R843: running

The preceding R842 runtime qualification is closed and committed as
`b08313c1b`: all four real-model profiles pass, exactly twelve word marks
execute at the qualified 256K point, and short-context/AR fallback and complete
loaded target images verify. R843 measures that same implementation without
a profiler; normal R757 is still selected.

The plan is SHA256
`a2bf7380cdcde4dd6606dd54d3adb55171e16316b7c59f1d4c0b132109160711`.
It retains the exact R842 strong/release and repeats fresh boot, registry, KFD,
model-stat, SDK, persistent-cache inventory, resource and thermal checks before
staging. Admission is not inferred from this document.

Protocol:

- Same R840 executable, fixed physical IDs and shared core corpus-walk-v2.
- All 128 context frontiers from 2048 through 262144, step 2048.
- Exactly 2048 new physical prompt tokens/chunk2048 and TG128 per frontier.
- C1 ordinary AR, no MTP, Yarn2, ctxalloc262273.
- RAM/live cache off; temporary core snapshot/restore auto, with capture and
  restore separately recorded outside new-suffix PP/TG as in the reference.
- Two predeclared process warmups, then control/candidate/candidate/control.
- All 768 samples retained; 256 warmup frontiers excluded from the 512 measured
  frontiers. Report pointwise arm rates and both paired deltas; do not average
  different context depths into one gain.
- Only the private final-512-query/256K indexer-word selector differs. Other
  contexts and AR are unchanged-path guards, not interpolated kernel gains.
- CPU at most100C;1500s per walk,600s independent review,12000s whole scope.
  No remote build,install,conversion,tuning,cleanup or future grant.

The exact owner-waived lease/port policy remains in force. The original keeper
owns command deadlines, current-group KFD identities, retirement scans, strong
closure and release. The local controller preserves actual child codes and
stops subsequent stages on failure. After a successful run it automatically
collects the retired scope, performs external scans and replays the saved walks
on CPU. A failure is retained for investigation, not retried.

CPU preparation passes85negative controls and a real retained128-frontier walk.
Four actual CPU completion-controller scenarios preserve statuses7/9/11/0 and
prove that early failure stops later stages. The first CPU method failure is
preserved: the reviewer accepted a zero internal prepared-phase counter while
already requiring positive public checkpoint times. This qualification reader
adds the missing positive-counter check; benchmark source, CLI, timing and task
harnesses are unchanged.

Observed admission: 2026-11-07T01:18:24.012948+00:00, supervisor 724666/start141546978. Both masked
preflights exit0. At 2026-11-07T01:18:38.413349+00:00 the same keeper is live, first warmup remains
in progress, release is absent and the owned model GPU client is present.
No measured comparison or final quality verdict is available yet.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r843-indexer-word-model256k/`.
The frozen plan, exact source hashes, method logs, initial live observation and
local controller contract are retained there. Final publication will add all
128 context rates and every warmup/measured sample after verified closure.
