<!-- SPDX-License-Identifier: MIT -->
# Original speculative acceptance in the shared C17 core

`draft_accept.h` ABI1 translates frozen TensorFold17c73e18
`cuda.streams.accept` token/tree metadata. Its dictionary preserves the first
duplicate `(parent,token)` child. Root remains even for room0; EOS stops before
following another child. Storage planning is independent of model, platform
and client, with caller-owned aligned/disjoint dictionary and path loans.
No numerical forward, allocation, sampling, worker or device operation occurs.
Invalid loans preserve the path and result.

## Actual model State binding

Additive `lie_cuda_qwen_collective_verify` consumes completed main sampled IDs
in the actual DECODE segment order. Every live segment must appear once, with
positive remaining output room. All cohort/token/EOS/alignment/alias checks
precede submission. Immutable main-window IDs and chain parents feed original
acceptance. Original new outputs are `tokens[path[1:]] + [terminal]`; root is
already delivered, while terminal is not yet a main-State operand.

Accepted counts feed the existing GDN prefix-count factory. Original
`gdn_multi.keep` global row indices remain `segment.at + [0,kept)`; these are
MTP operands, not the verified token IDs. No per-layer REC replay/flip is added
to this `commit(states=False)` binding. PLE shift retains all original R source
rows/STARTS and uses the accepted count; DEVICE position advances by kept.
HOST history, position, pending count and verified-output availability publish
only after the existing checked COMMIT completion and table retirement.
Prompt pieces retain full acceptance, including mixed rounds.

`verified_get` returns borrowed immutable outputs only at committed IDLE.
Loans expire at next main begin/reset/make_room/close. Numerical/submission/
completion failures poison the mutable owner and retain its loans for checked
close; no rollback of submitted numerical State is promised.

Admission accounts dictionary storage, one shared parent/path workspace,
per-physical-slot output storage and private result descriptors. Execution
allocates no new verification storage and creates no new event/worker or
explicit synchronization. The pre-existing original GDN count-table factory
and ordered acceptance operations remain. Collective options/status/phase
layouts and ABI2 are unchanged; private layout and C17 library dependencies
require a fresh coherent rebuild before CUDA use.

## Qualified boundary

Ten focused Debug and ASan/UBSan/LeakSanitizer suites pass, with leak checking
outside ptrace. 1,800 arbitrary original tree cases and 38 BF16/KV8 collective
segments over 20 cohorts match unchanged original `accept`, `keep` and
`commit(states=False)` methods over HOST metadata. Controls cover first-child
duplicates, room0, EOS/divergence/full/limited acceptance, maximum 65,535 rows,
two mixed prompt cohorts, input refusal before submission, caller-input release,
delayed completion, next-round pending operands and five failed-commit
retirements. Two oracle-fixture exits1 (missing inert decorator and wrong
fixture config field), and the ptrace LeakSanitizer exit8, remain with actual
source/binary/log snapshots. No GPU/CPU model execution occurred.
[Source-bound receipt](benchmarks/2026-10-06/main-verify/verification.json).

This entry consumes sampled metadata: it does not implement complete original
main `sample_streams` GPU grouping/nucleus/fallback production, stream grammar,
probability output, emission or done/termination policy. Bench remains AR.
Per-request sampling reconfiguration, copy-index/single-engine branches,
constructor warm/cut, prefix restore/resume and waiting-stream pressure still
need integration. Fresh coherent SDK/vendor and integrated equal-input GPU
State/logit/token/stochastic/mixed/long/fault checks remain, then matched
repeated performance. Full algorithm or performance parity is not accepted.
