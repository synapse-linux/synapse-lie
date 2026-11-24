<!-- SPDX-License-Identifier: MIT -->
# Attention literal gate refusal and diagnostic correction — R471/R472

R471 was admitted2026-10-27T18:54:21.091282UTC, supervisor127055/start52842980,
plan `4d7ddddd3e4d06433811c54d9ce1cdd03c47bdd1857385dd5d176cfce71ec62f`.
The masked preflight passed. Both actual1024-row native/private graphs passed
the exact symbol,12arguments/160bytes,72-byte descriptor and8x52x1/256 launch
checks. The first synthetic numerical pair then exited1 at `Attention exact gate`.
No timing round or original-model request ran; no acceleration is measured.

The literal gate assertion occurs after the complete native/candidate bit
comparison. That check returned true before the refusal, but the original
export followed the assertion, leaving no numerical arrays or discordant
value to review independently. This is not claimed as numerical acceptance.
The cause of the literal-reference mismatch is unknown; the gate is not relaxed.
Actual loaded-image capture was also after the case loop and did not complete.

## Failure retirement

The real driver exits1 in4.002247s. All19saved artifacts hash-verify. Strong
`da667c21bb8073a0fa877fa60644462a9c8eb23491061a8f6627f9d309f0af32`;
release `202a558c63086a9c6ed461ffb9162d9d0ba7259824b4397d6a346d00461b45e5`
at18:54:22.028252UTC. Both receipts retain passed=false and no future grant.

The first collection attempt retained exit1 because its copied external
checker still pointed at historical R460. It failed closed against the new
registry tail; that report is preserved and never used as valid retirement.
A separate corrected R471/plan-bound check verifies two empty owned PID/start/
group scans, emptyKFD, unchanged boot/model metadata and exact release tail.
No ports were configured/checked, and no waived lock was operated.

The reusable external checker now takes both explicit run label and plan SHA
and verifies the plan before scanning. A read-only regression check passes
the actual R471 label and refuses the R460label with the R471SHA. The old
frozen runner/workload/reviewer/checker bytes remain unchanged.

## R472 host diagnostic preparation

The next qualifier preserves all arrays before the numerical assertion,
prints the first discordant token/head/column/numerator/actual/expected bits,
and attempts loaded-module capture on a numerical failure. The same literal
gate still throws; failed results cannot reach operator timing or acceptance.

Only this host qualifier is rebuilt in a new directory. Original failed
binary R470 is preserved; the numerical module is byte-identical, and the
existing launch body, timing body and half converter are exact. Zero numerical
GPU compilations; local build0,CPU60.875C,GPU visibility masked. No new GPU
attempt is implied by this preparation. A fresh full scope must bind to the
actual failed-but-externally-retired R471 predecessor and collect the mismatch.

Selected normal R467 and paused MTP remain unchanged. Original precision,
complete GPU qualification, operator/model benefits and2300PP/37AR stay open.

[Failure receipt](../../../../../development/validation/qwen-attention-full-fixture-failure-2026-10-27.json).
[Diagnostic preparation](../../../../../development/validation/qwen-attention-gate-diagnostic-preparation-2026-10-27.json).
