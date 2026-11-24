<!-- SPDX-License-Identifier: MIT -->
# Phase-specific recovery audit — 2026-10-21

This is an audit of retained Qwen experiments, not an exhaustive count of every
historical GLM attempt. Count optimization mechanisms, not retry/run IDs. A
failed numerical contract cannot be rescued merely by a different phase.
Likewise an unchanged-phase throughput guard is not proof that its kernels
regressed: preserve its samples and attribute the difference.

## One demonstrated phase-separated recovery

The Q8 vocabulary planar diagnostic R76 runs both phases. Ordinary AR improves
0.387/0.357/0.332/0.317% at physical2/4/6/8K, all16 adjacent pairs positive;
prefill changes+0.091/-0.156/-0.662/-0.371%, without a stable gain. R77 therefore
selects the candidate for ordinary decode only, retaining native final-prefill
logits. A scalar row count is insufficient: final-prefill logits also have
one row, so semantic forward operation must reach the selector. R78 verifies
0candidatePP/128candidateAR launches and closes the saved decode stage time;
R79 qualifies the integrated default. This path is already recovered, not
currently missing. The675430400-byte mirror is a real accounted startup and
resident-memory cost.

Evidence: local`evidence/q2-ar-prefill-recovery-20261019/r76-planar-model-balanced/REPORT.md`,
`r77-planar-decode-default/REPORT.md`, `r78-planar-decode-profile/REPORT.md` and
`r79-planar-decode-balanced/REPORT.md`. Source selection:
`src/models/qwen_kernel_plan.c`, `qwen_q8_planar.c`, `qwen_q8_planar_owner.c`.

## Two selective candidates still requiring current qualification

| Candidate | Positive evidence | Limit and next gate |
|---|---|---|
| SSM-in planar scalar Q8 | Historical component195.242368->194.570728us, latency-0.344003%,6/6pairs, complete exact-output/FP64 checks | The current native scalar body differs from that historical control. Requalify current decode and model/residency before enabling. The later negative prefill-WMMA planar result tests a different consumer and cannot veto this scalar-decode hypothesis. |
| Encoded PLE cache64K slots | R74 physical6K PP+1.855%aggregate,4/4pairs | Individual gains0.327/6.479/0.249/0.356%; one slow control inflates aggregate.4K/8K aggregates lose. Needs context/phase-aware lifetime and matched retest; prefill-only globally is insufficient. Default remains16K. This is the encoded row cache, not automatic KV RAM retention. |

Evidence: [planar scalar component](../../../../../Q2-DECODE-Q8-PLANAR.md),
[SSM prefill screen](SSM-PLANAR.md), local`r43-planar-vocabulary-source-audit/REPORT.md`
and`r74-ple-cache-capacity/{REPORT,DISPOSITION}.md`.

These two are not proven current-model speedups and were not both originally
rejected for phase mixing. They are opportunities for narrower selection, not
a numerical claim that simply changing a prefill/decode flag recovers them.

## Recoveries for different reasons

Lookahead10 was already ordinary-decode-only. R13 initially had mixed results;
R42/current confirmation and R51 retain gains at4/6/8K while2K remains noisy.
HC-next injection was already prefill-only. R99/R100 failures led to R102
attribution of a readiness tail, then R103 confirmation and R104 admission.
Their recovery demonstrates the need for matched attribution and confirmation,
not two additional proven phase-separation failures.

Many other negatives already specialized the losing phase: AR row grouping,
shared-input/register-row variants, SSM prefill tiling, Q2 prefill BK4, GDN
window8/full-operator fusion and SSM16-wave staging. They need a new measured
hypothesis or changed current implementation before retry, rather than a
presumption that the other phase must benefit.

## Continuing decision

Retain every qualified positive in its supported operator/regime/shape/format
and keep the native path elsewhere. Do not infer numerical correctness,
whole-model benefit, MTP behavior, long-context or other-device eligibility
from one positive component. The2300PP/37ordinaryAR objective remains open.
