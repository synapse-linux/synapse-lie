<!-- SPDX-License-Identifier: MIT -->
# R450 prefill benefit and unresolved AR guard

Preserve the measured prefill benefit; keep normal R420 selected while the AR
guard is investigated. No minimum-gain veto, fitted context cutoff or precision
change is introduced. The [full comparison](Q2-FIXED-SURFACE-MODEL256K-R450.md)
retains all128cells,768samples, three diagnostic ledgers and contrary results.

Whole-curve equal-token PP increases1378.436716 to1385.175361(+0.488861%).
Both paired changes are positive:+0.667636%/+0.310151%. Mean PP improves in
123of128cells and in both pairs in83cells. Five negative cells remain visible.

AR decreases26.587045 to26.549374(-0.141690%). All128cell means are negative;
117cells are slower in both pairs, with no exact ties. Paired aggregate changes
are-0.048549%/-0.234787%. Extra AR time has median54.423microseconds/token
(observed range4.969..85.159). The timed core-job aggregate is nearly unchanged:
elapsed time-0.003327%. Prefill savings and AR cost mostly cancel; do not present
the PP gain as an equivalent end-to-end job improvement.

The six traces contain no Q2 matrix dispatch in ordinary AR and have matched
AR kernel counts. The changed source hook is inside `admission.iq2_wmma`;
the unchanged C17 policy rejects the matrix route for prefill=false/rows1.
Its environment option is process-static, not a per-token getenv. The selected
and candidate C17 MoE-policy object bytes are identical. A speculative change
to environment lookups is therefore unsupported by these observations.

The comparison uses two different executables. Whole-case sensor observations
cover prefill, AR, checkpoint work and idle periods together; their means are
not phase-specific AR clocks. They cannot identify a clock, thermal, host-code
layout or code-module allocation cause. Checkpoint payload sizes match at every
measured context; payload bytes themselves were not compared by this audit.
The consistent AR guard must not be labelled noise or a changed AR kernel.

The separate cumulative256K profile is contrary: target Q2+277.801ms, other
kernels+3715.054ms, overlap-0.004697ms, gap+24.054ms and span+4016.914ms.
The exact signed ledger closes. This remains diagnostic and is neither removed
from the record nor subtracted from unprofiled rates.

Next isolate the path with the same R449 binary OFF/ON under the unchanged
original corpus protocol before deciding normal delivery. No new scope is
admitted by this document. R450 workload, reviewer, foreground,216hashes, exact
CPU replay and external retirement pass; released08:56:03.723649UTC.
Strong`faeb4dbda9a211affb711aab1a5c5da85fd2a8eff7c3f25507274725b26a0c7a`,
release`1a73b7a4eb1c9e57d05f82bd9c26918fb0acf707133ecca3b48a675af81901bb`.
CPU/GPU peaks97.75/84C; owner-waived leases=[] and no waived-lock operation.
Original-F32 fidelity/task quality,2300PP/37AR and serving remain open; MTP paused.

[Decision and guard evidence](../../../../../development/validation/qwen-q2-fixed-surface-model256k-decision-2026-10-27.json).
