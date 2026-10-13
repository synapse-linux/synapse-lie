<!-- SPDX-License-Identifier: MIT -->
# GLM original-Q2 sparse-PV probability sharing

Kyojin's pinned GLM sparse attention uses a stored-score QK pass followed by
PV. LIE already has that two-pass structure. Its selected prefill geometry
additionally splits the 512-wide PV output over two CTAs. Those CTAs read the
same selected-key scores and each evaluates the same exponentials before
packing F16 probabilities. `LIE_GLM53_PV_PRECOMPUTE_PROBS` tests whether
precomputing that F16 tile once improves this LIE-specific split. The original
antirez Q2/Q8 model bytes and ordinary one-token decode path are unchanged.

The option defaults OFF and requires the selected two-output-split PV path.
It adds a separate GPU pass after QK statistics, stores aligned F16 pairs in
16.5 MiB of C17-accounted scratch at the 64-token slice capacity, and makes
both PV CTAs read them. The paired original-Q2 16K binaries differ by this
single GLM option. The gfx1151 QK body is identical; PV uses 91 instead of
93 VGPR, while the new 6-VGPR preparation kernel and PV have no spill.
Focused CPU graph/contract tests and GPU-masked Release compilation passed.
[Codegen receipt](../config/glm53-pv-precompute-codegen-20261013-r1.json).

The original-weight `.157` `synapse-lie-bench` comparison used the fixed
16,384 physical IDs, C1, eight 2K chunks, context 16,512, TG128, cache off,
MTP off and control/candidate/candidate/control order. Every request and the
independent review exited 0. PP and ordinary AR TG are full-request rates:

| Request | PP tok/s | AR TG tok/s |
| --- | ---: | ---: |
| Control A | 469.368 | 14.4808 |
| Candidate A | 460.433 | 14.4818 |
| Candidate B | 461.630 | 14.4781 |
| Control B | 466.725 | 14.4806 |
| Aggregate control | **468.043** | **14.4807** |
| Aggregate candidate | **461.031** | **14.4800** |

Prefill fell **1.498%**; both candidates are slower than both controls.
Ordinary decode is flat, as its dispatch is unchanged. The extra global
probability pass likely costs more than the duplicated PV exponentials it
removes; this is an inference from the full request, not a measured kernel
breakdown. Keep the option OFF. No output-token IDs or separate quality
oracle were recorded, and quality was not used to veto a performance gain.

The 47 collected hashes, strong workload closure and external five-lock
release check all passed. The latter found empty owned-process scans, empty
KFD, free ports 8000/19880 and unchanged model metadata. Nothing was removed
on `.157`, and there is no future GPU grant. [Machine-readable result](../config/glm53-pv-precompute-core16k-157-20261013-r1-results.json),
[local run evidence](../evidence/glm53-pv-precompute-core16k-157-20261013-r1/remote-stage/evidence/independent-review.json).

This screen rejects the extra *global* F16-probability materialization for
the selected split. A later PV candidate should change tile ownership or
fuse probability production with already paid QK/PV work, then count all
added scratch traffic and launches before another original-model run.
