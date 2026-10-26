<!-- SPDX-License-Identifier: MIT -->
# HC MoE fixed indexing with preserved rounding — R414

Private synthetic complete-operator comparison; no model PP/TG is measured.
The native register-even operator and candidate share the numerical body.
Integer indexing is fixed at2560; runtime normalization and F32 rounding
boundaries are preserved. F16 inputs, F32 chains, normalization,
next injection, output publication, token tails and in-place rules are preserved.

| Native ms/call | Candidate ms/call | Latency change | Faster pairs |
|---:|---:|---:|---:|
| 1.822466 | 1.736835 | -4.6986% | 6/6 |

| First arm | Native ms/call | Candidate ms/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
| native | 1.826116 | 1.735771 | -4.9474% | 3/3 |
| candidate | 1.818816 | 1.737899 | -4.4489% | 3/3 |

Both warmups and all six measured pairs are retained, with two complete
continuations per arm and alternating first-arm order. No slow sample is removed.
All96 complete array pairs match the parent exactly;32 timed-array checks,
three changed-input graph replays,34 refused bindings, tails and in-place
injection pass. FP64 witnesses remain diagnostics alongside parent parity.
Both actual loaded functions reside in the hash-bound complete shared image.
The unchanged frozen reviewer is independently replayed on the retained
remote arrays, with every artifact rehashed before and after replay.

Fixed dimensions reduce static instructions but change register demand.
Measured latency is reported separately; no occupancy or physical-bandwidth
cause is inferred. There is no new precision reduction or model-file mutation.
Normal model selection remains unchanged pending an explicit delivery decision.

Plan `644fe57d6d8b40d66201f84989906dd030ba6cef66022e82d205c10a76571485`.
Strong `a662d754bfb44d30b93997df85a9c938f547c131ffa3cd0d93ba6740ffb1c97f`; release `67d902462a8f6d13d50628c287cde6d99bd9269bddf755c6faac37a7f4fc82a9`.
Artifacts verified: 28, of which27 local; raw arrays stay remote.
CPU/GPU peaks 85.250/39.000 C.
Independent two-scan owned-process/group, KFD, registry and model-stat checks pass.
Leases=[]/owner-waived-five-fds; no waived-lock or future-grant claim.
Original precision, task quality, full-model performance and broader targets remain open.

[Every timing sample](HC-MOE-ROUNDED-SUMS-SAMPLES.csv);
[Full receipt](../../../../../development/validation/qwen-hc-moe-rounded-sums-2026-10-26.json).

## Delivery decision

Accept R413 for shared model-delivery preparation: all six measured pairs and
both first-arm strata improve after the complete numerical gate. The existing
ordinary-prefill, exact-shape and context guards must remain in place, with
native decode/MTP/batch/unsupported fallbacks. This does not promote a model
build or establish a PP/TG gain. R406 remains selected until actual model
launch, output and matched throughput qualification.
