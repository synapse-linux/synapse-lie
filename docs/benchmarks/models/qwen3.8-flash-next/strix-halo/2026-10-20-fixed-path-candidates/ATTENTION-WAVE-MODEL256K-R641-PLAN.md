<!-- SPDX-License-Identifier: MIT -->
# R641: original-model late-V attention comparison, active scope

This scope is **admitted and running**, not a completed performance result.
Run `lie-q2-attention-wave-model256k-20261031-r641`, frozen plan SHA256
`31833237c25814466923be1769fcf8312034e4464a07e0f64d62bed46a311932`.
Admission `2026-10-31T01:35:18.433538+00:00`, supervisor PID/start
`181426/81164564`; both GPU-masked preflights exited 0. Both original-model
256K profiles and their case reviews have now exited 0. Both full warmups
and their 128-frontier/output-ID reviews also exited 0. The first measured
pair, control-a/candidate-a, and candidate-b also passed; the final control-b
is running at this checkpoint.
Its KFD process resolves to this run's
`qwen-bench`, not another installed client.

A read-only check of the saved profile proofs confirms 1,152 actual private
late-V launches in ON, zero in OFF, and unchanged 12 dense/372 early calls.
Both complete images are resident in both arms, and all other dispatch/geometry
and AR counts agree. The profiled interval ledger closes with zero residual.
Profiled late-attention sums are 21.286205 s native and 22.211975 s candidate;
this adverse diagnostic is retained, not treated as unprofiled model throughput.
One measured corpus walk, its outputs, final frozen review and closure
are still pending. No speed/promotion claim follows from these profiles.
The [complete signed diagnostic ledger](ATTENTION-WAVE-MODEL256K-R641-DIAGNOSTIC.md)
accounts for all 5.920182 s of the profiled kernel-time difference; only
0.925770 s is in the edited late-attention family. Cause remains unproven.

## First measured AB pair: provisional visibility

Control-a and candidate-a and their physical-prefix/output-ID case reviews
exited 0 at all 128 frontiers. The first AB pair is complete; the BA pair,
final collected strong inventory and exact CPU replay are still pending.
These are single-repetition values, not final ABBA means or admission evidence.
All 128 paired values, integer durations and source hashes remain in the [provisional pair](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r641-attention-wave-model256k/first-measured-pair-provisional.json).

| Context | Control PP tok/s | Candidate PP tok/s | PP change | Control AR tok/s | Candidate AR tok/s |
|---:|---:|---:|---:|---:|---:|
| 2048 | 1697.692 | 1703.472 | +0.340444% | 27.747 | 27.775 |
| 8192 | 1569.235 | 1566.165 | -0.195670% | 27.752 | 27.792 |
| 16384 | 1525.021 | 1526.818 | +0.117851% | 27.688 | 27.737 |
| 32768 | 1486.604 | 1489.959 | +0.225630% | 27.547 | 27.582 |
| 65536 | 1448.782 | 1446.724 | -0.142086% | 27.236 | 27.241 |
| 131072 | 1380.342 | 1378.571 | -0.128276% | 26.587 | 26.629 |
| 262144 | 1279.721 | 1280.408 | +0.053635% | 25.409 | 25.448 |

First-pair whole-curve PP changes -0.054863%; the pre-existing earlier
unchanged region changes -0.050595% and late-V-eligible region -0.056146%.
The earlier region is not used to rescale or correct the later measurements.
Ordinary AR dispatch is unchanged; its +0.137098% variation is a guard
observation, not an isolated decode improvement. No decision is made before
the opposite-order pair and final verification.

## Fixed comparison

Same prebuilt R640 captured bench executable/path in both arms, SHA256
`d109a8b8bd5fb0337a6f8c23e4e8a2307ab829e1aac041f5b92be86dae9f0c76`.
Original read-only Qwen Q2 GGUF and the exact existing physical corpus. No
precision/quantization change, payload hash, remote build or model mutation.
The exact R639 GPU object is retained; all 36 other complete images are exact.

- C1 ordinary AR, no MTP, PP2048/chunk2048/TG128.
- Full corpus walk at every 2048-token frontier from 2K through 262,144.
- Capacity 262,273, existing Yarn2 policy and temporary snapshot/auto restore.
- RAM cache budget 0, live-session cache OFF, SSD quota 0.
- Same fixed environment. Internal wave-staging OFF/ON is the only variant.
- Two separate 256K/TG1 diagnostic profiles, then two full-process warmup
  walks, then four full walks in control/candidate/candidate/control order.
- Profiles are diagnostic only. Throughput uses the four unprofiled walks;
  all 768 warmup/measured samples and every opposing per-context/order sign stay.

The shared C17 gate selects the candidate only for the existing native late-V
regime: start_pos >= 65536, hence the first affected frontier is 67,584.
Earlier prefixes and ordinary AR stay native. The trace must prove exactly
12 dense first-chunk calls, 372 early sparse calls and 1,152 late sparse calls.
Only those late calls may change kernel name; all other names/counts/geometry
must agree. Both full attention images must be resident in BOTH arms. The
profile ledger closes every kernel delta and interval gap/overlap to the total.

Every original-model physical prefix and complete output vector must match
the retained qualified native reference. Only IDs/contract data are reused,
never historical timings. Component bit-exactness from R639 is a prerequisite,
not an original-model throughput or task-quality result.

## Preparation and bounds

51 scope refusals, six streaming-stage refusals, eight attention-trace
refusals, actual nonzero-child propagation and 19 fresh-state refusals pass on
CPU, GPU masked. The new reader replays an actual closed native 256K trace and
the full saved 128-frontier walk. Name-mutated trace fixtures test rejection;
they are explicitly not candidate GPU-launch evidence.

The initial fresh-state test exited 1 before stage: its predecessor reader
used model-review field names against the component R639 replay receipt. The
reader now binds the actual component fields, reviewer/plan/strong hashes and
all 30 artifacts. Initial source/logs remain. Fresh-state tests pass; scope
tests are not rewritten or misrepresented as tests of the updated freeze code.

Each profile is bounded at 900 s; each full walk at 1500 s; review at 300 s;
whole GPU scope at 12,000 s; CPU limit 100 C. Stop at the first failed command.
The retained keeper owns retirement, strong closure and release; two external
scans and exact saved CPU replay are still required. Owner-waived leases=[]
and ports=[] remain empty; no waived operation or future grant is claimed.
No install, conversion, tuning, service or foreign-process cleanup.

Predecessor R639 strong
`89cc7f0d5ff83ec814c52d278b4ccaedb9882cca1402e4f1bbda3356ca1501f7`,
release `5d358030a34ff46fb02eecde2a22c6b043a139f95862c6ac146dfe996b582e62`.
Fresh boot/registry/KFD/model-stat/storage/CPU/RAM/disk gates passed again
before staging. Normal R627 remains selected; MTP remains paused. Small
gains remain eligible, without a gain floor or timing-fitted context cutoff.

[Built caller and actual host tests](ATTENTION-WAVE-MODEL-PREPARATION-R640.md).
[Actual component timings and numerical scope](ATTENTION-WAVE-STAGING-R639.md).
