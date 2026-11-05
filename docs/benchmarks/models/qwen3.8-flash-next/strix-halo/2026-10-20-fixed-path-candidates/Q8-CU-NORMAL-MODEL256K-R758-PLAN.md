<!-- SPDX-License-Identifier: MIT -->
# R758: normal automatic Q8 model qualification in progress

The original-model comparison is admitted and running. This is an active scope,
not a completed throughput result or permission for another window. R718 remains
selected; MTP optimization remains paused.

Plan SHA256: `bc04640a16b5dfe2f459dcd6041f6a5cbcf7b470197e78be0870f6e977e1acd2`.
Admission: `2026-11-05T21:08:11.773472+00:00`, supervisor
`267075/131405154`. Both actual GPU-masked build-info preflights exit 0.
The read-only observation at `20261105T211645542205Z` confirms the same supervisor
live and a KFD client active, with no release. Both 256K profiles and their
case reviews exit 0: all 128 prefill chunks and 48 target calls each; control
native48/CU0 versus candidate native0/CU48, with 36 M16384 and 12 M13312 calls.
Both full process warmups exit0; measured ABBA is active at the retained
20261105T215027486154Z read-only observation, with the same supervisor and an
active KFD client, no release. The unchanged frozen profile-pair
reader also passes in a separate read-only check: every prefill chunk and all
other normalized decode counts/geometries agree, with zero interval-closure
residuals. These diagnostic observations are not new unprofiled PP/TG rates.

## Exact measured comparison

- Control: selected normal R718 captured core client,
  SHA256 `1cbd16d96778f6d14fa31f34bb171ebf595ecb720365f24362126394a71f8bc4`.
- Candidate: qualified normal R757 captured core client,
  SHA256 `be8402bb348ce016494a765a4c3269476310a727d9c663e1fe8a3e68eb4e6896`.
- No CU selection environment variable or linker wrapper; the candidate uses
  the explicit automatic C17 owner. No new numerical source or compilation.
- Original Qwen Q2, shared-core `corpus-walk-core`, C1 AR/no MTP,
  PP2048/chunk2048/TG128, all 128 physical frontiers 2K through 256K.
- Same physical IDs, capacity 262273, Yarn2, RAM0/liveOFF/SSD0, restore auto and
  the accepted temporary-checkpoint protocol. Each PP cell measures a new
  2048-token suffix at the accumulated context.
- Two separate 256K/TG1 traces, two complete process warmups, then four measured
  walks in control/candidate/candidate/control order. Retain every sample,
  complete output vector and signed context/order cell.

The first profile is diagnostic. Its duration is not substituted for unprofiled
PP/TG. The matched candidate profile must prove 48 CU calls, zero native target
calls, unchanged prefill and all other normalized counts/geometries, with the
expected full loaded native/CU images.

## Completed preparation and open gates

- [x] R757 public HIP compile, 26 CTests, three normal client links and original
  38 numerical images verified; independent review and 7,364 hashes pass.
- [x] CPU-only method: all eight synthetic cases/all frontiers, 213 negative
  controls and 24 unchanged lifecycle helpers pass. These are not model results.
- [x] 34 live-admission negative controls; original closed predecessor hashes
  and fresh registry/boot/KFD/model-stat/tool/resource checks pass.
- [x] Both actual masked preflights and both 256K profile/case reviews pass.
- [x] Read-only frozen profile-pair geometry and signed interval closure pass.
- [x] Two full warmups, both actual exit0.
- [ ] Four measured ABBA walks.
- [ ] Collection/hash, independent final review, exact saved CPU replay and
  complete integer-time publication of every context/order sample.
- [ ] Strong owned closure, release, two external scans and artifact admission.

CPU limit 100 C; 900 seconds per profile, 1500 per walk, 300 review,
12000 whole-window bound; stop on the first failed command. Owned bounded
process groups and final closure remain mandatory. Owner-waived leases/ports
are empty; no waived operation or future grant is claimed. No model payload
hash, conversion, remote build/install/tuning, foreign cleanup or deployment.

The initial local method check used the older attention arithmetic reader as
its preservation reference. Its failure is retained. The complete corrected
method compares against the actual qualified Q8 reader and passes. No GPU
work preceded the frozen plan. Postprocessing is separately prepared without
changing a frozen runtime input; integer rate functions retotal the 512 saved
R746 measured samples exactly and positive/negative/mixed signs all publish.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r758-q8-cu-normal-model256k`.
[Completed normal build tests](Q8-CU-NORMAL-TESTS.md).
[Preceding private model result](Q8-CU-MODE-MODEL256K-R746.md).

## Partial checkpoint: first measured control complete

The22:09:02UTC observation confirms the same supervisor live, with cases0..4
complete and candidate-a active. Both profiles, both warmups and control-a exit0.
The22:12:01UTC read-only extraction validates all128control-a frontiers and
retotals its integer times. These are single-arm unprofiled measurements, not
the four-walk comparison, a new accepted result or artifact promotion.

| Context | Control-a PP tok/s | Control-a ordinary AR tok/s |
|---|---:|---:|
| 2K | 1709.282 | 27.7861 |
| 8K | 1576.567 | 27.7751 |
| 32K | 1494.288 | 27.5767 |
| 128K | 1387.968 | 26.6186 |
| 256K | 1288.758 | 25.4211 |
| All128frontiers | 1397.842 | 26.5967 |

Source completed-case review SHA256:
`c68cec9c3f7021fdb42d61944579bceeeb9689f78d8be3d4c4a4bb45a7d59628`.
Retained local extraction:
`completed-walks-20261105T221201474940Z.json`. Full measured candidate/control
walks, final review/replay and retirement still determine admission. No output
vector, slow sample or signed context/order cell is dropped.

## Partial checkpoint: first AB pair complete, reverse order pending

At22:25:16UTC the same supervisor is live, cases0..5 exit0 and candidate-b
is active. The22:25:19UTC scalar extraction retains the following first pair.
These are two of the four measured walks, with one sample per arm/context.
No complete-comparison or promotion claim follows.

| Context | Control-a PP | Candidate-a PP | Control-a AR | Candidate-a AR |
|---|---:|---:|---:|---:|
| 2K | 1709.282 | 1707.560 | 27.7861 | 27.8098 |
| 8K | 1576.567 | 1571.169 | 27.7751 | 27.8093 |
| 32K | 1494.288 | 1493.405 | 27.5767 | 27.6001 |
| 128K | 1387.968 | 1381.687 | 26.6186 | 26.6551 |
| 256K | 1288.758 | 1284.372 | 25.4211 | 25.4536 |
| All128frontiers | 1397.842 | 1395.296 | 26.5967 | 26.6278 |

Rates are tok/s, retotalled from integer phase times. This first AB order has
AR+0.116921% and PP-0.182139%. Prefill remains an unchanged-dispatch guard, but
the negative observation is retained and must be reviewed with the reverse
order before artifact admission. No causal explanation is established here.

Candidate-a source review SHA256:
`9b9d30b1a3841f84dfd36762cf22cdf57501ca30dcebd234eb569bcf49a54d97`.
Local records: `completed-walks-20261105T222519285402Z.json` and
`first-AB-pair-provisional.json`. Final collection/review/replay, all samples
and retirement remain pending. No additional model request was started.
