<!-- SPDX-License-Identifier: MIT -->
# Selected-buffer Q8 token reuse: actual GPU comparison R616

The candidate is numerically exact but slower. It stays private OFF;R584 remains
selected and MTP remains paused. These complete-operator milliseconds are not
original-model PP/TG or Terminal Bench quality measurements.

| Projection plus convolution boundary,2048 rows | Native | Token256 |
|---|---:|---:|
| Mean ms/call | 4.852517922 | 5.219832372 |
| Latency change | reference | +7.569564% |

All six measured pairs regress. Parent-first +7.070119%
and candidate-first +8.071867% both regress.
Eight alternating rounds include two declared warmups;no slow samples are
removed. Three distinct weight banks and24 complete conditioning calls per arm
precede each event. Complete projection and the unchanged convolution boundary
are timed;copies,graph construction,oracles and archival writes are outside.

| Round | Status | First | Native ms | Candidate ms | Change |
|---:|---|---|---:|---:|---:|
| 0 | warmup | parent | 4.705689 | 5.222182 | +10.9759% |
| 1 | warmup | candidate | 4.840578 | 5.199528 | +7.4154% |
| 2 | measured | parent | 4.838565 | 5.180476 | +7.0664% |
| 3 | measured | candidate | 4.851498 | 5.263407 | +8.4903% |
| 4 | measured | parent | 4.886524 | 5.249914 | +7.4366% |
| 5 | measured | candidate | 4.809846 | 5.199128 | +8.0935% |
| 6 | measured | parent | 4.873991 | 5.200862 | +6.7064% |
| 7 | measured | candidate | 4.854685 | 5.225208 | +7.6323% |

[All samples](SSM-Q8-TOKEN-BUFFER-COMPONENT-R616-SAMPLES.csv).

## One measured hypothesis

The selected original-Q8 buffer-mode2 path now has a private BM256/BN256/BK2,
WM8/WN2 instance with512 threads,compared with BM256/BN128/BK2 WM8/WN1 and256
threads. A512-lane block owns one original Q8 block per lane;independent CPU
coordinates prove coverage of all1,310,720 Q8 blocks,the activation vectors,
masked tails and all65,536 output coordinates per tile. The original checked
256-lane helper is not broadened. Runtime guards reject unqualified envelopes.

Both arms use the single canonical numerical body and complete160byte native
ABI. Only explicit private capability checks were added;there is no second
numerical implementation. Original Q8 codes/scales,F16 reconstruction,K16 WMMA
order,F32 accumulation,four-tap convolution/history/tail and original F32
coefficients stay. No extra global allocation,repacking or precision conversion.
The original eight LDS transpose slices retire before the second wave cohort.

At2048rows,logical repeated Q8 payload falls713,031,680to356,515,840bytes,
while activation payload remains671,088,640bytes. This is25.757576%less combined
instruction payload,not measured DRAM traffic or a speed estimate. LDS rises
49,152to65,536bytes. Used VGPR211to220,reserved248to224 and static instruction
packets3868to6981 do not establish occupancy or a causal timing explanation.
All25 selected native functions and full metadata are byte-exact. The whole
26-function image is bound to actual loaded storage in the GPU qualification.

Historical R246's older global-load parent lost9.983597%;R512 fixed-N lost
4.833714% with a retained frozen-review metadata failure and separate CPU
recovery. R616 is a distinct current-buffer/full-native-ABI comparison,not a
retry of either historical instance. Its timing negative narrows this concrete
variant;it does not prove that every operand-reuse algorithm is unhelpful.

## Actual qualification and closure

Fixture,preflight,frozen independent review and driver exit0.22 full-array
pairs are bit-exact;44 FP64 witnesses,history/tails/guards/required stores and
22 corrupted-array controls pass. Three captured replays refresh activations
and122880 original F32 coefficient values independently checked.48 timed
full-output comparisons pass. Actual projection grids16x64/block256 and
8x64/block512,all full160byte arguments and graph edges verify without changing
retained logs or the original numerical/timing/conditioning oracles.

Seventeen focused CPU/sanitizer tests,seven wrong-HIP-envelope refusals,
60method and20fresh-state negatives pass. Initial local reviewer-key and
method-predecessor-name errors are retained;both were corrected before freeze,
with no remote work. No test-infrastructure or original-model behavior patch.

All34 hashes verify;33 small artifacts are local and the full arrays remain
remote under SHA. Exact saved CPU replay rechecks every artifact before/after
and reproduces the frozen review. Two external retirement scans precede replay:
owned PID/start/groups absent,KFDempty,boot/model-stat/registry receipts exact.
CPU/GPU peaks 76.125/62.000C,CPUlimit100C.
Leases/ports are owner-waived and empty;no waived check is claimed. No remote
build,install,tuning,model hash,conversion,foreign cleanup or futuregrant.

Next: Localize the selected SSM operand-preparation,WMMA and convolution/transpose costs before selecting another source axis;retain HC and routed-family attribution. Do not repeat this slower current-buffer256-token instance unchanged. R584 selected,MTP paused;2300PP/37AR and broader P01/P05/E/F remain open.

Strong SHA256 `7b8004de9bdd010cf6c95353b141142ba16a531100242cd7eaaa4dbbbbef92f6`.
Release SHA256 `2cdceec425c8503cf1a73946874a9c584ce6f4acbcb13a9d01fb72bde46645c6`.
[Result receipt](../../../../../development/validation/qwen-ssm-q8-token-buffer-component-2026-10-30.json).

R617 follow-up:the CPU wave-identity test is corrected to the canonical WN2
row/token mapping and gains an inverse-owner negative that catches57344wrong
assignments despite complete tile coverage. The original R616 GPU arrays,
loaded module,review and timings are unchanged. See [the correction and
observation preparation](SSM-BUFFER-STAGE-PREPARATION-R617.md).
