<!-- SPDX-License-Identifier: MIT -->
# SSM native output tile, K32 stage: actual GPU comparison R773

The candidate is numerically correct and slower. Complete operator latency is
**4.572073300 to 5.503149139 ms/call (+20.364412%)**. All six measured pairs and both
order strata lose. Keep the private candidate OFF. No unchanged model benchmark
or normal default change follows. R757 remains selected; MTP optimization stays
paused. This report supplies operator milliseconds, not model tok/s.

## Hypothesis and unchanged contracts

R759's current selected-candidate trace attributes 156.545871 ms per 2048-token
chunk to 36 SSM projection/convolution calls (10.260% of traced prefill).
This is prior instrumented attribution, not this fixture's speed measurement.
The single axis is two original Q8 K32 blocks per LDS panel versus one. Keep the
native BM256/BN128/8x1-wave/256-thread output tile, fixed4 grid, original Q8_0
weights and scales, original F16 input/reconstruction, ordered 160 K16 F32
updates, convolution/history/boundary and full 160-byte/12-argument ABI.

Source accounting keeps logical global operand requests at 713,031,680 weight
bytes and 671,088,640 input bytes per operator. These are reuse-counted requests,
not measured physical DRAM traffic. No bandwidth ceiling is inferred. Panel
stages change 40 to 80; source block barriers change 80 to 160. The proposed
benefit was a smaller panel/resource footprint. The doubled barriers and actual
register increase are costs, not an established hardware cause for the loss.

| Actual static property | Native | K32 stage |
|---|---:|---:|
| Used VGPR / SGPR | 211 / 23 | 255 / 22 |
| LDS bytes | 49152 | 36864 |
| Scratch / spilled VGPR | 0 / 0 | 0 / 0 |
| Full function instruction packets | 3551 | 3485 |
| WMMA packets in repeated matrix loop | 64 | 32 |
| Additional peeled-final-panel WMMA packets | 0 | 32 |
| Full-function static barrier packets | 2 | 4 |

The pinned compiler peels the final BK1 panel. R771's frozen audit expected 32
WMMA packets in the *whole function* and failed after successful HIP compilation
and 6/6 actual CTests. That failure remains failed, with 201 verified artifacts
and verified external retirement. The corrected audit separately checks the
byte-complete ELF function, its sole matrix-stage backedge, repeated-loop and
peeled-final-panel packets, exit compare and panel advance. Four CPU audit tests,
including parser controls, reject altered counts, coverage, loop targets and control fields;
no numerical tolerance was weakened. R772's candidate function hash is exactly
the original R771 function hash: `3bbd052775be9d76c47ee924efa254412bbe660305feb29d1b3b0824984a310b`.

## Tests actually executed

- R770: actual C17/C++20 host entry and exhaustive 1,310,720 original-Q8-block
  coordinates, ordered K16 updates, binding/neighbor refusals; normal and
  ASan/UBSan/LSan programs pass. CPU composition/metadata/reader controls pass.
  Earlier local composition/checker failures remain retained.
- R772: one HIP numerical translation unit, all **8/8 CTests**, full native and
  private projection/boundary metadata, byte-complete ISA, unchanged native
  archive/function, full ABI and exact linked pair images pass. 274 collected
  hashes and external retirement pass. No GPU inference under this build scope.
- R773: actual GPU workload and frozen independent review exit0. **22 full array
  pairs**, 44 FP64 witnesses, guards/history/boundary/tails, 22 numerical reader
  negatives, three changed-input graphs and 48 timed full-array checks pass.
  Only five 2048-row cases use the private candidate (10 array pairs); six
  neighboring row-count cases are native controls, not candidate qualification.
  Both actual loaded HSA modules match the frozen expected images.
- All **31/31** artifact hashes, exact saved-array CPU replay and two external
  retirement scans pass. Raw compressed full arrays stay remote, outside Git.

## Every timing pair

Events include both projection/convolution and boundary launches. Each arm has
three complete calls. Two warmups are retained and excluded from the result;
then six measured pairs alternate first arm. All rounds are in the
[CSV](SSM-STAGE32-COMPONENT-R773.csv).

| Round | Warmup | First | Native ms/call | Candidate ms/call | Latency change |
|---:|:---:|---|---:|---:|---:|
| 0 | yes | native | 4.426113 | 5.301877 | +19.7863% |
| 1 | yes | candidate | 4.559203 | 5.466365 | +19.8974% |
| 2 | no | native | 4.579695 | 5.453313 | +19.0759% |
| 3 | no | candidate | 4.538403 | 5.504471 | +21.2865% |
| 4 | no | native | 4.586135 | 5.489312 | +19.6936% |
| 5 | no | candidate | 4.546576 | 5.501725 | +21.0081% |
| 6 | no | native | 4.595562 | 5.522884 | +20.1787% |
| 7 | no | candidate | 4.586068 | 5.547190 | +20.9574% |

Native-first stratum: +19.650026%. Candidate-first:
+21.083519%. No slower sample is dropped. Static
resource counts do not establish occupancy, stalls or physical bandwidth.

## Provenance and closure

The private source composer derives the retained numerical body from LIE's
`DenseF16SsmGrid4FixedKernel` and its qualified SSM isolation, with Gufo MIT
ancestry pinned at `f783fedb9bea2ec7de941f6da4e02f4a4596b29e`.
The existing Gufo license/notices remain in `third_party/gufo-LICENSE` and
`third_party/gufo-THIRD_PARTY_NOTICES.md`. First-party helpers/tests are MIT.
Production algorithm, model storage, caller and defaults are unchanged.

Frozen plan `2af6944afe7ac01638f7146b3ad8a6f6d4aa968e66d72cb223c01af520be871f`. Strong closure
`900e389b1807c72f7a585bb5d486529496601af6d2ee7720c6846fc7ca9a7b20`. Release `3702146a74b2bd363071809eb1ab9787ee092313d813b9497d4a34274ba3de0f` at
`2026-11-06T00:21:44.868341+00:00`. Owned PID/start/groups are absent in two external
scans; KFD is empty, boot/model metadata and registry/receipt links match.
Owner-waived leases/ports stay empty; no waived operation is claimed. External
scans precede saved CPU replay; no later live scan is implied. No owned GPU job,
installation, tuning, foreign cleanup, deployment or future grant remains.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r770-ssm-stage32-preparation`,
`r771-ssm-stage32-build`, `r772-ssm-stage32-build-r2`, and
`r773-ssm-stage32-component`.
