<!-- SPDX-License-Identifier: MIT -->
# R750: complete SSM CU-mode GPU test

The candidate is numerically exact on the complete fixture but slower in all
six measured pairs. Keep the selected native SSM path. This result does not
change the separately qualified, small Q8 decode gain from R746.

| Complete SSM operator, 2048 rows | Native WGP | Candidate CU | Latency change |
|---|---:|---:|---:|
| All six measured pairs, ms/call | 4.621908 | 4.806569 | +3.995355% |
| Native first, ms/call | 4.612770 | 4.798570 | +4.027935% |
| Candidate first, ms/call | 4.631045 | 4.814569 | +3.962903% |

Timing includes projection and convolution boundary together. Each arm executes
three calls using three distinct weight banks, after 24 equal conditioning
calls. Eight alternating pairs include two predeclared warmups; no slow sample
was removed. These are synthetic operator timings, not model PP/TG.

| Round | Warmup | First | Native ms/call | CU ms/call |
|---|---|---|---:|---:|
| 0 | yes | Native | 4.463704 | 4.616593 |
| 1 | yes | CU | 4.607153 | 4.793894 |
| 2 | no | Native | 4.625459 | 4.800814 |
| 3 | no | CU | 4.632339 | 4.819947 |
| 4 | no | Native | 4.603566 | 4.788254 |
| 5 | no | CU | 4.638872 | 4.814694 |
| 6 | no | Native | 4.609286 | 4.806641 |
| 7 | no | CU | 4.621926 | 4.809067 |

[Every timing and signed delta](SSM-CU-MODE-COMPONENT-R750-TIMES.csv).

## Actual coverage

R749 compiles one private numerical HIP translation unit and passes six CTests,
including the normal/sanitized enqueue tests and composed-reader controls.
The exact selected native R718 numerical and C17 matrix archives are imported
unchanged; the qualifier links against both complete native/CU images.
Independent audit verifies all four projection/boundary symbols and exact ABI.
All257 build-artifact hashes and two external retirement scans pass.

R750 actually executes the GPU fixture with exit0:11 cases,22 complete output
pairs,44 FP64 witnesses,required writes,guards and changed-input graph replays.
Ten full-array pairs reach the private2048-row variant. Six other row shapes
are native tail controls; they do not qualify the private variant beyond2048.
All48 timed complete-array comparisons agree with the retained reference.
Three captured graphs bind16nodes,152argument values and13dependency edges.
The saved CPU replay checks every array byte,22 negative controls and both
complete images actually observed in GPU memory. All31 artifact hashes are
verified before and after that replay. The1,462,789,143-byte compressed full
array archive stays on .157, outside Git; metadata, witnesses and hashes are
retained locally. No model inference, task-quality or full-model throughput
result is claimed for SSM CU mode. No model benchmark follows this regression.

## Failures remain failures

R748's first compile exited1 because the private TU included the C17 grid
header before HIP supplied `__forceinline__`. R749 adds `hip/hip_runtime.h`
before that header; numerical body, order and native archives remain unchanged.
The first R750 read-only freeze SSH connection timed out before admission;
the later read-only check passed. No GPU run was restarted for that timeout.

The frozen R750 reviewer exits1 because the wrapper borrowed the Q8 log/image
directory layout, while the SSM reader expects `fixture.jsonl` and
`loaded-images/`. Its original result and strong/release receipts remain failed.
A separate GPU-masked CPU replay supplies temporary symlink aliases to the
already hash-verified files, then executes the original frozen numerical
readers unchanged. No plan, array, log or reader byte changes, and no GPU retry.
That independent saved-output review passes. The qualified numerical/timing
result is separate from the failed original window status.

## Static facts and limits

The original-Q8 K2560/M16384 SSM projection uses the existing F16 reconstruction,
ordered F32 WMMA, fixed4 tile and convolution history. Both variants have
211used VGPR,23SGPR,49152LDS,zero scratch/spills,256threads and160argument bytes.
The boundary has seven explicit and13implicit arguments,304kernarg bytes.
Actual mode descriptors are WGP1 versus CU0. Projection code grows
19936to19992bytes:17 additional `s_waitcnt`,two `s_waitcnt_depctr`,two fewer
`buffer_gl0_inv` and one fewer `s_delay_alu`;64WMMA and two barriers remain.
Boundary opcode counts are unchanged. These are static counts, not measured
stall times, occupancy or a proven physical cause of the regression.

GPU fixture sampled CPU/GPU peaks69.750/62.000C; saved CPU replay peak72.125C.
Remote CPU limit100C. No host settings, precision, formats or model file change.
NormalR718 remains selected; MTP optimization remains paused.

Plan `e81cbe4e2fd0cd2ccca42b69f8e52304119f6737bc6928e41ef2b6897124a279`.
Original failed strong `b6ee9559ca239060b28c6d9d4725ac4466dfa2211d51950d1b27a1e095f3d040`;
release `b43d441bd6c55290511f84d0f50917fa1b35323f3a01c51f86bfcfdc2f340304`
at2026-11-05T19:34:07.889928+00:00. Two external scans pass before saved CPU
replay; no later scan is claimed. Owner-waived leases=[]/ports=[];no owned GPU
job,waiter,reservation or future grant remains.

Machine-readable record:
`docs/development/validation/qwen-ssm-cu-mode-component-r750-2026-11-05.json`.
Complete retained source/receipts:
`evidence/q2-ar-prefill-recovery-20261019/r748-ssm-cu-mode-build`,
`r749-ssm-cu-mode-build-r2` and `r750-ssm-cu-mode-component`.
