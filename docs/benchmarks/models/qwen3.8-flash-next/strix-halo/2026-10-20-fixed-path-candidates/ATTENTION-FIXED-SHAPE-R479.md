<!-- SPDX-License-Identifier: MIT -->
# Complete attention projection caller-surface comparison — R479

All seven synthetic cases pass exact native/private Q/gate/K/V bits,full cache/outer guards,changed-input replay,14actual graph ABIs and complete loaded images.112arrays/14pairs and every84timing record are retained. Independent literal/FP64 deviations remain diagnostics;this is not original-F32/model-quality qualification.

Same numerical R459 image,original Q8_0 weights/F16 inputs/F32 Q/gate/F16 KV,no model access. Only M13312/K2560 caller propagation differs between the native and private entries. Each arm has eight prewarm/eight timed graph replays per alternating-order round;two warmup rounds and four measured pairs per shape. Table times are complete projection/norm/RoPE/KV milliseconds per call,not model PP/TG.

| Input rows | KV position | Native ms | Candidate ms | Latency delta | Candidate faster pairs |
|---:|---:|---:|---:|---:|---:|
| 1024 | 0 | 1.958227 | 1.927836 | -1.5520% | 4/4 |
| 1025 | 1 | 2.142120 | 2.099599 | -1.9850% | 4/4 |
| 2048 | 0 | 3.999534 | 3.907162 | -2.3096% | 4/4 |
| 2049 | 262144 | 4.120147 | 4.038520 | -1.9812% | 4/4 |
| 4096 | 4096 | 8.899837 | 8.892871 | -0.0783% | 1/4 |
| 6144 | 131072 | 21.023979 | 21.374907 | +1.6692% | 0/4 |
| 8192 | 262144 | 33.128602 | 33.205257 | +0.2314% | 2/4 |

Negative latency delta means the candidate is faster. Every opposing pair and warmup remains in the CSVs. Shapes have different work volumes/positions;their means are not averaged into a model-throughput claim. Observed lower-latency shapes remain candidates for phase/shape-specific model qualification;this report changes no normal selector or build.

All27collected hashes,byte-identical frozen-review CPU replay and two external owned-process/group/KFD scans pass. Strong `19c07533d3a4bdc0a823b014f58ef7cb9e0cc14d343e554365c77f66b17359cb`;release `b7d9c07b68f14a312f3eb2babb04794e0edd9393519e5f572f656143e049d557` at2026-10-27T20:05:14.314519+00:00. Leases=[]/owner-waived-five-fds;no waived lock operation. Model metadata/boot/release registry unchanged;no ports configured/checked in this CLI-only scope.

R477 failure/partial timings stay retained;none is mixed into this fresh full comparison. The fixture-only logical-capacity correction keeps all three physical post-tail canary rows and the original maximum. R467 remains the selected normal build,MTP paused,2300PP/37AR open. No additional precision narrowing,model mutation,service deployment or future grant.

[Every shape and pair](ATTENTION-FIXED-SHAPE-R479.csv). [All84samples including warmups](ATTENTION-FIXED-SHAPE-R479-SAMPLES.csv).

Local evidence:`evidence/q2-ar-prefill-recovery-20261019/r479-attention-guarded-full-gpu/`,including full raw arrays,loaded modules,receipts,`component-result.json`and`independent-replay.json`.
