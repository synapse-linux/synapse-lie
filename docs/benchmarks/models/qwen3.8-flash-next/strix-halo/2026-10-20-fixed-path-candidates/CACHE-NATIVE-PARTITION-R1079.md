<!-- SPDX-License-Identifier: MIT -->
# Cache reuse diagnostic R1079 — November 14, 2026

Original Qwen3.8 Flash Next Q2 weights, ROCm10, native RoPE, F16 KV,
context262144/chunk2048, C1, AR and embedded MTP, automatic RAM cache,
resident-session cache off and SSD off. One order, fixed seed42, eight output
tokens maximum, identical private physical inputs to the failed R1073 scope.
Candidate changes C17 cache policy only; six numerical archives are unchanged.

These are single captured diagnostic calls, **not canonical PP/TG benchmark
results**. They include trace/snapshot work and do not establish statistical
significance or an original Mini quality score. No measured row differences
are tolerated away: all 24 initial full target rows match fresh references bit
for bit and all 24 output streams agree. Both modes retain complete repeated
4650/34600-token inputs, executing zero prefill on those repeats.

For the changed-tail input of 34600 tokens:

| Mode | Cached tokens control → candidate | Executed prefill tokens | Prefill calls | Wall seconds including capture |
|---|---:|---:|---:|---:|
| AR |4096 →30720|30504 →3880|15 →2|23.606 →3.780|
| MTP |4096 →30720|30504 →3880|15 →2|24.928 →3.794|

The shorter changed-tail input has no valid aligned early checkpoint. Both
arms correctly miss, execute4650tokens in three unchanged prefill calls and
take about3.97s AR/4.13s MTP. No unaligned numerical cut is introduced to claim
extra reuse. This repair saves repeated long-prefix work rather than changing
the throughput of the model kernels.

All 32 calls and four masked checks complete, independent remote review exits0,
288collected artifact hashes and all six traces verify; local replay is identical.
Strong closure and release pass. The first native external check exits1because
ports are not yet freely bindable; its false receipt is retained alongside the
later unchanged-checker positive retirement reconciliation. No task or model
workload is restarted and no future GPU window is granted.

[Complete source/binary/plan/result binding and limits](../../../../../development/validation/mini-cache-native-partition-original-result-r1079-2026-11-14.json).
