<!-- SPDX-License-Identifier: MIT -->
# SSM current-input delivery lifetime — R155/R156

The input-lifetime candidate is numerically exact but slows the complete SSM projection/convolution by12.809577%, with0/6favorable timing pairs. Keep it diagnostic-only; the selected R153 product with the qualified HC epilogue remains unchanged. No model inference, PP/TG result or MTP optimization follows.

## Reached operator and one changed axis

The actual normal-product R1542K/PP2048/TG1 trace attributes149.508ms over36calls to the original Q8_0/F16 stacked SSM kernel. It is the largest exact prefill variant in that trace, not an uncompressed F16 weight matrix: M16384/K2560, rows2048,10240convolution channels and four taps. All22original device functions remain byte-identical in the diagnostic object.

Original weight bytes44,564,480; input bytes10,485,760. At the native BM256/BN128/BK2/WM8/WN1 tiling, source-level repeated weight/input load payloads are713,031,680/671,088,640bytes. Those are logical payloads, not measured DRAM traffic or bandwidth ceilings. The new design saves none of these bytes.

The parent prefetches the next encoded weight panel and next F16 input panel into registers before current-stage matrix work. The candidate retains weight lookahead and loads only the current input panel during LDS commit. Tile geometry, wave ownership, source format, decoded values, K16 FP32 accumulation order, convolution/history, tail stores and projection-plus-boundary launches are unchanged. Expected removal of16dword input-lookahead values is a source-lifetime hypothesis; the actual compiler allocation falls only8VGPR. Exposed-load latency and dependency scheduling were risks, not measured causal explanations.

## Compiled resources and source isolation

|Resource|Native|Current-input candidate|
|---|---:|---:|
|VGPR|220|212|
|SGPR|19|19|
|LDS bytes|49152|49152|
|Private scratch bytes|0|0|
|Kernarg bytes|160|160|
|Static instructions|3877|3856|

Both have zero spills, wave32, the same64static WMMA instructions and two static loop barriers. This is not achieved occupancy, runtime instruction count, or a speed claim. Native global128-bit loads remain present. The ordinary compile without the diagnostic definition retains all22GPU bodies and all9public host functions byte for byte, with no candidate entry. No unchanged-product model benchmark is repeated for an excluded candidate.

The C17 plan admits only the original16384x2560shape at1024..8192rows and leaves output unchanged on refusal. Actual GPU qualification reaches1024..2049rows, including1025/1055/1056/2047/2048/2049tails; no larger runtime envelope is admitted. The borrowed enqueue wrapper validates original alignment/channels/taps and propagates enqueue errors. Its only caller is the dedicated synthetic qualifier; ordinary AR and MTP have no selector for it.

## Complete executed checks

Two C17 CPU projection/operand CTests pass normally and the same two pass under ASan/UBSan/LeakSanitizer (four executions). The GPU checks11cases,22complete projection/convolution array pairs,44independent FP64 witnesses,22one-bit corrupted-array controls and19invalid bindings. Required writes, guards and inactive tails pass. Three graph continuations use changed inputs. The graph has exactly four256-thread kernel nodes and two distinct projection functions, one projection plus the common boundary per arm.

The independent full-array checker now also rejects matching poisoned, NaN or infinite required outputs. It allows intentionally unwritten raw QKV interiors while requiring every convolution value, raw tile/history boundary and Z value. Seventeen checker defects reject, including missing required stores in both arms. The frozen full review and independent GPU-masked CPU replay of all2,400,316,160compared bytes per arm agree exactly. The1,462,789,143-byte raw gzip remains owned remotely; it is not claimed collected locally.

## Complete-operator timing

Three distinct44.56MB weight banks and separate outputs are used per arm. Every complete output from48timed calls is checked against retained full references before reuse. Two marked warmups and all six measured alternating pairs remain in the record. No sample is excluded.

|Round|First|Native3calls ms|Candidate3calls ms|
|---:|---|---:|---:|
|0 (warmup)|native|13.2141123|14.9568691|
|1 (warmup)|candidate|13.2738304|14.5829172|
|2|native|13.0444365|15.0236273|
|3|candidate|13.4166260|14.6605949|
|4|native|13.0361156|15.0409861|
|5|candidate|13.3579082|14.6869154|
|6|native|13.0737152|15.5050945|
|7|candidate|13.6003418|14.7992716|

Mean complete latency **4.418285739->4.984249433ms (+12.809577%)**;0/6pairs improve. Lower register allocation did not improve this delivery design. This rejects this exact delayed-input strategy, not all operand/fragment reuse or larger useful-output tiles. No cause-specific memory-latency counter was measured. Large dense/expert, HC projection, readiness and ordinary-AR targets remain open.

## Preserved audit corrections and retirement

An initial local audit driver precreated the exclusive extraction directory; its failure is preserved before correction. A preliminary parent selector matched a sliding-epilogue sibling by a partial mangled prefix. That incorrect resource/disassembly record is explicitly retained as wrong, then corrected using the complete native symbol and exact demangled-name match to R154. Neither record was used for GPU admission or a performance claim. No numerical source changed for those audit fixes.

Plan `2ed22011b2180eef91ded033e0a1f5eb673fd1a7049a53643a17391981195252`; strong `bdde4051a497c78a2d35860d0e93e1c9ea6e545353efb788d5c5e0398f1da312`; release `20bbe6182da40b55fb9aec83ba80930308178f0deefa9881586d4a5b2c17100d`. All21hashes verify:20local plus the remote raw archive. Independent external scans find owned PID/start/groups absent,KFD empty, unchanged model metadata and exact release tail. Standing owner original-FD/GLM-off waivers apply without a held-FD claim. No model hash/conversion/mutation, remote build/install/tuning, foreign cleanup or future grant.

[Structured record](../../../../../development/validation/qwen-ssm-input-late-2026-10-21.json). Source/build/ISA, failed audit records, checker controls, full raw replay and closure are retained under `evidence/q2-ar-prefill-recovery-20261019/r155-ssm-input-late/` and `r156-ssm-input-late/`.
