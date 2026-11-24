<!-- SPDX-License-Identifier: MIT -->
# Retain the attention caller specialization by measured row shape — R479

The complete seven-case synthetic qualification passes:all14native/private
Q/gate/K/V pairs and112arrays are bit-identical,including complete untouched
cache/outer guards and changed-input replays. Actual14graph ABIs,complete
loaded images,27collected hashes,byte-identical independent reader replay and
two external retirement scans pass. Mathematical raw/FP64 errors remain
explicit diagnostics,not an original-F32 or model-quality acceptance claim.

Advance the exact2048-row caller to shared-core model qualification first.
Its complete projection/norm/RoPE/KV latency improves3.999534to3.907162ms
(-2.309584%),with all four paired changes favorable. This is the geometry
reached by the canonical PP2048/chunk2048 prefill. It is not a measured model
PP improvement and does not authorize changing the selected normal build yet.

Retain the1024/1025/2049-row results as separately qualified favorable shapes:
all four pairs improve in each case,by1.5520/1.9850/1.9812%in their means.
Do not extrapolate an interval or context-length boundary from these points.

The4096-row mean improves0.078275%,with only one of four pairs favorable.
Preserve this small positive mean and its three opposing pairs as unresolved
evidence;there is no minimum-percentage veto. Keep its native selector until
there is adequate qualification for the actual shared-core caller.6144rows
regresses1.669179%in all four pairs;8192rows regresses0.231387%with opposing
pair signs. Keep native for those shapes. Do not enable the specialization
globally or discard its smaller-shape benefit because larger shapes regress.

Next implementation must connect the measured exact-shape choice to the shared
C17 owner used by bench/server,preserve the original native fallback on other
shapes/targets and verify the actual loaded specialized entry. Keep original
Q8_0/F16/F32/F16-KV formats and the same numerical body,with no added user flag
or model mutation. Any matched model comparison uses the existing canonical
C1 AR/noMTP PP2048/chunk2048/TG128 corpus contract. Decode remains native;MTP
optimization remains paused. Serving/concurrency and original-quality gates
remain separate. No speed is inferred from packet/VGPR counts or shifted timers.

The selected normal R467 and historical full256K reference remain unchanged.
After delivery of this retained benefit,the larger measured ordinary-AR Q8
and HC costs remain the performance priority;2300PP/37AR are still open.

[All shapes and signed pairs](ATTENTION-FIXED-SHAPE-R479.md).
[Every warmup and measured sample](ATTENTION-FIXED-SHAPE-R479-SAMPLES.csv).
