<!-- SPDX-License-Identifier: MIT -->
# Original Q2 down: packed weights and wave pipeline

The opt-in `LIE_GLM53_Q2_DOWN_PACKED_PIPELINE` path is connected, compiled
and measured on `.155` localhost. It remains available and default OFF.
The two original-model observations do not establish an attributable gain or
regression. The saved composite remains the reference; it was not rebuilt
or rerun. [Full measurements, frozen plans and receipts](../config/glm53-q2-packed-pipeline-155-20261010-results.json).

## Source change

The existing Q2 down kernel has two loader lanes per output row. Both read
the same 32 encoded bytes for different two-bit shifts, repeat that read at
the next reduction stage, and reload the superblock scale at each stage.
The candidate divides the raw plane between those lanes, retains it across
two stages, and retains the global scale across four stages. Codes stay
packed in LDS until the consuming wave extracts them. Activations use two
alternating LDS banks, extending the existing paired-IQ2 wave pipeline.

For one row's 256 weights, the source issues 64 raw-code bytes instead of
256, and eight global-scale bytes instead of 32. The 16 affine-scale bytes
are unchanged. These are logical source reads, not measured DRAM traffic
or a predicted speedup. The original F32 affine coefficients, four-value
F16 palette and WMMA accumulation order are preserved. Only scaled Q2 down
with BN48 changes; decode and the narrow residual paths remain unchanged.

This is a first-party adaptation of the scheduling design in Kyojin's
`exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu`, pinned at
`9b43d671640f227277dad68002679f9857aba336`. Its native grouped-MoE path
separates wave-private weights from shared, double-buffered activations.
No EXL3 decoder is imported. The existing attributed LIE/Qwen Q2_K reader
and copyright notices remain.

The saved gfx1151 binary audit finds just one changed device image out of
ten, and one changed routed specialization. VGPR use falls from 96 to 89,
with no scratch allocation or spills in either binary. LDS rises from
18,560 to 20,736 bytes; static instructions rise from 2,916 to 2,965.
Resource counts neither qualify nor veto a performance run.

## Canonical 2K observations

All rows use the existing `synapse-lie-bench --suite core`, the original
antirez GLM-5.3-Flash Q2 GGUF, the same 2,048 physical IDs, capacity 4,096,
C1, chunk 2,048, TG128, cache off, no warmups and one repetition per run.
The first two new rows are separate observations, without averaging,
discarding an outlier, subtracting a stall or changing the reference.

| Executable / observation | PP tok/s | Plain TG tok/s | First token (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: |
| Saved composite reference | 362.907 | 10.431 | 11.112 | 26.099 |
| Packed Q2, first run | 253.763 | 10.561 | 13.581 | 28.347 |
| Same packed Q2 binary, repeat | 367.201 | 6.608 | 19.540 | 34.644 |

Prefill changes are −30.07% and +1.18% against the saved reference. The
repeat's decode is slower despite unchanged decode instructions, and both
total request times are worse. Neither the best nor the worst row establishes
the effect of the Q2 patch. All 128 generated IDs match the reference in
both observations; this is a diagnostic, not a task-quality qualification.

## Why the first result was investigated

One diagnostic trace was collected after the first uninstrumented run. It
records 42 calls to the modified Q2 down kernel totaling 0.827649 seconds,
with individual calls between 18.367 and 20.655 milliseconds.

The same trace contains an unchanged KDA Q/K MMQ call lasting **2.277587
seconds**. The other 67 calls of that kernel range from 6.520 to 8.027
milliseconds. This is the original model's Q4_K projection, outside the
changed Q2 body; all other device images are byte-identical to the saved
composite. The trace does not identify the cause: memory-fault/migration
counters were not collected. It also cannot prove that the earlier
uninstrumented run had the same stall. The exact candidate repeat above
was warranted by that unresolved variation; it did not rerun the reference.

The instrumented prefill contains 7.975 seconds of kernel activity, including
the outlier. IQ2 paired computation takes 1.331 seconds, Q2 down 0.828,
dense Q8 I8 0.766 and chunk KDA 0.681. Decode Q8 vectors take 4.254 of
11.262 kernel seconds. These are phase-attribution data, not replacement
PP/TG values or current long-context shares.

## Validation and disposition

GPU-masked compilation of the existing benchmark and numerical fixture
exits 0. The existing T1024/T2048 compact-expert fixtures also exit 0:
guards, maps and finite checks pass, and 136 sampled Q2 dots produce no
legacy FP64 threshold flags. The unchanged IQ2 fused/separate check is exact.
These are synthetic operator diagnostics; original-model performance ran
first and was not conditional on them. Task integration remains grouped at
the end of the source import.

All four local windows are strongly closed, their artifacts verified, owned
groups retired and the original epoch lease released. No `.157` access,
service change, installation, model conversion or cleanup occurred.

Keep this candidate available without promoting it into the measured
composition. Continue the existing native-expert and dense-Q8 source work,
while treating isolated stalls as an unresolved measurement issue. The
saved composite is still **362.907 PP / 10.431 plain TG tok/s at 2K**.
