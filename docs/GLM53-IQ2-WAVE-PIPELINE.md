<!-- SPDX-License-Identifier: MIT -->
# Original IQ2 paired expert pipeline from Kyojin's GLM design

The independently fetched native GLM MoE source at Kyojin pin
`9b43d671640f227277dad68002679f9857aba336` was missing from the earlier
25-file review. Five additional official files now have their Git blob IDs
verified against the retained pinned tree, with byte counts and SHA256 in
[the source receipt](../evidence/glm53-routed-source-review-20261010-r1/source.json).
The initial sandbox DNS failure is retained. No upstream code was executed.

This corrects an important source attribution: the GLM WMMA caller has no
2048-row upper bound. The old limit belongs to a legacy Qwen route. Native
GLM defaults to 128 token rows, two output tiles per wave, wave-private
weights and double-buffered block-shared activations. The weight format
differs, but this scheduling mechanism is applicable to original antirez
IQ2 bytes. LIE's benchmark input and 2048-token chunk contract are unchanged.

The first port changes only paired IQ2 BN64. Each weight row is loaded by
two lanes in the same wave that consumes it, so weight staging needs a wave
barrier, not a block barrier. Two activation banks let one iteration consume
the current bank while preparing the next. An LDS-only wait and block barrier
leave future global prefetches in flight, followed by the original ordered
WMMA products. A final block barrier protects the shared-memory epilogue.
Original scale rounding, IQ2 codebook, SwiGLU, scatter, Q2 down and decode are
preserved. No model conversion, new quantization or persistent buffer is added.

The pinned Kyojin optional address-space optimization is not copied: LIE's
saved IQ2 body already emits `global_load`, with zero `flat_load` instructions.
The useful difference here is synchronization and activation buffering.
Release compilation on gfx1151 changes the active paired body's register
count from 96 to 97 VGPR, with zero private scratch. Its code grows from
10,692 to 10,868 bytes. Only this body changes size/resources among twelve
device functions; six other raw hash differences may contain relocated
addresses and are not advertised as instruction changes. These static
counts establish neither a latency gain nor model throughput.

The existing numeric fixture has a `--compact-experts-wide-only` selector.
It advances the deterministic weight generator through the four unchanged
small cases, then runs the same T1024 and T2048 cases, including the actual
K4096/FF2048/E288/top8 geometry. No previously qualified small case is rerun.
The new pipeline exits 0 on the owner-reserved `.155`: complete fused middle
outputs equal the separate original projections plus SwiGLU, sampled FP64
middle/down dots have zero violations, and all existing guards, route maps,
finite checks and scale packing checks pass. The maximum sampled absolute
error is 2.93255e-5 under the unchanged operator tolerance. These are synthetic
operator results, not a task-quality verdict or performance measurement.

The two cases complete in about 4.84 seconds, with CPU peak 74.5 °C. The
runner and independent closure exit 0, model files are not opened, KFD is
empty and the original `.155` lease is free. No `.157` operation occurs.
[Frozen numeric plan](../config/glm53-iq2-wave-pipeline-numeric-155-20261010-r1-plan.json),
[raw results](../evidence/glm53-iq2-wave-pipeline-numeric-155-20261010-r1/command.stdout),
[independent closure](../evidence/glm53-iq2-wave-pipeline-numeric-155-20261010-r1/strong-closure.json).

The candidate core benchmark is linked from saved DPP/cap256 objects, replacing
only the routed archive. Control is the existing executable `6caffe50…`, not
a rebuilt reference. Separate BF16/router candidates reuse the original GPU
archives and change only the C17 prefill dispatch. The canonical 16K C1/TG128
comparison uses original physical IDs, eight 2048-token chunks, capacity32768,
cache0, warmups0 and repetitions1. The IQ2-only arm measures 201.532 PP
versus 196.370 for the saved parent (+2.629%), with all 128 output IDs equal.
The combined BF16/router/IQ2 arm reaches 274.629 PP; full rates and timing
limits are in [the canonical comparison](GLM53-MATRIX-IQ2-REOPENED.md).
Final task scoring remains separate under the
[corrected quality policy](GLM53-QUALITY-AUDIT.md).

## BM256 × BN80 dispatch correction and performance screen

BM256/BN64 is already connected by `LIE_GLM53_IQ2_PAIR_BM256`. Its fetch uses
`flat_row = tid / 2 + 128 * u`, splits gate/up at `flat_row >= kRows`, and
addresses `flat_row % kRows`. Each wave loops over both `u` tiles and reuses
the same activation fragment; the epilogue writes both accumulators through
its coalesced LDS transpose with the original clamps, F32 SwiGLU and
narrowing order. This implements Kyojin `mpw2`'s two-output-tile-per-wave
reuse for the original IQ2 bytes.

The one-shot original-model screen measures PP +5.80% at16K and -0.18% at128K
against the saved BM128 path. BM256 therefore remains a measured
context-sensitive candidate, not unfinished source work. The active
composition already selects it.

`LIE_GLM53_IQ2_PAIR80` selects BN80 expert tasks. A source audit caught a
dispatcher mismatch after the first screen: `pair<BN>` selected BM256 only
when `BN==64`, so the two earlier BN80 runs used BM128 even though the BM256
CMake option was enabled. Those samples are retained and relabelled; they do
not measure BM256/BN80. The dispatcher now admits BN80 to the BM256 branch, and
the existing two-bank activation pipeline runs for that opt-in geometry.

The corrected one-shot comparison uses the same canonical physical16K input.
At canonical16K, BM256/BN64 measures308.592 PP / 10.546 TG tok/s; true
BM256/BN80 measures277.249 / 10.109 (−10.16% PP, −4.15% TG), while first
token and total time improve20.33% and16.68%. At canonical128K the same true
BN80 candidate measures288.921 / 9.151 against the saved BM256/BN64 control's
264.844 / 7.944 (+9.09% PP, +15.20% TG), with first-token and total time
improving8.26% and8.35%. The output differs at128K. These are one-shot samples;
the direction change prevents a general gain claim and output differences are
diagnostic only.

Keep `PAIR80` experimental and default OFF. The corrected path is context
sensitive in the two one-shot samples, but BM256/BN80 has the same per-chunk
geometry at both points; total context is not yet a direct kernel dispatch
input. The next source candidate is per-expert tile choice from device-side
compact bounds; Kyojin's CPU-visible expert histogram cannot be copied directly
without adding a host readback to LIE. Build occupancy partitions on the
device, keep decode on its short-token geometry, and expose context routing
explicitly before selecting the long-context candidate.

The exact plans, relabelled earlier samples, corrected source hash, timings,
pre-admission sandbox failure and strong closures are in the
[BM256/BN80 comparison record](../config/glm53-iq2-pair80-bm256-wave-155-20261010-r1-results.json).
The guarded `.155` runs use C1, chunk2048, TG128, cache0, no warmups and one
repetition. Model identity and lease are unchanged; process groups retired,
and independent closures verified empty KFD and a free lease. Numerical/task
diagnostics did not gate performance observation.

Sources: [GLM caller](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/block_sparse_mlp.py#L1701),
[native grouped GEMM](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L710),
[LIE port](../src/models/glm53/qwen_routed_body.hip.inc),
[compile/link provenance](../evidence/glm53-iq2-wave-pipeline-local-r2/ready.json),
[device-function comparison](../evidence/glm53-iq2-wave-pipeline-local-r2/static-diff.json),
[BM256 whole-model results](GLM53-KYOJIN-PORT-ROADMAP.md#second-conversion-result-paired-iq2-bm256).
