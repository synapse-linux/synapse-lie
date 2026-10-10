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

## Next native idea: two weight tiles per wave

The pinned `mpw2` body assigns two output tiles to each wave so that one
activation fragment feeds two matrix products. LIE's paired IQ2 body
currently uses one tile per wave: four waves produce gate rows and four
produce the matching up rows. The current wave pipeline changes the staging
schedule, but does not yet make this second transfer.

A source-only review of a paired BM256/BN64 variant identifies three coupled
changes. Weight fetch must use `flat_row = tid / 2 + 128 * u`, select gate
or up with `flat_row >= kRows`, and address `flat_row % kRows`. The current
paired fetch omits `u` and therefore cannot be generalized by removing its
BM128 assertion. The matrix loop already has the two-tile accumulator
dimension. Its activation fragment is outside that dimension, providing the
intended reuse once both weight tiles are addressed correctly. The paired
epilogue, however, currently reads only `acc[0]` and joins gate/up across
four-wave halves; it must change with the fetch layout.

With two tiles, the same wave can own corresponding gate and up values.
That makes a register-side SwiGLU followed by a coalesced transpose a useful
candidate, while retaining the original clamp, F32 expression and narrowing
order. Direct scattered stores from WMMA registers would lose the existing
coalesced output layout. This is an implementation proposal, not a compiled
kernel or a measured gain.

At fixed BN64/BK2, the current source formulas give 25,856 bytes of LDS for
BM128 and 35,072 for BM256. Accumulator storage doubles from four to eight
F32x8 vectors per lane. Actual register allocation, resident workgroups and
spill behavior need a code-object check; the unchanged 32-bit register width
does not make this additional live state free. This is a distinct tradeoff
from expanding the expert-token tile to BN128, whose value depends on the
observed bucket sizes. Neither experiment requires changing the canonical
2048-token input chunk or the GGUF quantization.

Sources: [GLM caller](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/modules/block_sparse_mlp.py#L1701),
[native grouped GEMM](https://github.com/Yamz-Labs/kyojin/blob/9b43d671640f227277dad68002679f9857aba336/exllamav3/exllamav3_ext/quant/exl3_moe_prefill.cu#L710),
[LIE port](../src/models/glm53/qwen_routed_body.hip.inc),
[compile/link provenance](../evidence/glm53-iq2-wave-pipeline-local-r2/ready.json),
[device-function comparison](../evidence/glm53-iq2-wave-pipeline-local-r2/static-diff.json).
