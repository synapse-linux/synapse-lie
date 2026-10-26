<!-- SPDX-License-Identifier: MIT -->
# Complete mask-union run reviewer preparation — R425

R425 closes the missing independent run-review method for the R423/R424
private integer diagnostic. It does not execute the GPU counter, hook a model,
measure mask overlap or change the selected R406 inference binaries. R421's
already-running original-model comparison retains all frozen inputs unchanged.

The purpose is to reject plausible but insufficient evidence before admitting
the next device diagnostic. An archive with correct counts alone cannot prove
the actual executable, graph, loaded image, successful exit or resource closure.

## Frozen-run input contract

`tools/qualification/review-attention-mask-union-run.py` requires the external
SHA256 of a plan with schema
`synapse-lie.attention-mask-union-qualification.v1`. The plan names one fixture,
the exact argv `./lie-attention-union-qualify --qualify .`, staged SHA256 pins
for the executable/both readers/expected image, and the exact image length/hash.
Every staged file is checked; symlinks, traversal and duplicate JSON fields
are refused. This is a future run contract, not a new admitted GPU plan.

The reviewer requires an actual exit0/no-timeout receipt with that exact argv.
It checks all 37 ordered stdout events: 32 eager records, the one captured graph,
three changed-input replay records, and successful final resource/archive/image
closure. Stderr must remain empty; raw bytes are never normalized to hide errors.
Boolean/integer protocol substitutions and missing/extra/partial records fail.

The graph must name the pinned counter symbol, one node/no dependencies,
grid3x1x1, block32x1x1 and zero dynamic LDS. Its two loan addresses must be
aligned, bounded and disjoint; all five by-value plan fields must match the
captured 9-row/32K case. The compiled fixture itself checks those addresses
against its owned mask/output buffers and the complete three-argument binding.

The HSA loader report must name the parent role and exact sizes. The actual
loaded storage must contain the complete 44,088-byte R423 image as its exact
prefix. Both the expected image and full loaded storage receive SHA256 records;
padding is retained rather than silently removed.

Finally, the existing independently implemented whole-row-bitset reader checks
all 35 complete before/after masks, all 7,798 device and CPU-witness counters,
guards, deterministic input recipes and three distinct graph-replay inputs.
Its numerical result is joined with the exit/graph/image checks only after
every part succeeds. Task quality, original-model overlap and performance remain
explicitly unassessed even for a later successful synthetic device run.

## CPU method evidence

Both focused GPU-masked CTests pass with actual exit0:

| Method test | Positive CPU data | Rejecting controls |
|---|---|---:|
| Complete archive reader | Three asymmetric toy records and known bitwise answers | 25 |
| Complete run reviewer | 35 generated records/7,798 counts/72,059,804 archive bytes | 58 |

The second test deliberately changes command exit/timeout/argv, external plan
hash/schema/stage pins, graph symbol/arguments/geometry/aliasing, record inventory,
closure flags, stderr, loader role/size/bytes, full-archive completion and an
actual counter value. Every mutation is refused; the unchanged case is accepted
again afterward. All run records in this test are CPU-generated protocol data.
They are not a GPU execution receipt, model result or performance sample.

The thermal wrapper records local CPU 94.500 C maximum under 98 C, nice10 and
GPU visibility masked. No numerical C/HIP source or binary is rebuilt. Existing
R423/R424 files and all 21 scope plus 77 model-source pins of R421 remain exact.

## Remaining work

After the current R421 window closes and its delivery decision is recorded:

1. Freeze a separate bounded counter GPU scope with fresh live device gates.
2. Execute the saved fixture and retain actual exits, arrays, graph and loaded
   image; collect and reproduce the unchanged complete run review on CPU.
3. Connect an explicit original-model mask diagnostic hook, then measure real
   overlap. Such synchronized diagnostic timings cannot supply PP/TG claims.
4. Use that evidence to decide whether a smaller attention query group is worth
   implementing and numerically qualifying. Preserve existing arithmetic and
   ordinary-decode/MTP routes; no speed prediction follows from source counts.

No additional precision reduction, normal-default change, new GPU admission,
model access, remote build, deployment or future grant is claimed.

[Hash-bound method receipt](../../../../../development/validation/qwen-attention-union-run-review-preparation-2026-10-26.json).
