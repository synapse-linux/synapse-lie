<!-- SPDX-License-Identifier: MIT -->
# IQ2 dead-tile epilogue preparation — October 25

Follow-up: [R339b/R340 GPU qualification is complete](IQ2-LIVE-EPILOGUE-RESULT.md).
Both exact instances are slower and remain OFF. The text below preserves the
pre-run preparation scope; the later result also records the initial stale
expected-image failure and the added complete-image binding gate.

R338 is a CPU/static preparation, with GPU visibility masked. It does not
change the selected R334 normal product or establish a speedup. R335 remains
the latest matched model measurement of that product. No R338 GPU window
has been frozen, admitted or staged.

The two hash-verified R335 PP2048 diagnostic traces each contain 48 BN128
paired IQ2 calls followed by 48 BN64 tail calls. These are gate/up projections
for one expert, not two experts packed together. Each descriptor launches ten
feature CTAs, each with 256 threads. The selected R334 trace spends
133.849105 ms in BN128 and 83.521596 ms in BN64. These are diagnostic kernel
durations, not new throughput observations or a long-context profile.

The existing C17 encoder and kernel already avoid important empty work:

- `lie_qwen_route_mixed_tiles` emits full pairs of 64-row groups as BN128 and
  an odd remaining group as BN64, preserving expert-major order.
- Bounds pad each expert to 16 rows. The kernel avoids activation LDS stores
  for wholly dead 16-row fragments and skips their WMMA operations.
- The paired epilogue still scatters all accumulator fragments to LDS and
  executes two CTA barriers for each nominal 16-row tile, including wholly
  dead ones. Its output predicate prevents invalid global stores but does
  not remove that shared-memory/barrier work.

For each layer, actual routed slots are `2048 * 10 = 20480`. At most 512
occupied experts add at most 15 padding rows each:

```text
maximum_padded_rows = min(nominal_capacity, 20480 + 512 * 15)
dead_tiles_lower_bound = (nominal_capacity - maximum_padded_rows) / 16
nominal_capacity = 128 * wide_descriptors + 64 * tail_descriptors
avoidable_CTA_barriers_lower_bound = dead_tiles_lower_bound * 10 * 2
```

Observed nominal capacity ranges from 25,472 to 39,040 rows, mean 32,128.
Across the 48 layers, even that conservative bound proves at least 12,332
wholly dead token fragments, 246,640 logical CTA barrier instances and
1,010,237,440 bytes of logical LDS scatter stores. These are source-derived
work bounds, not dynamic counters, physical DRAM transactions, a measured
memory ceiling or time saved. The CSV does not retain exact expert counts;
do not infer an exact live-row histogram or skipped WMMA count from capacity.
[Every layer/arm launch and conservative bound](IQ2-LIVE-EPILOGUE-LAUNCHES.csv).

The private candidate adds only a CTA-uniform epilogue condition:

```text
for j = 0 .. token_tiles-1:
    if j >= live_token_tiles:
        continue
    execute_original_LDS_scatter()
    original_CTA_barrier()
    execute_original_valid_output_stores()
    original_CTA_barrier()
```

All threads use the same descriptor and bounds. The final compute-stage
barrier and both barriers of each live epilogue tile remain. K order, decoded
weights, arithmetic precision, SwiGLU, partial-tile stores, output mapping,
LDS allocation, ABI and workgroup geometry are unchanged. There is no normal
model selector. BN64 retains the selected native commit; BN128 retains the
accepted direct-group commit. This is distinct from the negative R321 BN64
commit replacement and the already present activation/WMMA liveness guards.

| Exact tile | VGPR native / candidate | LDS bytes | Kernarg bytes | Static instruction packets native / candidate | Scratch / spills |
| --- | ---: | ---: | ---: | ---: | ---: |
| BN64 | 104 / 107 | 17,536 | 96 | 1005 / 1031 | 0 / 0 |
| BN128 | 142 / 149 | 25,728 | 96 | 1662 / 1724 | 0 / 0 |

Static barrier instruction counts remain 10/10 and 18/18: the candidate
guards execution rather than removing the live instructions. Extra registers
and branches can offset the avoided work; no occupancy or speed conclusion
follows from this table. Inventories cover complete ELF function extents,
including every return block and excluding alignment padding.

Two private qualifiers compile and bind all 44 device bodies and all three
whole numerical images per executable to the audited objects. Normal HEAD
rebuilds preserve all 43 ordinary bodies and metadata exactly. The selected
native BN64 object predates extra default-false template parameters. An initial
strict comparison rejects that preexisting rebuild difference. A separate
HEAD control proves it predates R338; the reached BN64 instruction stream and
resources are exact after resolving two PC-relative pointers to byte-identical
read-only tables. This is not a byte-identity or performance-neutrality claim
for a rebuilt product. The qualifier uses the actual selected control object.
The normal archive remains unchanged.

Ten focused CTest executions pass across both qualifier configurations,
including four ASan/UBSan/LSan executions with leak detection enabled. The C17
checks cover raw/padded store domains for every row count 0..8192 and both
widths, the real mixed-map encoder and invalid bindings. The reviewer has
three unit groups with 22 rejected graph/count mutations and retains slow
timing pairs. These CPU checks are not GPU numerical or race qualification.
The initial missing-declaration compile failure is retained and corrected.
Local peak CPU temperature is below 84 C; no local GPU test runs.

The retained complete-array/encoded-FP64 oracle is reused. Private timing
cohorts preserve its array sizes but now stay within the actual mixed-width
domain: BN64 counts are at most 64; BN128 counts occupy an even number of
64-row groups. Numerical corner cohorts still cover smaller/nonpadded tails.
Do not transfer the historical wider kernel's all-40-row timing to selected
BN128 model work. Both new qualifiers require exact full graph symbols and
count records; compilation does not prove these runtime checks have passed.

The preparation declared these gates; the follow-up resolves them as follows:

- [x] Independent review and bounded methods are frozen against each verified
  predecessor; corrected R339b and separate R340 receive fresh admissions.
- [x] Both widths pass full-array/FP64/changed-input graph/tail/guard/refusal
  and actual-loaded-image gates, exact replay and retirement. All samples stay.
- [x] Each width regresses complete-operator timing and remains private/OFF.
  There is no new model selector, whole-model benchmark or automatic admission.
- [ ] Broader P02 operand work and the prior R335 small ordinary-AR guard remain
  open; these two negative instances do not resolve those requirements.

[Typed preparation record](../../../../../development/validation/qwen-iq2-live-epilogue-preparation-2026-10-25.json).
