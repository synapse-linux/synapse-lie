<!-- SPDX-License-Identifier: MIT -->
# R650: current SSM fixed-grid traversal, implemented and compiled

Private implementation and CPU/static qualification complete. No new GPU
execution, numerical acceptance, operator timing or model-throughput result.
Normal R648 selected by R649 remains unchanged; MTP optimization remains paused.

## Current cost and the distinct experiment

The completed R649 selected-binary profile reaches the original-Q8 SSM
projection36times per2048chunk:148.119702ms/chunk,11.611007%of measured prefill
kernel time. This is the actual current profile, not an old-format estimate.
Its code is byte-identical to the current accepted LDS-colour function.

The R140 group4 trial had mixed model cells on an older non-buffer/non-colour
parent,with416-byte kernarg. Its timing is not transferred here. The new
candidate retains current original-Q8 raw-buffer fetch, K32-dependent LDS
colour, K16 WMMA order and the complete four-tap convolution operator. It only
specializes block coordinates for the reached2048-row/16x64grid. No activation
or weight conversion, extra allocation, stream, launch or synchronization.

One matrix is44564480bytes. Native logical source requests per operator are
713031680weightbytes and671088640activationbytes,with10485760activation
footprint. Grid ordering removes none of these logical requests. Physical
DRAM/cache traffic and a bandwidth ceiling are unmeasured. Locality is a
hypothesis; fixed coordinate ranges also change compiler addressing/scheduling.
A future timing gain cannot by itself identify cache reuse as the cause.

## Concrete code and complete grid proof

- `include/lie/qwen_ssm_grid.h` shares one C17/device integer coordinate map.
- `ssm-grid4-fixed-compose.py` applies one reversible coordinate edit to the
  sole canonical numerical body. All numerical source and guards remain exact.
- `ssm-grid4-fixed-probe.hip` compiles the current native functions plus one
  private `DenseF16SsmGrid4FixedKernel` instance.
- `ssm-grid4-fixed-entry.inc` uses the actual shared C17
  `lie_qwen_ssm_lds_layout_plan` before enqueue, with the native12argumentframe
  and unchanged convolution boundary. Neighbor/tail shapes refuse without a
  launch; normal products keep their existing routes.
- The normal caller remains `LieSsmQ8BufferEnqueue<true>` in
  `ssm_q8_model_entry.inc`; it does not yet select this private candidate.

For each legal block(x,y), the fixed mapping is:

```text
feature_tile = (y AND 60) OR (x AND 3)
token_tile   = ((y AND 3) << 2) OR (x >> 2)
row_start   = feature_tile * 256
token_start = token_tile * 128
```

Independent division/remainder group arithmetic and inverse coordinates
check all1024tiles exactly once. Invalid grids/coordinates/null output refuse,
leaving output unchanged. Runtime admission fixes16x64/256threads before launch.
The device helper has no gridDim operand. Source arithmetic/reduction order
is unchanged; actual floating-point results still require the GPU oracle.

## Actual tests and compiler evidence

Five CTests pass,including ASan/UBSan/LSan:normal and sanitized C17 mapping,
normal and sanitized actual enqueue bodies with fake vendor leaves, and
reversible canonical composition. Per mode:1024unique mapped tiles/20 refusals;
8valid pointer-alignment arms/456pre-enqueue refusals/16sticky-error checks.
Composition rejects5invalid anchor/grid-read cases. These are CPU tests.

| Actual compiler quantity | Current native | Private fixed group4 |
|---|---:|---:|
| Full function bytes | 21888 | 19936 |
| Static encoded packets | 3872 | 3551 |
| Used VGPR | 211 | 211 |
| Used SGPR | 23 | 23 |
| Static LDS bytes | 49152 | 49152 |
| Private scratch/spills | 0 | 0 |
| Kernarg bytes / explicit arguments | 160 / 12 | 160 / 12 |
| Wave / block threads | 32 / 256 | 32 / 256 |
| Static WMMA packets / block barriers | 64 / 2 | 64 / 2 |

All26preexisting complete functions and metadata match retained normal R627
and the selected R649 SSM code exactly. The new candidate uses fewer encoded
packets and narrower address operations; floating-point dual-issue scheduling
also changes. Static packet counts are not dynamic operations or timings.
No occupancy, speedup or bit-exact output claim follows from compilation.

Initial CPU test compilation failed on misleading indentation; fixed before
any HIP object qualification. Initial audit summary used the wrong byte-count
key; the next attempt refused to overwrite its prior image directory. Both
real failures/source/logs remain. The final complete audit exits0; it changes
no GPU code or assertions. Peak local build temperature82.125C,visibility masked.

## Remaining qualification, before any default change

- [x] Bind the actual current costly caller/shape/format and prior negatives.
- [x] Implement current-buffer/current-LDS fixed4 traversal and checked C17 map.
- [x] Build actual HIP object;CPU/sanitizer/enqueue/coordinate tests pass.
- [x] Prove all26native functions unchanged, full ISA coverage and160-byte ABI.
- [ ] Link the new entry into the complete operator fixture with exact symbols.
- [ ] Validate the new reader against bad selections/arrays/timings/graphs.
- [ ] Freeze a bounded GPU plan against fresh release/live admission gates.
- [ ] Execute full arrays/guards/poison/FP64/changed-input graphs,actual complete
      loaded-image proof and both-order complete-operator latency,keeping all data.
- [ ] If numerically/resource-qualified and beneficial,wire the actual shared
      model caller and measure PP2048/TG128 corpus-walk against selected R648;
      preserve ordinary decode and the existing full-context follow-up policy.

No new GPU window/admission or future grant is created by this CPU milestone.
Broader P01/P05 and2300PP/37ordinary AR remain open.
[Bound preparation receipt](../../../../../development/validation/qwen-ssm-grid4-fixed-preparation-r650-2026-10-31.json).
[Latest actual model test remains R649](HC-UP-PANEL-NORMAL8K-R649.md).
