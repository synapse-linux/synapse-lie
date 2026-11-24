<!-- SPDX-License-Identifier: MIT -->
# R659: descriptor-reuse Q2 traversal, implementation and CPU/static checks

The new private instance keeps native CTA coordinates when a physical group
has no repeated expert. It transposes only groups with a repeated expert ID.
Implementation, compilation and CPU/static checks pass. **GPU numerical and
performance qualification is pending.** No new model PP/TG result or normal
promotion is established by this checkpoint; normal R654 remains selected.

**Follow-up:** [R660 actual GPU qualification](Q2-REUSE4-COMPONENT-R660.md)
subsequently passes the complete numerical/graph/image gate and measures both
distributions. Skew improves1.424602%;uniform mean is slower0.181066% with
opposing order signs. The original-model screen remains open. Statements below
describe the R659 preparation checkpoint,not the later completed GPU follow-up.

## Measured motivation and one hypothesis

The current R655 trace intake, R656, prices original routed Q2 down at
149.885 ms per chunk2048, 48 calls, 11.7535% of classified kernel duration.
R658's complete operator regressed 2.397271% for uniform40 but improved
2.051434% for skewed routing. Both signs are retained; the uniform regression
prevents global admission of that instance. Neither result measures cache hits.

This follow-up changes one L7 traversal axis. Read the low 16 expert bits
of at most four existing descriptors. Use one decision for the entire
physical group, including the last group of one, two or three descriptors:

```text
group = floor(y / 4) * 4
live = min(4, descriptor_count - group)
reuse = any two expert IDs in tiles[group .. group + live) are equal

if reuse:
    serial = x + 20 * (y - group)
    feature = floor(serial / live)
    descriptor = group + serial % live
else:
    feature = x
    descriptor = y
```

Every CTA in a physical group sees the same predicate. Both maps are
bijections over that group's coordinates; choosing per CTA's feature would
instead introduce collisions. Expert ID equality ignores the high token-tile
bits, and no padded descriptor is read. The policy has no context cutoff,
synthetic-pattern identifier, expert-popularity threshold or fitted gain floor.

The expected trade is nearer expert-weight-panel reuse versus activation
locality and predicate overhead. The descriptor loads/comparisons are included
in the future complete-operator timing, not subtracted. No benefit is assumed.

## Source, caller and unchanged arithmetic

Reference: `kernels/hip/qwen_flash/routed.hpp:RoutedQ2HalfStorageKernel`.
Candidate: generated `RoutedQ2Reuse4Kernel`, launched only by
`tools/qualification/q2-reuse4-probe.hip:lie_qualify_q2_reuse4`.
The fixture uses the shared C17 exact-shape/borrowed-binding owner through the
unchanged `q2-grid4-entry.inc`; refused calls never enqueue, and a failed
enqueue is not retried through another route. No normal-model caller changes.

The new composer reuses the R657 reversible coordinate composition, changing
only its name and coordinate selector. Reversing these edits reproduces the
canonical numerical body exactly. Original Q2_K, M2560/logical K640/physical
K768, BM128/BN48/BK2, block256/wave32, weight reconstruction, F32 accumulation,
inverse product, RN-half output and descriptor payloads remain. There is no new
weight mirror, packing, requantization, CPU forward or persistent numerical copy.
The native control is the unchanged R657 object, rebound to the current
selected model archive; it is not rebuilt.

## Actual tests and static evidence

| Check | Actual result |
|---|---|
| Focused CTest | 6/6 pass, including ASan/UBSan/LSan map and owner boundaries |
| Mapping | 21,453,200 coordinates in each normal/sanitized mode; all four-ID equality assignments, arbitrary descriptor order, mixed groups and tails |
| Wrong-map controls | Always native, always transposed, wrong expert-bit width and per-feature decisions each fail the checker |
| Reader | 17 new refusals plus unchanged 41 typed-grid and 76 full-array/FP64/argument/timing controls |
| Capability/configuration | Missing private capability, mixed axis and wrong GPU target each return nonzero as expected |
| Build | Local GPU-masked HIP/C17/C++20 compile and client link pass; masked build-info exits 0 |
| Native preservation | All 42 original GPU functions and complete metadata match the current parent |
| Candidate ABI/resources | Original 12 argument prefix plus typed uint32 count; 100-byte private frame, 96 used/reserved VGPR, 38 SGPR, 18,560 LDS bytes, zero spills/scratch |
| Full function ISA | Byte coverage passes; floating/conversion/WMMA opcode multiset and eight barriers match native |
| Added static work | 2,729 encoded packets versus 2,641 native; this is overhead to measure, not a speedup |

Both complete expected images are statically embedded in the fixture. Actual
loaded images and launches remain unverified until the GPU gate. No achieved
occupancy, memory bandwidth or hardware-cause conclusion is drawn from metadata.

One initial reader CTest failed with exit 8 because CMake selected a different
local Python without the already-installed NumPy oracle dependency. The failure
and original recipe/logs are retained. Explicitly selecting the existing
`/usr/bin/python3` fixes the environment; all six final tests pass without
dependency installation. Sampled local CPU peak is 93.125 C, below the 98 C guard.

## Remaining qualification

- [x] Reversible implementation, actual numerical compile and C17 boundary.
- [x] CPU/sanitizer mapping, deliberate wrong-map controls and reader refusals.
- [x] Full native/function/image/ABI/resource audit and preserved failure.
- [ ] Fresh bounded GPU plan and live admission against the latest release.
- [ ] 33 full GPU array pairs / 1,056 FP64 witnesses, tails/guards/invalid calls.
- [ ] Same captured graph replayed with three activation and descriptor orders
      at unchanged addresses; exact descriptor multiset and native/group choices.
- [ ] Actual complete loaded images and typed 13th-argument capture.
- [ ] All complete-operator warmup and measured pairs for both distributions,
      including predicate overhead and any regression, retained separately.
- [ ] Original-model C1 PP2048/TG128 corpus-walk qualification of a supported
      benefit; subsequent automatic shared normal admission if qualified.

The graph fixture now restores the original descriptor contents before timing.
These are implemented checks, not executed GPU evidence. MTP optimization stays
paused. This resolves one implementation checkpoint of P03, not the broader
2300 PP / 37 ordinary-AR goal. No new .157 stage, GPU job, lease or reservation
is started by these local checks; no future grant is claimed.

[Bound source/build/test receipt](../../../../../development/validation/qwen-q2-reuse4-preparation-r659-2026-10-31.json).
[R658 actual operator test](Q2-GRID4-COMPONENT-R658.md).
[Current stage attribution](SELECTED-KERNEL-COSTS-R656.md).
