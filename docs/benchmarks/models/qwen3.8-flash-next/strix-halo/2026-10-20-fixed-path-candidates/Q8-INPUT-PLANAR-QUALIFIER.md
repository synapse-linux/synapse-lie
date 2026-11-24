<!-- SPDX-License-Identifier: MIT -->
# Current Q8 input planar qualifier — R365

The R364 private instance now has a linked synthetic qualifier and independent
saved-evidence reader. **No GPU test, numerical qualification, timing result,
model integration or default promotion has occurred.** Normal R361 stays.

The control is the actual current64-thread/two-wave Q8 input, not the older
32-thread scalar path. The candidate changes only original Q8 weight loads.
Both original shapes are reached by the model: M16384/K2560 and M13312/K2560.
The linked vector image is exactly R364's audited image, preserving all96
native entries plus one private function. The other numerical image is the
byte-identical packing image from the actual selected product. Post-main HSA
capture checks these two whole images; both consumer arms reside together in
the vector image, while the second image role is the original pack.

## Qualification protocol built, not yet executed on GPU

- Five packing cases include1/255/256/257/65536 blocks and all16-bit scale
  patterns, with original and mirrored guards. The GPU pack remains the
  existing bit-copy function, including NaNs, signed zero and subnormals.
- Ten full-output numerical cases span both shapes, extrema, sparse values,
  subnormals and zero scales; three graph replays change the actual activations.
- Six distinct three-bank timing references bring encoded cases to19.
  The retained archive contains108 records/103 complete output pairs and76
  independently decoded FP64 witnesses; all full code/scale mirrors are saved.
- Actual diagnostic **and timing** graphs require exact functions, all49
  explicit pointer arguments,14 kernel nodes and nine dependencies. Both
  consumers have64 threads, so thread count cannot identify the selected arm.
- Each shape rotates three distinct source/mirror matrices in96-call graph
  arms, two declared warmup and12 measured pairs. Packing has17 separately
  measured observations, outside both steady-state timers. Every timing round
  saves all three complete destinations in both arms:168 timed-array checks.
- Eight GPU enqueue refusals must leave the poisoned output untouched. No
  model inference or per-token packing is part of this scope.

## CPU method evidence

Five focused CTests pass. The two binding and two graph tests cover normal
and ASan/UBSan/LSan builds. Each graph test accepts four valid arm/shape nodes
and rejects1014 argument, extent, alignment, alias, geometry and shape defects.
Each original binding test retains92refusals/1280word owners/65536CPUscale
patterns. The independent reader passes a complete108-record **CPU synthetic**
constant-operand archive and rejects242 faults, including equal-but-wrong
outputs, pack bits/guards, every graph pointer slot, wrong symbols and timing
graphs, invalid headers, missing closure, bad timing and wrong loaded images.
The exact/full-array and FP64 helper ASTs equal the retained independent oracle.
These method tests do not establish GPU correctness or performance.

All work is GPU-masked/nice10/j2. Initial missing HSA link, CTest's alternate
Python without NumPy, a15MiB cap on the21.64MB synthetic archive,
and two image-selector/output-directory failures are retained with actual
errors. The final method uses installed system Python/NumPy, without install;
numerical checks were not relaxed. Final CPU method peak75.75C.

Next freeze one bounded synthetic window with fresh live identity/ownership,
resource and model-stat gates, saved arrays, unchanged independent replay and
strong/release/external closure. A useful result alone can justify the later
2,038,824,960-byte model mirrors and actual shared ordinary-AR caller gate.
Broader P01/P05 and2300PP/37AR remain open. MTP stays paused.
[Qualifier record](../../../../../development/validation/qwen-q8-input-planar-qualifier-2026-10-25.json).
