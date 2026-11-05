<!-- SPDX-License-Identifier: MIT -->
# R736: private Q8 subwave-pair host preparation

This is the earlier host-only checkpoint. [R737](Q8-SUBWAVE-PAIRS-BUILD-R737.md)
subsequently compiles the private HIP object and verifies its actual ISA;
GPU numerical and performance execution remains pending there as well.

Host tests pass. HIP compilation, actual device numerical qualification and
performance tests have not run. This is an implementation/preparation record,
not an accepted kernel or a speed result. Normal R718 remains selected.

The [selected R718/R720 trace analysis](CURRENT-PHASE-COSTS-R727.md) prices
Q8/small-dense decode at18.950197ms/step,50.9527% of the recorded kernel sum.
The targeted cooperative K2560 function accounts for8.849573ms/48calls:
36 calls with M16384 and12 with M13312. These are instrumented diagnostic
costs,not unprofiled model rates or a measured physical bandwidth ceiling.

The single hypothesis is physical-lane ownership: one wave32 owns two output
rows;each half-wave owns one row and each physical lane owns two adjacent
original logical lanes. Original Q8_0 weights,Q8_1 activations,DP4A products,
ten F32 FMA updates and the original reduction operand tree remain represented.
There is no weight mirror,requantization or new precision narrowing. The
intended removal of LDS transport is a source property until actual code-object
inspection. Register pressure,spills,occupancy and speed are unmeasured.

```text
row_in_pair = thread / 16
logical_lane = 2 * (thread % 16) + part
kb = logical_lane / 4 + step * 8
kqs = 2 * (logical_lane % 4)

part = 0 or 1; step = 0..9
physical reduction offsets 8,4,2,1 map to logical offsets 16,8,4,2
final even + odd preserves the original logical-offset-1 addition
```

`q8-subwave-pairs-compose.py` remaps the existing `q8_ahead_body.inc`
reversibly;all canonical source bytes are recoverable. The rounding helper
is extracted exactly from `vector.hip`. `q8_native_math.hpp` supplies the
existing wave reductions. Both of the32 physical lanes'16-lane groups remain
independent. The private C17 binding reuses the existing borrowed-span validator
and additionally requires explicit ordinary-decode semantics. It admits only
the reached singleton Q8 K2560/M16384-or13312 envelope. No model caller selects
this prototype;the actual tested entry is a host enqueue recorder.

## Tests actually executed

| Check | Actual result |
|---|---|
| C17 planner/header compilation and C++20 contract compilation | Exit0,strict warnings enabled |
| C17 coordinate checks | 640 passed |
| Original weight-position ownership | All5120 positions visited exactly once |
| Symbolic reduction graphs | Both rows exactly match;two deliberately wrong graphs rejected |
| Synthetic finite FP32 reduction outputs | 8192 bit-exact comparisons passed |
| Actual shared enqueue body | Both shapes bind exact three pointers,stream,M/2 grid and32 threads |
| Invalid shapes/spans/semantic flags | 42 pre-enqueue refusals;no launch or error query |
| Enqueue failure | Sticky error returned without retry |
| Source composition | Reversible body;all eight changed anchors and changed rounding helper refused |
| ASan,UBSan,LSan | Both exact sanitizer binaries exit0;leak detection stays enabled |

The first sanitizer run stops with LSan's documented ptrace incompatibility
before the C++ test executes. That actual exit-6 is retained. The two identical
compiled binaries then run outside sandbox ptrace without recompilation;both
exit0. This does not turn the original run into a pass. Local thermal telemetry
is retained,with a98C ceiling;no GPU or original model forward is used.

Evidence root:
`evidence/q2-ar-prefill-recovery-20261019/r736-q8-subwave-pairs-preparation/`.
`host-normal/result.json`, `host-sanitized/result.json` and
`host-sanitized-replay/result.json` retain actual commands,source hashes and
exit codes. `run-host-checks.py` reproduces checks into fresh output/build
directories. `replay-sanitized.py` records the exact binary hashes without
disabling LSan. Generated source and its reversible-composition proof are
retained under `composed/`. CPU-only validation is separately recorded in
`docs/development/validation/qwen-q8-subwave-pairs-host-r736-2026-11-05.json`.

## Open gates

- [x] Implement one private physical-lane mapping and reversible source owner.
- [x] Run C17/C++20 contracts,negative controls and sanitizers.
- [ ] Compile HIP for gfx1151 and inspect actual full code object,ABI,resources and instruction widths.
- [ ] Bind the byte-exact selected native control and test complete GPU outputs,FP64 witnesses,guards,changed-input graphs and loaded modules.
- [ ] Measure complete operator timings separately for both reached shapes,retaining both orders and every sample.
- [ ] If the operator qualifies,bind the shared C17 model caller and run the fixed original-model PP2048/TG128 protocol before any default selection.

No GPU window is frozen or admitted by this record. R735 remains the latest
completed model test and release;its negative chunk-attention result is retained.
There is no new tok/s claim,normal selection,model/cache/MTP change or quality
claim. This advances an existing P01/P05 investigation,not a new roadmap phase.
