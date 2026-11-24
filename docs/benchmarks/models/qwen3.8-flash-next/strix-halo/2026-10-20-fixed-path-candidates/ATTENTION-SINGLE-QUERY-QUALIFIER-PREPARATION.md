<!-- SPDX-License-Identifier: MIT -->
# Single-query attention component qualifier — R430 preparation

The complete private GPU fixture and independent reader are implemented and
compiled. Two CPU CTests, including ASan/UBSan/LSan host checks, pass. No GPU
fixture, candidate numerical gate, operator timing or original-model throughput
has run in this block. R420/R421 remain selected, MTP optimization remains paused
and2300PP/37ordinary-AR remain open.

## Bound implementation

`tools/qualification/attention-query-group-gpu.cpp` links the exact retained
R420 attention object and the private R429 one-query object. Its normal binary
contains exactly the two expected images, byte-identical to their parents:

- Native: `ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528`.
- Private: `d9c8c60f1adf7715e5a608e2972fced802b8a1d21131d1bc8cc071bacd2075fc`.

The existing C17 span/geometry owner is unchanged. New code is qualification
infrastructure, not a normal selector or a second numerical implementation.
The CPU oracle evaluates only synthetic attention components, never a model
forward. Normal products, model storage, precision and decode/MTP are unchanged.

## Implemented device scope, not yet executed

The23 records cover12 independent numerical cases, three changed-input graph
records and eight timed cases. Shapes exercise1/3/4/5/7/17/2048 rows, early/late
V policy, partial/final groups, optional gate, both KV heads, sparse/identical/
dense/zero-value masks and fully empty attention rows. The513/514-selection
boundary discriminates compact-list and full-word storage; dense masks exercise
both native and candidate full-word paths.

Every record retains complete parent/candidate outputs, native-final-group
tails, full before/after masks, explicit FP64 witness rows and output guards.
The fixture checks every input byte and its guards, deterministic own replay,
all excluded final-group rows and eight malformed-descriptor refusals. Graph
inspection validates the actual function, all ten arguments, geometry and zero
dependencies; the same captured graphs replay three changed inputs. Loaded
native/candidate storage images are captured without a dummy launch/preload.
The run-level reviewer must still bind these artifacts to a real bounded run.

At8K/32K/128K/256K, one timed case uses the complete2048-row actual mask from
R428 call ordinal0; another deliberately uses identical query masks. These are
synthetic Q/K/V component measurements with real-mask inputs, not original-model
inference. The four files total67,174,400bytes and match the exact retained R428
record hashes. No model payload was read or copied.

Numerical class is **tolerance**, declared before GPU execution:

```
abs(candidate - parent) <= 0.0005 + 0.0005 * abs(parent)
abs(parent - FP64)      <= 0.0010 + 0.0010 * abs(FP64)
abs(candidate - FP64)   <= 0.0010 + 0.0010 * abs(FP64)
```

All non-timed rows use the full FP64 component formula; timed cases additionally
use first/middle/final-row witnesses and full parent/candidate comparisons.
Python independently reconstructs all declared operands, visibility, softmax
and outputs and checks the saved C++ FP64 formula. Errors are reported by native
and candidate packed-row modulo16 and output dimension modulo16. This component
tolerance does not establish original-F32 fidelity or model/task quality.

Only after numerical checks does each timed case run four warmups and two ABBA
blocks, twelve samples total. Both device-event and completed wall times are
retained, including slow samples. Each kernel includes its entire compaction,
K/V and output work; fixture transfers/oracles are outside that operator scope.
Timed outputs must match their own full initial outputs exactly. No timing or
speed result exists yet, and no context cutoff follows static work counts.

## Executed CPU/static evidence

- Two focused CTests pass, normal and host ASan/UBSan/LSan.
- Each mode checks nine CPU-generated complete records and47 rejecting controls,
  including both arms producing the same wrong answer, NaN/Inf, empty-row
  corruption, row/head swaps, guard/tail damage and malformed timing/graph logs.
- Each mode also runs the actual C++ FP64/input/archive implementation in an
  explicitly CPU-only mode. All five full records match the independent Python
  oracle. That mode cannot supply the23-record production GPU archive or log.
- Masked build-info and exact compiled-image extraction pass. The initial CTest
  exit8 selected a different installed Python without NumPy; the retained
  failure is corrected by pinning the existing interpreter, without installation.
- Nice10/two-job builds and tests stay below the98C local cap. Read-only remote
  prerequisites find an existing NumPy interpreter, sufficient RAM and storage;
  this is neither a device-ownership check nor GPU admission.

## Remaining

1. Complete the run-level image/hash/exit reviewer and freeze one bounded GPU
   scope against the latest actual release, R428. Recheck live ownership,
   registry/boot/model-stat/RAM/storage/thermal gates; waived locks stay waived.
2. Execute the23 GPU records,96 timing samples, complete archive review and
   owned strong closure/release/external checks, then replay unchanged artifacts
   locally. Numerical failures stop the fixture before later timings.
3. Publish full numerical errors and paired complete-operator samples, retaining
   regressions and identical-mask costs. No inferred physical-bandwidth ceiling.
4. Qualify actual model behavior and matched PP2048/chunk2048/TG128 corpus walks
   before any normal phase/context selection. Current measured rates remain.

[Preparation receipt](../../../../../development/validation/qwen-attention-single-query-qualifier-preparation-2026-10-27.json).
Evidence:
`evidence/q2-ar-prefill-recovery-20261019/r430-attention-single-query-qualifier-preparation`.
