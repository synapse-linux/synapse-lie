<!-- SPDX-License-Identifier: MIT -->
# R738/R739: actual Q8 GPU failure and exact compiler diagnosis

Subsequent qualification:the corrected source now passes the complete
[R741 GPU test and timing comparison](Q8-SUBWAVE-PAIRS-COMPONENT-R741.md). Both shapes are slower;
privateOFF. The original R739 failure below remains unchanged.

The private kernel has now executed on gfx1151. R739 stops at its first full
output comparison:4320 of16384 output values differ from the exact selected
native control. Zero cases qualify,zero changed-input graphs run and no timing
samples are measured. The strict gate remains unchanged;normalR718 stays selected.

## What actually ran

R738 first links the exact R737 native/private objects into the complete Q8
qualification client,without numerical recompilation. Configure,build,five
actual CTests and frozen independent review exit0. All615 artifact hashes and
two external retirement scans pass. Actual full native/private images and
reached function bytes remain exact inside the linked client.

The new graph adapter validates the actual candidate32-thread geometry before
reusing the original pointer/grid/dependency checker. CPU tests accept four
correct graph views and reject52 defects in both normal and ASan/UBSan/LSan
modes. Reader tests exercise wrong geometry,modules,commands and timing scope.
The old complete-array/encoded-FP64 oracle remains unchanged. CTest review uses
structured JUnit records,avoiding R737's human-summary parser failure.

R739 uses the frozen imported client and one bounded synthetic Q8 scope:
K2560/M16384-and13312,singleton ordinary-AR geometry,original Q8_0 weights and
Q8_1 input,103 planned complete output pairs,76 FP64 witnesses,three changed-
input replays,and two warmup plus12 measured pairs per shape. Both timing arms
would have equal eight-graph conditioning and three distinct weight banks.
The first random M16384 case fails bit parity and stops the scope before
FP64/graph/timing qualification. These planned checks are not reported as passed.

The whole first failed input/output record is saved before the exception.
Both actual loaded image prefixes pass the post-main HSA capture even on
failure;the original nonzero status remains1. The complete images are
`c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e`
(native) and
`71a2fd835c2b297a34c50f98ef21c40ecdbad491098aa51a1f01acdf3189e6f6`
(private). Three executable-memory objects are observed;only the two required
roles are qualified,not a full runtime census. Both output guards remain intact.

## Cause proven on every saved output row

The intended final reduction has this operation tree:

```text
low  = even_local + even_peer
high = odd_local  + odd_peer
out  = low + high
```

The compiled candidate instead emits:

```text
low = even_local + even_peer
tmp = low + odd_peer
out = tmp + odd_local
```

The three scalar additions are visible at candidate ISA offsets0x1D58,
0x1D64 and0x1D74. Fast-math reassociation crosses the two unfinished partial
reductions;the source-level coordinate/tree proof alone did not prevent it.

Strict C17 CPU replay consumes the entire hash-bound saved synthetic record,
decodes the original scales/codes,uses320 ordered `fmaf` operations per row,
and evaluates both exact addition trees. It reproduces all16384 native output
rows with the intended tree and all16384 candidate output rows with the emitted
tree. All4320 mismatches are explained;maximum observed distance is1024 ULP
near cancellation. Normal and ASan/UBSan/LSan replays agree exactly. This is
synthetic-fixture diagnosis,not CPU model inference or a relaxed quality bound.

The input archive SHA256 is
`640c18c42f47b066eab8df57c4da28e14b86254a4b46ffb7472b21778f23c26a`;
47155798 bytes are retained locally/remotely outside Git. All25 strong-artifact
hashes are now checked:24 locally collected metadata/images and this full raw
record. No original model payload is accessed or modified.

## Source correction and remaining qualification

The private composer now applies the existing native `Q8Materialize` rounding
boundary separately to `low` and `high`,before their final addition. It
preserves original Q8 bytes,DP4A,F32 products,FMA order and the intended native
butterfly. No algorithm or precision is changed. Source composition and its
negative-anchor controls pass with the two boundaries explicitly asserted.
This corrected source has not yet been HIP-compiled or GPU-retested;the old
failed R737 image is not reused as evidence for the correction.

- [x] R738 actual host qualifier link and five CTests;exact imported modules.
- [x] R739 actual first GPU output test;preserve its failure and entire record.
- [x] Reproduce both emitted/native results on all16384 rows;sanitizers pass.
- [x] Correct the private source's final-partial rounding boundaries.
- [ ] Compile and inspect the corrected numerical object and relink the qualifier.
- [ ] Repeat full GPU numerical/FP64/guard/graph/image qualification under a fresh plan.
- [ ] Measure all per-shape AB/BA operator samples after correctness passes.
- [ ] Original-model PP2048/TG128 gate before any normal admission.

## Closure

R739 plan SHA256
`f55bc4a5939537fee10e04c56e7b78909f5478e5e06bf4256c1eafe2252870ba`.
Workload/driver exit1,no observation timeout. Strong closure
`43386a48d1b572fbfa5a4fedff6e0ddc5f8f768c05ef48325007688b201e7496`;
release `97d5051e298e2c92fad079a9b469a26e4b9b0c06b95bfe28dd5274c9303fcad5`.
Two external scans verify owned PID/start/groups absent,KFD empty,unchanged
boot/model metadata and exact receipt/registry links. Owner-waived leases=[]/
ports=[];no waived-lock or port-scan claim. No future grant. Release observations
precede CPU diagnosis and do not establish a later live admission.

Evidence roots are `evidence/q2-ar-prefill-recovery-20261019/` plus
`r738-q8-subwave-pairs-qualifier/` and `r739-q8-subwave-pairs-component/`.
`failure-replay-result.json` records the complete diagnosis and actual commands.
The earlier local method test's leftover attention-mask setup fails before any
SSH/GPU admission;its source/error remain and the Q8-specific test passes.
R737's original failed reviewer remains failed. R735 remains the latest
completed model throughput comparison;MTP optimization stays paused and the
broader2300PP/37ordinary-AR target remains open.
