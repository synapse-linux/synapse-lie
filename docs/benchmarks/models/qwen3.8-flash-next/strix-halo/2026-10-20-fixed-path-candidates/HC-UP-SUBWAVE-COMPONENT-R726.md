<!-- SPDX-License-Identifier: MIT -->
# R726: complete HC-up subwave GPU comparison

NUMERICALLY_QUALIFIED_OPERATOR_REGRESSION. Complete operator latency is 33.643192096
to 37.482062153 us/call
(+11.410540490%). Native-first AB
+11.210758150%;candidate-first BA
+11.610412131%;0/12 measured pairs improve.
No gain floor or sample exclusion. This is synthetic operator latency,not
original-model PP/TG or task quality;no default artifact changes.

Original F16 weights10240x320,F32 low320,norm4x2560 and optional injection
remain. Native320blocks versus candidate160blocks,both256threads;the exact
ordered FMA/reduction and full F32 destinations are preserved. Both complete native/candidate
GPU modules, each with normal/witness functions, are captured and compared in
full against their predeclared exact images. No narrower inputs or new quantization.

All263 complete native/candidate output pairs match bit for bit. Independent
FP64 checks cover99840 mixed rows,1480 injection rows and215040 gate rows.
Twenty-three eager/changed-input cases,three actual graph replays,39operand
sets,three graphs/34nodes/238arguments/31edges and1344complete timed output
arrays pass. All16 timing weight banks are distinct. Fixture/reviewer/driver,
all29 artifact hashes,unchanged saved CPU replay
and two external retirement scans pass. The entire292432200-byte raw archive
is retained remotely and locally(compressed215683252bytes).
The preparatory CPU-generated arrays are not substituted for these GPU arrays.

## Every timing sample

Each event spans192complete calls over16distinct matrices;each arm receives
128equal conditioning graph replays. The first two rounds are declared
warmups. All slow samples remain. first=0 is native-first,first=1 candidate-first.
Event totals below are milliseconds per192calls,not per-call latency.

| Round | Warmup | First | Native event ms | Candidate event ms |
|---:|---|---:|---:|---:|
| 0 | True | 0 | 6.46038294 | 7.14596415 |
| 1 | True | 1 | 6.46258307 | 7.16184521 |
| 2 | False | 0 | 6.46386290 | 7.18608284 |
| 3 | False | 1 | 6.46178293 | 7.26319981 |
| 4 | False | 0 | 6.46510220 | 7.21472216 |
| 5 | False | 1 | 6.46074295 | 7.23268223 |
| 6 | False | 0 | 6.47166204 | 7.18160200 |
| 7 | False | 1 | 6.45622301 | 7.18100309 |
| 8 | False | 0 | 6.45774317 | 7.19904280 |
| 9 | False | 1 | 6.45878315 | 7.18416309 |
| 10 | False | 0 | 6.45450306 | 7.16196299 |
| 11 | False | 1 | 6.45554304 | 7.20816183 |
| 12 | False | 0 | 6.45274401 | 7.16812420 |
| 13 | False | 1 | 6.45522213 | 7.17792416 |

[Every sample](HC-UP-SUBWAVE-COMPONENT-R726-SAMPLES.csv). Whole-command sampled CPU/GPU peaks
59.125/46.000C,CPU100C bound;driver7.804s.
These sensors are not event-aligned clocks or proof of a bandwidth/cache cause.
Plan `2df5d1f9242dbfd3203d32688d64e66734124469d6222cbd29bc587e93a96bf6`;strong `ffd679b7024172bd480c032a577fade1ec8dbe826cb7b30e094e042775c18659`;
release `8ded86dd932a19ba063e253f7e684386a46026e7d760e3d42898864584747abb` at2026-11-05T10:34:26.703024+00:00.
Owned identities/groups absent,KFD empty,boot/model metadata and receipt links
verified. Owner-waived leases=[]/ports=[];no waived-lock or port-scan claim.
No build,installation,tuning,model mutation/hash/conversion,foreign cleanup or
future grant. MTP optimization remains paused.

Next:Retain every timing/order and the unchanged native path; re-attribute the selected ordinary-AR critical path before another distinct candidate.

## The retained failure and the compiler correction

R721 and R723 remain numerical failures, not earlier successful timing runs.
R722 compiled only the failure-retention host fixture, with both numerical
objects unchanged. R723 recovered the complete first failing inputs/outputs
and both actual loaded modules: 6706/10240 gates and 200 mixed outputs differ;
injection is exact. An independent explicitly rounded F32 tree reproduces
all10240 native gates; the compiler-flattened twenty-term tree reproduces
all10240 candidate gates. Actual loaded machine code confirms76 FMAs/four
initial multiplies without separate chain adds. The source intended two chains
of12/8terms; fast-math reassociation erased their rounding boundary.

R724's kernel-local pragma alone does not correct the emitted chain and its
static gate fails; no GPU forward runs. R725 adds `-fno-associative-math` to
this private translation unit only. Its compile/link/masked build-info each
exit0, but the original static gate still exits1: it counts only instructions
before the first shuffle and misses interleaved work on other streams. The
frozen R725 failure is retained. Independent post-release analysis follows
register dependencies, with complete function/ELF byte coverage and simultaneous
VOPD reads. Each of four first reduction inputs is now an explicit rounded
add of independent12/8term chains. Both actual old bad functions are refused.
This static check is not numerical qualification; the subsequent full GPU
qualification and unchanged saved-array replay above establish that separately.

The selected native object is imported without recompilation; its complete
image remains `279c540541f81c64d6c8b7a3151fe6040588ac98770510f0ab7be6a50b2c365a`.
No global compiler flag, public model/default, precision or oracle changed.
Local CPU method-test failures (old dummy image extent and an early replay
before collection completed) remain recorded with exit1; neither is a GPU
rerun or a change to the actual numerical reviewer. All actual GPU samples
remain, including every slower candidate sample. No original-model throughput
run is warranted for this regressing operator. NormalR718 remains selected.
