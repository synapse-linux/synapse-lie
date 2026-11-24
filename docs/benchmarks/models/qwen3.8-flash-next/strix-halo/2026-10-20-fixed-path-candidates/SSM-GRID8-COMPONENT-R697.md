<!-- SPDX-License-Identifier: MIT -->
# R696–R697: current SSM group8 complete-operator test

The subsequent [R701 model comparison](SSM-GROUP8-MODEL8K-R701.md) completes
the separate through8K model gate after preserving/correcting the failed R699
attempt. Its context/order limits and full-context qualification remain explicit.
The operator measurements below are unchanged.

The group8 traversal passes complete GPU numerics and lowers mean operator
latency by 0.364879%. Both order means improve; 5/6 measured pairs
improve. The losing pair remains. Retain the candidate for the shared-model
gate; normal R654 is unchanged. This is not a model PP/TG or quality result.

| Complete original-Q8 projection + convolution boundary | Group4 parent | Group8 candidate |
|---|---:|---:|
| GPU ms/call | 4.608376456 | 4.591561478 |
| Latency change | reference | -0.364879% |

AB/BA latency changes: -0.568273% / -0.160411%.
Three distinct weight banks, 24 equal conditioning calls per arm/round,
three complete operators per event, two warmup pairs and six measured pairs.

| Round | Status | First | Group4 ms/call | Group8 ms/call | Change |
|---:|---|---|---:|---:|---:|
| 0 | warmup | group4 | 4.420850133 | 4.404077200 | -0.379405% |
| 1 | warmup | group8 | 4.581966067 | 4.570766433 | -0.244429% |
| 2 | measured | group4 | 4.611751867 | 4.588872600 | -0.496108% |
| 3 | measured | group8 | 4.612218533 | 4.588392567 | -0.516584% |
| 4 | measured | group4 | 4.618058533 | 4.597312300 | -0.449241% |
| 5 | measured | group8 | 4.583299333 | 4.597672767 | +0.313605% |
| 6 | measured | group4 | 4.631711333 | 4.596565567 | -0.758807% |
| 7 | measured | group8 | 4.593219133 | 4.580553067 | -0.275756% |

## One changed axis

R695 measures the current selected loop at 150.716 us/wave and the epilogue at
19.577 us/wave. These are not additive whole-operator percentages. Static
analysis of the selected body finds 16 independent F32 accumulator ranges and
at least 15 intervening WMMA instructions before a repeated update. A source
rewrite merely interleaving those accumulators is not a demonstrated mechanism.

R696 changes only feature-group ownership from four to eight over the same
16x64 block grid: 1024 exact unique coordinates, 960 changed block owners.
The first 16 blocks cover four feature by four token tiles in the parent,
versus eight feature by two token tiles in the candidate. The unique source
footprints of that group change from 2785280/2621440 to 5570560/1310720 bytes
for Q8 weights/F16 inputs. Total logical operand requests remain unchanged.
These footprints do not measure cache residency or physical DRAM traffic.

One fail-closed reversible composer uses the canonical numerical body.
Both bodies retain Q8 buffer mode2, LDS colouring, ordered K16/F32 arithmetic,
convolution/history/tails, 160-byte/12-argument ABI and both CTA barrier sites.
All 28 native functions and full metadata remain exact. Both selected functions
have 211 used VGPR, 48 KiB LDS, zero scratch/spills, 64 static WMMA and 3551
static instruction packets. No new quantization or precision narrowing occurs.
Historical R140's older group4 and R693's negative LDS lookahead remain scoped
evidence; neither is relabelled as this current-parent coordinate comparison.

## Actual tests and limits

All 22 complete array pairs, 44 independent FP64 witnesses, three changed-input
graphs, 48 timed full-output comparisons, guards, required stores and 25 invalid
bindings pass. Ten pairs exercise the private 2048-row path; six other row-count
cases retain the native fallback. The actual 29-function loaded image, graph
functions, 152 arguments and dependencies pass. All 32 artifacts hash-verify;
31 metadata artifacts are local and full arrays are retained/replayed remotely.
The saved CPU replay exactly matches the frozen independent review.

Five CPU/sanitizer/mapping/entry CTests, three composition checks, 17 qualifier
CTests, 60 method and 20 fresh-state controls pass. The first local test run
preserves the LSan-under-ptrace failure; the same sanitizer checks pass outside
that sandbox with leak detection enabled. An initial local method preparation
omitted the copied review entry; its exit1 remains, corrected before freeze.

Timing W/X/conv/history/QKV/out payload residues modulo256 are
[0,32,64,64,64,64] in both arms. Actual SSM model origins are unobserved. No cache,
occupancy or stall cause is proven. The component gain is retained without a
gain floor, but a shared-core original-model test remains required before
normal admission. There is no fitted context selector or AR/MTP change.

Retain the small positive group8 component result and its one losing pair. Connect the exact qualified object through the shared C17 SSM bench/server submit owner, then measure original-Q2 C1 AR PP2048/chunk2048/TG128 corpus-walk ABBA through8K before normal admission. No arbitrary gain floor, model-speed claim from operator timings, fitted context cutoff or unchanged lookahead retry. Keep normal R654 selected and MTP paused.

## Closure

Plan `5862e3170fe43a6dbd59a21c4fcf8714a9aa38cfabf207d723a7ac8daf467b33`.
Strong `4c89ec489f45cc619f3ebc3c1d804019aa42b534fa89581c71a4ac6f37641392`.
Release `2c299dbe9f5f389522a7caaa836e78b45ba438ae32eb698b15236b8fcda62480` at `2026-10-31T22:59:11.246701+00:00`.

Fixture, independent review, driver, collector and saved replay exit0. Two
external scans verify owned PID/start/groups absent, KFD empty, unchanged boot/
modelstat and exact registry receipt links. Scans precede CPU replay; no later
scan is claimed. CPU/GPU sampled peaks are 72.250/63.000 C,
CPU bound100 C. Owner-waived leases=[]/ports=[]; no waived lock/port action,
owned job, waiter, reservation, remote cleanup or future grant remains.

[Every sample](SSM-GRID8-COMPONENT-R697-SAMPLES.csv).
[Current stage diagnostic](SSM-CURRENT-STAGES-R695.md).
