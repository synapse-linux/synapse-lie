<!-- SPDX-License-Identifier: MIT -->
# R803: private four-wave Q2-down source and CPU qualification

**R810 completes GPU numerical/graph/loaded-image/timing qualification:correct,
but2.38%/2.62%slower. Native selection remains.** No speedup,model run,normal
selector or production default change. Original Mini R792 is closed11/19PASS;
MTPoptimization remains paused. [Complete R810 result](Q2-FEATURE64-OPERATOR-R810.md).
Earlier preparation and build-gate observations below are historical.

## R807–R809: actual build, preserved failures and exact extraction proof

R807 configured and passed the strict pre-compilation command guard,then failed
on pre-existing unused-template variable/parameter warnings promoted by the
private diagnostic `-Werror`. R808 retains those warnings with exactly
`-Wno-error=unused-variable` and `-Wno-error=unused-parameter`;all numerical
sources,original native objects,fast-math/finite/order flags stay exact.
Both private HIP compilations and8actual CTests pass,including normal and
ASan/UBSan/LeakSanitizer C17 plans,four complete-reader regressions,composition
and compiler/ABI/original-command refusal controls. R808 subsequently fails
in the host client because CMake de-duplicates two `-include` options.
Its original whole-window exit1 is retained,not relabelled a passing scope.

R809 uses CMake grouped forced-header options,reuses both saved HIP objects
without numerical recompilation,and compiles only2C++20 fixture/wrapper objects
and1C17 plan object. All five actual commands,metadata-only preflight and the
independent static/link/source review pass. The client contains exactly the
imported original native image and the feature64 image;the extraction sentinel
is absent. All1008collected artifacts and two external owned-retirement/KFD/
boot/model-stat/registry scans pass. All three windows are released,with
owner-waived leases=[]/ports=[];no waived-lock or port-scan claim.

| Actual compiler property | Imported native | Unlinked extraction sentinel | BM64 candidate |
| --- | ---: | ---: | ---: |
| Threads / wave32 groups | 256 / 8 | 256 / 8 | 128 / 4 |
| Used VGPR | 96 | 96 | 103 |
| Used SGPR | 38 | 38 | 40 |
| Static LDS bytes | 18560 | 18560 | 12416 |
| Scratch bytes / spills | 0 / 0 | 0 / 0 | 0 / 0 |
| Function bytes | 15056 | 15056 | 15496 |
| Static instruction packets | 2641 | 2641 | 2732 |
| Kernarg bytes / arguments | 96 / 12 | 96 / 12 | 96 / 12 |

The sentinel's complete instruction bytes,descriptor except validated entry
address,and complete normalized metadata are exactly native. Its extra private
template booleans alter only its symbol name. A separate local audit of these
same saved objects additionally permits only LDS bytes,validated relocation
and VGPR allocation to differ in the candidate descriptor. Every rounding,
denormal,IEEE,clamp,WGP,SGPR,scratch and argument control stays exact. All410
unpermitted descriptor-bit mutations and3extent mutations are refused. This
stronger CPU inspection does not overwrite the frozen original review or
pretend the newly strengthened reader ran in the old window.

The original Ninja log has two sequential routed compilations with one identical
executed-command hash. Both are retained;the selected archive member equals the
original build-tree object byte for byte. Its reported file mtime differs from
the log;the command hash is a consistency check,not a cryptographic authenticity
proof. Native full image and function SHA remain exactly the selected control.

Full device arrays/encoded FP64,33cases,changed-input graphs,loaded-image proof
and all complete-operator timing samples remain pending. Do not infer occupancy,
physical traffic or PP/TG from smaller LDS:VGPR and instruction footprint rise,
and source activation requests double. The saved client is ready for a fresh
separately frozen device scope;do not recompile its unchanged numerical objects.
The selected normal R757 model and all four R806 selective Q8 positives remain.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r807-q2-feature64-build/`,
`r808-q2-feature64-build-retry/`,and`r809-q2-feature64-link/analysis.json`.
The first two original failing scopes retain995and1035verified artifacts;
the successful link scope retains1008. Final strong:
`0058924bf602762058fa4b856611e26af8cb0d2233ed820dac2eb74bd7664149`;
release:`61bac5968a915f4b8e686bf3d2627a4e12e9a4dc1948893778e88a8950dee726`.
No model inference or GPU numerical run occurred in these masked scopes.
The exact18lifecycle-helper bodies remain embedded as`HELPER_SOURCE`in each
frozen controller,with their original final whitespace and hash. Raw duplicate
helper files and complete build logs/archives remain local unchanged;they are
not normalized to satisfy Git whitespace checks.

## Current cost and the one changed axis

[R802](SELECTED-PREFILL-SOURCE-R802.md) binds the selected R757 control to a
closed physical256K profile: original Q2-down is 143.682726 ms per chunk2048,
48 calls/chunk, about9.69% of all prefill kernel time. The complete native
2,173,616-byte image occurs exactly once in the current captured control and
matches the retained R629 image SHA. Its known native metadata/ISA remains
96 used VGPR,38 SGPR,18560 LDS bytes,zero scratch; this is not a new runtime
Q2 module capture or occupancy measurement.

The source review found no prior BM64/four-wave Q2-down instance in the retained
Q2 experiment index. Prior token-width BN32,paired-code transport,half-wave
palette,stage-depth,grid4 and reuse4 experiments are different axes; their
negative and mixed results remain. This finding is scoped to that inspected
index and source set,not a claim about every possible implementation.

The private instance partitions the same2560 output features into40 blocks
of64 features/128threads instead of20 blocks of128features/256threads. Each
wave still owns the same logical16feature WMMA tile. BN48,BK2,logicalK640,
physicalK768,original Q2_K bytes and descriptor/token order remain. No new
precision narrowing: original F32 affine reconstruction,F16 operand rounding,
ordered WMMA/F32 accumulations,inverse product and RN-half output remain.
The C17 private plan reuses native shape/binding validation. It preserves the
native misaligned-half fallback and refuses invalid shapes/pointers without
changing the returned plan. The production plan still returns20/256.

Reference file/function: `kernels/hip/qwen_flash/routed.hpp`,
`RoutedQ2HalfStorageKernel<kQ2_K,128,48,2,...>`, launched by the retained
`lie_hip_qwen_routed` entry in `routed.hip` after C17
`lie_qwen_routed_plan_make`. Candidate: composed
`RoutedQ2Feature64Kernel<kQ2_K,64,48,2,...>` through
`tools/qualification/q2-feature64-probe.hip::lie_qualify_q2_feature64`.
Its sole prepared caller is the generated private fixture's `route(true)`;
that caller has not executed. Format differences between arms are none.

## Price the tradeoff before a GPU test

Source budgets below assume a full48-live-token descriptor. Tail descriptors
perform fewer valid activation loads. These are logical requests,not measured
DRAM traffic or an achieved-bandwidth ceiling.

| Source property | Selected native | Private candidate |
| --- | ---: | ---: |
| Feature rows per CTA | 128 | 64 |
| Threads / wave32 groups per CTA | 256 / 8 | 128 / 4 |
| Feature CTAs per descriptor | 20 | 40 |
| Static LDS source bytes per CTA | 18560 | 12416 |
| Prefetch vector slots per thread | 2 | 3 |
| Logical weight-load bytes per descriptor | 1945600 | 1945600 |
| Logical activation-load bytes per descriptor | 1228800 | 2457600 |
| Source stage barriers per CTA | 20 | 20 |

LDS decreases33.1034%,but activation requests double across feature CTAs. The
total of these two source-load budgets rises38.7097%. No synchronization site
is removed. At the source-only R803 checkpoint register allocation and actual instructions
were unknown;the later actual build is recorded above. Occupancy and
complete-operator latency still need device measurement. The hypothesis is smaller workgroup ownership,not fewer
barriers or a guaranteed benefit from less LDS.

## Actual local checks

All eight final commands exit0. Two C17 executables run in normal and
ASan/UBSan/LeakSanitizer modes,with leak detection enabled. Each checks:

- 29 refusal cases plus the null output-plan boundary;
- 51200 parent/private encoded-weight address pairs;
- all122880 logical output owners of a complete48x2560 tile,once each;
- 256 unique code and affine slots,384 activation slots,and padding boundaries;
- unchanged native plan and required zero-padding producer coverage for every
  last live16-token fragment.

Three Python composition methods pass,including nine changed geometry anchors.
The generated numerical body reverses exactly to the canonical body. Only
feature/thread ownership,activation-fetch enumeration and corresponding
store enumeration change. Existing full-array,FP64,guard/immutability,33-case,
three changed-input graph and16-timing fixture logic is reused. Those device
checks are **planned**,not executed results.

The actual generated client compiles as a C++20 x86-64 object against installed
SDK headers retained read-only. The object has zero AMDGPU images and is not
linked or executed. Its graph checks identify the arm first,then require the
full native20xY/block256 or private40xY/block128 plan. The explicit function
pointer guard remains before name inspection. All12 borrowed argument checks
and the native-to-private graph dependency remain.

Final local batch:2.225632s,peak63.625C<98C. Host-only CMake registers three
tests; **CMake/CTest is not run here** because those tools are unavailable
locally. Manual compiler/test commands are retained with actual exit codes.

## Preserved preparation failures

Four CPU preparation failures remain recorded: missing`hip_fp16.h`,the split
SDK tree's quoted relative include,the HIP half macro meeting GCC16 chrono
plus a compressed-line indentation warning,and a text guard check selecting
an inactive weight-panel branch. No failure involved GPU execution.

Three additional installed headers,49369bytes,were read without remote
mutation. The existing43header pins remain exact; one local46-header tree
resolves relative includes. The client uses the native pre-include-chrono
convention. The existing FP64 oracle gains only two newlines: all
non-whitespace bytes,thresholds and output checks remain identical. A separate
earlier positive CPU checkpoint is retained before the final explicit graph
pointer guard;it is not substituted for the final source-bound result.

## Historical remaining gates before R810

Generic-Q8 qualification and this candidate's actual build/ISA/ABI/link gates are now closed,as recorded above.
Full saved GPU arrays/FP64/changed-input graphs and actual loaded-image proof
still require a fresh separately frozen scope.
R804 below completes the independent reader's CPU protocol preparation;
it does not establish positive device evidence or close those GPU gates.
Only then compare complete operator timings in both routing distributions and
orders. No unchanged historical negative is being rerun.

Any later model integration must use the shared C17 ordinary-prefill2048-row
gate;this private fixture entry is not a model selector. AR,MTP and other shapes
retain the native path. A beneficial operator would still need actual shared
bench/server delivery and the matched original corpus-walk PP2048/TG128 curve,
including local losses. The2300PP/37ordinary-AR objective remains open.

Sources: `tools/qualification/q2-feature64-*`,
`tools/qualification/test-q2-feature64-*` and
`tools/qualification/q2_feature64/CMakeLists.txt`.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r803-q2-feature64-preparation/`:
`preparation.json`,`commands.json`,source-composition proofs,SDK pins,actual
CPU logs/thermal records and preserved failed attempts. Generated headers,
SDK bytes,host objects and executables stay local,not versioned product code.

## R804: independent per-arm reader, actual CPU controls only

`tools/qualification/review-q2-feature64.py` retains the complete33-array/
1056encoded-FP64-witness/archive/loaded-image checks and the16timing records
from the existing complete operator reader. It requires the source-owned
native20x657x1/block256 and private40x657x1/block128 geometry separately;
equal total thread counts do not satisfy that contract. All12borrowed arguments,
the one native-to-private graph edge,required stores,finite outputs,guards,
changed-input graph states,loaded image hashes and full storage remain gates.
Only actual complete evidence may return a positive GPU verdict.

The old reader's launch-binding block becomes a shared helper whose default
remains20x657/block256 for both arms. Existing readers still reject the private
geometry. Eight other helper function sources remain exact,including full-array,
FP64,loaded-image,argument and timing verification. An AST check permits only
the legal geometry-block extraction and the new optional geometry argument.
Both existing encoded numerical oracle files remain byte-identical.

Four actual local CPU test programs pass:the private reader's63new refusals
and76inherited controls,plus the palette,fixed-surface and compact-code reader
regressions. The empty-evidence CLI really exits1 and reports GPU/performance
false. These synthetic metadata/image controls are not a numerical GPU run.
The initial Python import failure is preserved:NumPy is not on the default
interpreter path. Existing compatible cached NumPy2.4.6 is used explicitly;
no dependency is installed and no oracle is rewritten to bypass it.

Final controlled batch1.215823s,peak61.875C<98C. Local CMake/CTest remain
unavailable;four Python programs are run directly,not claimed as CTests or
sanitizer execution. No C/C++lifetime or numerical code changes. The already
prepared Q8capsule remains exact in all78entries;all73present source paths
still match,with three capsule-only inputs separately identified. Mini remains
the sole .157scope. No actual HIP build,device arrays,operator timing,model
default or performance change is established by R804.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r804-q2-feature64-review/`:
`check-local.py`,`verify-local.py`,`preparation.json`,`verification.json`,
actual command logs and both the failed/default-import and successful thermal
records. Actual loaded-image/full-array/device qualification remains open.
