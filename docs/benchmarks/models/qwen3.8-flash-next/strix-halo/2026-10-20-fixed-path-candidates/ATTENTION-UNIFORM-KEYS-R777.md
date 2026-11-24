<!-- SPDX-License-Identifier: MIT -->
# R777: actual GPU test of wave-uniform attention key metadata

The candidate passes complete exact numerical, FP64, graph, loaded-image,
saved-array CPU replay and retirement checks. Performance is mixed. The128K
saved-real mask improves0.567565% in both order strata;the identical mask at
that depth regresses0.593717%. Retain the small positives and every negative
for a shared-core original-model gate. Normal R757 stays selected;MTP stays
paused. This report measures complete operators in milliseconds,not model t/s.

| Context | Mask | Selected parent ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8192 | retained-actual-ordinal0 | 10.315411 | 10.302162 | -0.128445% | +0.158427% | -0.415897% | 3/4 |
| 8192 | identical | 6.002438 | 6.020289 | +0.297384% | +0.336757% | +0.258217% | 2/4 |
| 32768 | retained-actual-ordinal0 | 14.071920 | 14.094709 | +0.161946% | +0.059290% | +0.264999% | 0/4 |
| 32768 | identical | 6.017747 | 6.046697 | +0.481077% | +0.579914% | +0.382000% | 0/4 |
| 131072 | retained-actual-ordinal0 | 17.236424 | 17.138596 | -0.567565% | -0.721259% | -0.413779% | 4/4 |
| 131072 | identical | 6.231672 | 6.268670 | +0.593717% | +1.042405% | +0.145329% | 1/4 |
| 262144 | retained-actual-ordinal0 | 16.622801 | 16.574332 | -0.291585% | +0.185279% | -0.765956% | 3/4 |
| 262144 | identical | 6.450716 | 6.432496 | -0.282441% | -0.316490% | -0.248316% | 2/4 |

Negative latency change means faster. Each cell is one complete2048-row
attention operation:mask compaction,K/V,QK,softmax,PV and output. Four declared
warmups precede two ABBA blocks. All96event/completed-wall samples remain in
[the CSV](ATTENTION-UNIFORM-KEYS-R777-SAMPLES.csv). No pooling across different
masks or depths,dropped slow sample,fitted cutoff or arbitrary gain floor.
The saved real masks are historical R428ordinal0 operands,not a new current
model mask histogram. Transfers,allocation,oracle and archive are outside the
operator event. These milliseconds do not establish original-model PP/TG.

## Single hypothesis and actual current control

The current R759 selected-candidate profile attributes171.435248ms per2048
chunk (11.235668%,nine calls/chunk) to tagged attention. This prior instrumented
attribution ranks the family;it is not this fixture's timing or a causal gain.
The checkpoint Q2 label does not describe this kernel's F32 query/gate,F16 KV,
F32 score/online state and WMMA output arithmetic.

The existing gather returns the same four key IDs,count and visibility flags
for every lane. The private candidate explicitly transfers those integer values
to wave-uniform scalar state using readfirstlane after each full-wave gather.
Both calls occur before conditional key loads,with every32-lane wave active.
The same shared-list barriers and immutable mask loan establish uniformity.
No lane-dependent data is broadcast,no block barrier is removed,and no list,
mask scan,K/V request,query geometry or floating-point expression changes.
This is not R728's compile-time2048/0 specialization. The candidate still takes
runtime n_tokens and first_query_group in the full ten-argument ABI. Its private
C17 qualification plan admits full2048 chunks;small/tail/last-only calls keep the
original parent. No production caller/default is changed.

The imported parent object is exactly R718 tagged attention,still present
byte-for-byte in the selected R757 bench (`be91e9f83c160e31e5843291d05f4ad7ea3fcde8ab53377a212656adfb424ada`).
Its complete image `a24d01f5a6e3815c4daf35c9a6f866a434172dd327382aef368c768d9411ee66`
is independently found exactly once in that normal executable.

| Byte-complete static property | Parent late / early | Candidate late / early |
|---|---:|---:|
| Instruction packets |6429 /6429|6441 /6440|
| Used VGPR |215 /219|210 /210|
| Used SGPR |46 /46|47 /47|
| readfirstlane packets |17 /17|29 /29|
| WMMA packets |14 /14|14 /14|
| Block barriers |7 /7|7 /7|
| LDS bytes |29744 /29744|29744 /29744|
| Scratch / spilled registers |0 /0|0 /0|

Logical operand bytes are unchanged. The extra scalar-transfer instructions and
lower used VGPR are charged facts,not proof of achieved occupancy,stalls or
physical bandwidth. No causal resource explanation is established.

## Tests actually executed

- R774actual C17/C++20 entry recording:120calls per normal/sanitized mode,
  12private and108fallback calls;27malformed views refused. Normal and
  ASan/UBSan/LSan pass,including the real C17 borrowed owner and sticky errors.
  Reversible-source controls reject eight changed sources. Fixture composition
  preserves every array and mathematical oracle AST;only graph identity checks
  change. No CPU model forward is used.
- R775fails HIP compile because the generated header needs the qualifier header
  include directory. Preserve actual failure,617verified artifacts and verified
  retirement. No GPU kernel or CTest ran in that failed build.
- R776corrects only the CMake include path. One numerical HIP translation unit,
  **10/10actual CTests**,full native/private early/late ABI and byte-complete
  function audit,normal/sanitized linked images and739hashes/retirement pass.
- R777GPU workload,frozen reviewer,driver and collector exit0. **29full output
  pairs/176615424values** compare bit-for-bit,including signed zero. Nine changed
  graph replays bind actual functions,grids,blocks and all ten arguments.
  Input immutability,guards,replay,last-group ownership and232bad-view refusals
  pass. Original FP64 witnesses remain;the six added full-chunk graph cases use
  rows0/1024/2047. Independent Python recomputes C++ witnesses within1e-11,
  preserving the1e-3absolute/relative bound. This is not original-F32 fidelity
  or task-quality qualification.
- All37artifact hashes,exact saved full-array CPU replay and two external
  retirement scans pass.36metadata/image files are collected locally;raw full
  arrays remain hash-bound on .157,outside Git.

CPU controls include61extended-log defects,16loaded-image envelope defects,
normal/sanitized legacy/tagged reader controls,source/entry and frozen transport
checks. They are separate from the actual GPU test above. Local NumPy is absent;
the planning script extracts only pure case/extent helpers by AST,does not claim
local numerical-reader execution,and uses the installed remote NumPy for both
actual complete numerical reviews. No dependency was installed.

## Decision, provenance and closure

Keep the mixed candidate for the original-model test,not as a selected default.
A context-dependent result cannot justify a cutoff fitted to these eight cells.
The existing shared C17 ordinary-prefill boundary is the next integration path;
bench and server must reach the same owner. Decode and MTP are outside this delta.
The latest model rates remain R758,normalR757 selected;2300PP/37ordinary-AR is open.

The composer adapts LIE's shared tagged attention body with Gufo MIT ancestry
pinned at`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. Preserve
`third_party/gufo-NOTICE`/`gufo-LICENSE`;source and helper tests retain MIT markers.
No sibling DS4 source,model,service or qualified evidence is changed.

Frozen plan`6b158c5d4de0c4e861fda9c73195d096848f9b1b7a174989cc12d1496c7cc931`. Strong`31e62e13844ee465bb3155ee1ccfe90b330002a8d09f31874d49102ace4889b7`;release`85bfa8560270f04d48e976f7b5b034f29f84f2bcea0be5cb036379946bd08bee` at`2026-11-06T00:44:51.395762+00:00`.
Two external scans verify owned PID/start/groups absent,KFDempty,boot/model
metadata and registry/receipt links exact. CPU100C,bounded900scommand/2400swindow.
Owner-waived leases=[]/ports=[];no waived operation claimed. Scans precede saved
CPU replay;no later live scan implied. No owned GPUjob,installation,tuning,
foreign cleanup,deployment or future grant remains.
