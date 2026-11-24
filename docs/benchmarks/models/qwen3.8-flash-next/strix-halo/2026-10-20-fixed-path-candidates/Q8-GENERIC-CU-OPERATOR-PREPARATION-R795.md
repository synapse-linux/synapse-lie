<!-- SPDX-License-Identifier: MIT -->
# R795: generic-Q8 CU operator client, source and CPU preparation

## R806 actual GPU result: complete parity, mixed performance

The frozen R806 GPU client,independent remote CPU review and driver all exit0.
All90numerical/reference pairs,204408FP64rows and594complete output records pass
(including504timed output pairs).21graphs,54nodes,33edges and27changed-input
replays pass. Actual HSA loader storage contains the exact native and CU images;
this is runtime custody,not a source/host-binary inference. A separate complete
CPU replay of the collected arrays,transcript and module review is identical.
The C17 reader depends only on libz/libm/libc;no GPU call occurs in that replay.

The two initial rounds per cell remain recorded as warmup. All12measured pairs
and both first-arm strata remain per cell,plus complete output comparisons.
Negative latency delta is faster. These are one encoded-Q8 consumer's device
microseconds,not quantization/model PP/TG or physical memory-bandwidth figures.

| M | K | Route | Native us | CU us | Latency delta % | Faster pairs / 12 |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 2560 | 6144 | eager | 76.102464 | 76.919322 | +1.073366 | 2 |
| 2560 | 6144 | graph | 76.360721 | 79.555292 | +4.183526 | 0 |
| 2560 | 640 | eager | 5.563781 | 5.563017 | -0.013729 | 7 |
| 2560 | 640 | graph | 6.647541 | 6.636148 | -0.171377 | 9 |
| 2560 | 2560 | eager | 11.102285 | 11.130203 | +0.251466 | 0 |
| 2560 | 2560 | graph | 12.352740 | 12.367950 | +0.123123 | 3 |
| 10240 | 2560 | eager | 122.457015 | 123.732536 | +1.041607 | 0 |
| 10240 | 2560 | graph | 123.805797 | 124.904272 | +0.887257 | 0 |
| 512 | 2560 | eager | 4.008681 | 4.010903 | +0.055435 | 4 |
| 512 | 2560 | graph | 5.189245 | 5.145180 | -0.849162 | 11 |
| 128 | 2560 | eager | 3.156101 | 3.154122 | -0.062683 | 9 |
| 128 | 2560 | graph | 4.238572 | 4.235446 | -0.073748 | 8 |

CU mode is **not selected globally**:the large cells regress. Four cells improve
in both order strata and are retained without any minimum-gain-size veto:
M2560/K640 graph,M512/K2560 graph,and M128/K2560 eager+graph. Some gains are
smaller than the native sample spread;the CSV retains min/max,CV,paired medians
and both order results. No cherry-picked round or equal-shape averaging is used
to predict a model gain. Graph-only admission needs an explicit existing capture
context in the shared C17 dense selector;that availability remains unverified.
No per-operation HIP status query is added to spend more than the saved time.
NormalR757 and model defaults remain unchanged;selective model qualification is
pending. The prepared Q2 feature64 prefill work remains the next larger priced
family target,without dropping these Q8 follow-ups.

All29collected artifact hashes,full array archive and two external retirement
scans pass;boot/model metadata and exact registry/receipt links agree. CPU/GPU
peaks57/49C are observed under CPU100C. Strong SHA
`67137ed484bb18b36c5daad10a7f22559f4ecd611b892b0af31836cff653cb3a`;
release SHA`df0bc024dac97b2258db0c9a999f629207fe53a0b1f0ebbadf65aaec2f84d1da`.
No build,model inference,payload hash/conversion,installation,tuning,foreign
cleanup,normal-artifact promotion or future grant occurs in this scope.

Evidence:`r806-q8-generic-cu-operator/{analysis,verification,local-full-array-replay}.json`,
`timing-cells.csv`,`timing-rounds.csv`and original collected review/transcript/
strong/release. Raw compressed synthetic arrays and actual loaded images remain
local evidence outside Git. Checklist:device/operator gates are closed;shared
runtime/model qualification and any promotion remain open.

## Earlier preparation records


## R806 runtime method, prepared after the real R805 build

The saved R805 client and independent C17 array reader are now bound to one
bounded operator method. No kernel/control/reference is rebuilt. The workload
uses nine shapes,five original packed-input patterns,90numerical/reference
pairs with204408FP64rows,21graphs/27changed-input replays,and594complete array
records including504timed pairs. The six reached shapes retain both eager and
graph cells,14alternating AB/BA rounds each,two marked warmup rounds and all
168timing records. Encoded-input production and model PP/TG remain outside this
consumer timing;it is not a physical-bandwidth measurement.

The saved wrapper captures the actually loaded native/CU code images after
execution. The independent reviewer requires these exact images,successful
client exit,complete original transcript and the full C17 array/reference
check. Empty,partial or failing evidence cannot pass. Any first-failing arrays
remain preserved;the selected normal model path stays unchanged.

Local controls actually pass:59scope/transport/preflight refusals,
16loaded-image envelope refusals,positive bounded stage and real owned-child
exit7preservation. All19owned lifecycle helpers/main flow match the retained
R777 method;only staged inventory/scope/preflight identities differ. No local
HIP preflight or GPU workload is claimed. The new standalone reviewer uses no
NumPy or installed dependency. Thermal peaks51.5C<98C. Evidence:
`r806-q8-generic-cu-operator/{preparation-verification,method-checks,loaded-reader-controls}.json`.
Fresh freeze/live admission and actual device qualification remain pending.


Current update: [R805 actual build and independent review](Q8-GENERIC-CU-BUILD-METHOD-R801.md)
now pass:two private HIP objects,16CTests,exact native/WGP/CU instruction/resource
invariants,linked native/CU images and243verified artifacts. Actual GPU arrays,
graphs,loaded-image custody and matched operator timings remain open. Earlier
preparation observations below retain their original scope.


The private R786 compiler-mode hypothesis now has a complete fixed-operand
operator client source. It uses the selected original vector object as its
control, calls the original C17 native planner and enqueues the private CU
entry through the same eight-device-argument contract. Neither object is
compiled by the component link project. Native object SHA256 is required:
`a008486bb96e6d2bd78c23a0544632bab937ee44abc78d83fb80687e5ca399fa`.
Its original archive and exact vector member are re-hashed; actual `llvm-nm` verifies
the native first-party planner dependencies. No new kernel/normal-model
selection, numerical body, stored format or arithmetic is introduced here.

The old synthetic operand producer is extracted into shared C17
`q8-encoded-fixture.h`, used by both CPU checks and the GPU client. Its original
payload reverses exactly to committed R793 source, hash
`9f80f61a6ff8d45d9b202cb126432b93961244dbe7e11498c6f38564b911e291`.
New bounded graph/bank mutations change only active input codes/scales;
weights, auxiliary sums and padding remain independently checked. Rejected
variants perform no writes. This is test-data reuse, not a second numerical
kernel or original-weight CPU forward.

## Intended device coverage, not executed GPU evidence

| Fixture group | Array pairs | FP64 output rows |
| --- | ---: | ---: |
| Nine shapes, five original packed patterns | 45 | 92955 |
| Three changed-input replays per numerical graph | 27 | 55773 |
| Three rotating banks for each of six reached shapes | 18 | 55680 |
| Total numerical/reference pairs | 90 | 204408 |

All logical outputs and both output guards are compared bitwise to the native
control; every logical row also passes the separate encoded FP64 witness.
Read-only operands include full guards/padding. Full first-failing output arrays are
written before rejecting the case. A one-bit output mutation must be refused.
No successful zero-case/empty comparison is possible.

The source captures21graphs: nine two-node numerical graphs and12three-bank
timing graphs. It checks/records54kernel nodes and33dependency edges, including
actual names, pointers, eight argument values, geometry, dynamic LDS and each
expected bank binding. Only27changed-input replays are counted in that named
field; timing graph launches are additional work, not included in that count.

After numerical gates, each of six reached shapes has eager and graph cells,
14alternating AB/BA rounds with the first two labelled warmup. Each arm has
24conditioning calls and96measured calls per round across three banks. All168
timing rows and504timed complete output pairs are retained. Together with90
numerical/reference pairs, the gzip archive must contain594records. This is
consumer/operator timing over fixed encoded inputs, not quantizer, model PP/TG,
physical bandwidth or a hardware ceiling. No timing is measured yet.

The client requires a loaded-image custody directory before device calls.
The existing HSA wrapper must bind native/candidate loaded images; a missing
expected image fails the process. Kernel source, compilation mode/flags,
actual emitted symbol, ABI/resources, full arrays, graph execution and the
independent archive review remain required gates before any speed claim.

## Actually executed source/CPU checks

- Nine actual local commands pass strict C17/C++20 checks plus normal and
  ASan/UBSan/LSan runs of both encoded-reference and changed-operand fixtures.
  Per mode:45base fixtures/92955rows/243counted defects/27producer refusals,
  plus27graph-input and18rotating-bank fixtures/111453rows/27variant refusals.
- Every tested graph mutation changes the expected output; banks are distinct,
  weights stay exact, and unused Q8_1 sums/padding are preserved. These are
  host fixture properties, not real device graph results.
- Read-only SDK capture retains43exact headers,2088565bytes, from the existing
  `.157` SDK. They are local evidence inputs, not a dependency installation.
  No remote compile, GPU API, model read or GPU client is started.
- Two actual local GCC16.2.1 C++20 syntax checks pass against those exact
  headers: the operator client and loaded-image wrapper. This is host type
  checking, not HIP device compilation, linking, CMake/CTest or execution.
- The first type check fails on a hidden POSIX `close` and two misleading
  loop-indentation warnings. Its source/log/exit1remain; corrected/final
  checks pass. Maximum retained local CPU peak82.25C<98C, GPU visibility masked.

## Remaining acceptance gates

- [x] Exact retained native object and source/data provenance.
- [x] Real C17 planners, full-row reference and adversarial fixture checks.
- [x] Complete operator-client source and host SDK type checks.
- [x] Independent bounded archive/graph/timing reviewer and its mutants:
  [R796 source/CPU acceptance](Q8-GENERIC-CU-INDEPENDENT-REVIEW-R796.md).
- [x] Exact retained native compiler/flag custody:
  [R797 original object and Ninja log](Q8-NATIVE-COMPILE-CUSTODY-R797.md).
  Actual candidate command generation and device build remain below.
- [x] Actual HIP candidate compile, complete image/ABI/ISA and component link (R805).
- [x] Actual GPU arrays, guards, changed graphs, loaded images and timings (R806).
- [ ] If beneficial, shared-core selection and fixed-protocol model qualification.

Original Mini R792 remains the sole `.157` workload. No new scope is frozen,
admitted or reserved by this preparation. Current R757 performance reference
remains; MTP optimization paused and the overall PP/ordinary-AR goal open.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r795-q8-generic-cu-operator-preparation/`.
