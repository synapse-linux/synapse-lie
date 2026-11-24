<!-- SPDX-License-Identifier: MIT -->
# HC Q8 normalized-view register delivery: complete component result

R352 qualifies the R350/R351 private producer against the selected native
normalized-view producer. Both precede the same production down/SiLU and
up/mixer. The only numerical source change keeps normalized even streams in
existing F32 registers and odd streams in half the previous LDS row. Original
arithmetic, reduction order, F16 publication and all three barriers remain.
Both arms use the same C17 validation and HIP producer launch path.

The complete-chain mean falls **3.239573 to 3.186439 ms**, a **1.640142%
latency reduction** (1.667491% reciprocal throughput increase). Five of six
measured pairs improve; the slower pair and nearly tied pair remain. Retain
the candidate for a model comparison. This is not model PP/TG or admission
of a new normal default.

| Round | Warmup | First arm | Native four-chain ms | Private four-chain ms |
| ---: | --- | --- | ---: | ---: |
| 0 | yes | native | 12.9440660 | 12.2928829 |
| 1 | yes | private | 12.7193117 | 12.3192024 |
| 2 | no | native | 13.0023441 | 12.4212799 |
| 3 | no | private | 13.0944223 | 12.6199741 |
| 4 | no | native | 12.8973665 | 13.4272137 |
| 5 | no | private | 12.9225473 | 12.3771811 |
| 6 | no | native | 12.7684011 | 12.5643959 |
| 7 | no | private | 13.0646629 | 13.0644932 |

Two predeclared warm pairs are separate from six measured pairs. Each timing
arm contains four complete eager chains, with GPU events spanning host launch
gaps as well as kernels. Their mean is divided by four. No isolated producer
time, per-kernel delta closure or model saving is inferred from this scope.
Repeated synthetic banks also differ from original-model allocation/cache
history. [All raw timing fields](HC-Q8-REGISTER-EVEN-TIMINGS.csv).

## Numerical and execution evidence

One bounded synthetic GPU command covers rows96/97/127/128/257/1024/2047/2048/
2049, tails and true shared-half/in-place-injection aliases. It retains120
complete **GPU output pairs**, including scales, residuals, the whole shared
half arena, down outputs and final packed Q8. Another15pairs are explicitly
**CPU normalized-row reconstructions** from each arm's saved GPU state. They
are not135GPU-produced pairs. All135pairs compare bit-exactly, with
2,483,784,768paired bytes checked. The independent reviewer also checks462900
F32 proof samples and960FP64 scale/ordered-dot summaries. Bounds on independent
FP64 sanity checks never relax the separate exact native/candidate comparison.

Three captured graphs and five changed-input replays bind18actual nodes,
15dependency edges and186raw pointer/scalar values to frozen functions and
borrowed spans. Both omitted F32 buffers remain poisoned. Each timed output
is compared against its complete retained reference:64GPU comparisons plus
eight separately labelled CPU reconstructions. Inputs remain immutable.

All five linked numerical images bind statically. Complete actual HSA storage
matches the three executed image roles: producer(native plus private),
unchanged mixer and unchanged down. Four graph entry functions bind exactly.
No numerical object was recompiled for this GPU window. The previous C17/
ASan-UBSan-LSan and rejecting-reader controls remain in the
[qualifier preparation](HC-Q8-REGISTER-EVEN-PREPARATION.md).
[Complete array hashes and origin labels](HC-Q8-REGISTER-EVEN-ARRAY-HASHES.csv).

## Collection and closure

The GPU command, frozen remote review, driver and independent external checker
all exit0. All35collected/pinned artifact hashes verify. The1,315,157,722-byte
raw gzip arrives in one bounded resumable pass, full SHA256
`b71e479f7de603d9369380073c10d28bad7e465de15affe004ce1508f6727b79`.
Read-only GPU-masked CPU replay reruns the entire unchanged frozen reviewer,
including arrays, FP64, graph ABI/dependencies and loaded images, and reproduces
the saved review exactly. It takes27.428s and peaks95C under its98C guard.
Transport is separate from GPU performance; no inference command is rerun.

External retirement verifies two empty owned PID/start/group scans, empty KFD,
unchanged boot/original-model metadata/source storage,
empty encoded-weight cache inventory and the exact released registry tail.
Standing `leases=[]` / `owner-waived-five-fds` apply. No acquired, held, released
or reacquired lock claim, remote build, installation, model payload read/hash/
conversion, host tuning, foreign cleanup or future grant. No owned GPU job
remains. The R334bench/server/captured binaries and protected historical1570
bench are rehashed unchanged.

Reporting correction: the frozen synthetic scope assigns `ports=[]`, and its
external receipt contains `ports_free={}`. The earlier8000/19880availability
statement was unsupported and is withdrawn; it was not a port check. No frozen
artifact, reviewer or numerical/timing result is changed by this correction.

Plan `5ed2a165d0ea175565af9bdc72dc44375aa5a879f36f6c6296377ba03f1abdc3`.
Strong `3912281d107ce02618381e5ae20c823e7e6e20b300609ca2c45daacce349fb78`.
Release `a1c1bf7317ff5c8bd96977e8f3777a061f0c6f0dc1260efb0b61c2644cc03225`.

## Remaining gate in this instance

R353now prepares the private shared selector, and
[R354](HC-Q8-REGISTER-EVEN-MODEL8K.md) verifies actual launch/whole images and the
canonical PP2048/TG128 walk: PP+0.408..0.674%,8/8adjacent pairs positive.
All small negative ordinary-AR guards remain. Balanced guard diagnosis,
supported-context qualification and normal delivery stay open. Decode/MTP
remain native; P05, current-build active-cache256K and task quality are not closed.

[Structured complete result and sampled resources](../../../../../development/validation/qwen-hc-q8-register-even-component-2026-10-25.json).
Local evidence: `evidence/q2-ar-prefill-recovery-20261019/r352-hc-q8-register-even-component/`.
