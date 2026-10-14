<!-- SPDX-License-Identifier: MIT -->
# Original sampling components: recorded Spark SDK scope

Later standalone small/backup sort and ordered top-k/gather libraries are
outside the R5 compiled capsule below. Their source/HOST controls pass; new
CUDA and coherent future provider/consumer compilation remain deferred until
functional integration completes. [Current addition](CUDA-TOPK-ORDER.md).

The recorded .158 ARM64/SM121 R5 build compiles original typed/F32
reductions, F32/F64 top-k with medium sorted results, and draft packet production.
Four CUDA and21 C17 objects produce14 component archives. This is compilation
and artifact preservation; no GPU arithmetic/model forward or whole-engine
benchmark link ran. Main producer selection remains incomplete.

## Numerical source and compiler bindings

All33 recorded reduction and35 top-k original definition hashes remain
unchanged. The sum wrapper now has an explicit void return and namespace-scope
submission callback, satisfying nvcc extended-lambda parent/type restrictions
without changing the original sum lambda. No event/worker/wait is introduced.
Original std::array/constexpr bodies require relaxed-constexpr compiler support.
The top-k sort facade supplies U32 stride constants, matching original IndexType
deduction. C17 geometry, public layouts and numerical algorithm bodies are
unchanged from their recorded HOST checkpoints.

The pinned image uses nvcc13.3.73 and GCC13.3.0; CUDA targets SM121, C17 controls
use original deterministic flags, and affected numerical targets retain
`--fmad=false`. Reduction targets add extended-lambda/relaxed-constexpr;
top-k adds relaxed-constexpr. Six actual ptxas warnings preserve the original
512-thread/four-CTA launch bound: its minimum blocks per SM is ignored on this
target. These warnings are recorded, not removed by changing the algorithm.
Installed-vendor/codegen/performance equivalence still requires device checks.

## Actual runs and isolation

Five separate fresh source/build directories were admitted through the same
original nonblocking lease66306/35395086, cold/fan/firmware-margin and current
host/process/memory/client observations. The first four builds exit2 on deduced
sum return type, constexpr support, local callback type and sort stride type.
Their actual sources/logs/partial objects remain. R5 exits0 with319 recorded
build artifacts and source capsule f4d93a4d6b5884f3 (377 source files). Source
parent c308b6f1 plus the exact preserved numerical wrapper/flag delta identifies
this build; later documentation is outside the production source capsule.

Each owned container requested no GPU devices, set CUDA_VISIBLE_DEVICES empty
and ran compiler commands only, using the existing image, read-only source and
private persistent writable build/evidence paths. No model
download/hash/conversion, original-reference restart, install, tuning or foreign
signal occurred. Independent collection proves each supervisor and recorded
child retired, own container removed, original lease unchanged/free, GPU clients
absent and stopped reference/configuration preserved. R5 closure is observed at
2026-10-06T23:21:33.961406Z. This grants no future admission.
[Source-bound SDK receipt](benchmarks/2026-10-07/sampling-sdk/verification.json).

## Remaining acceptance

The standalone C17 numerical checker now compiles and links against all14
read-only, hash-verified R5 archives without recompiling CUDA. Its source is
`tools/cuda-sampling-check.c`; fixture I/O, admission allocation and draining
belong to this qualification executable, not the engine. Both invalid-CLI
commands return2 before CUDA admission. The paired original Torch driver,
`tools/cuda-sampling-qualify.py`, prepares88 equal-byte checks over six families,
including six guarded-output cases. These GPU cases have **not run**. The
device-free checker SDK arm exits0; independent closure at
2026-10-06T23:38:11.237649Z observes the supervisor and every recorded child
absent, own container removed, original lease unchanged/free and no GPU clients.
[Checker source/binary/closure receipt](benchmarks/2026-10-07/sampling-checker/verification.json).

Owner sequencing relayed by the main thread defers GPU/evaluation campaigns
until the remaining functional implementation is complete. The planned numeric
window was not admitted or launched. This checker adds no algorithm, State,
model or performance acceptance and changes no production numerical body/ABI.

Original pinned-generation flags describe source extraction only; the separate
SDK receipt now proves component compilation. HOST12/sanitizer12 and geometry
comparisons retain their prior source scopes. No additional HOST repetitions
are needed for these numerical wrapper/flag-only changes.

Next functional work is main producer/request integration, including original
sort/gather/copy, mass/shares/readbacks/fallback. New standalone small/large sort
source is HOST-qualified only and absent from R5. [Exact source scope](CUDA-SORT.md).
After functional implementation, coherent whole-engine provider/consumer SDK
rebuilding and equal-input original/native GPU operator checks, including CUB
queries/BF16/NaN/tie/signed-zero/overflow, remain mandatory. Copy-index/single-engine,
warm/cut/prefix/pressure and State/logit/token/stochastic/mixed/long/fault gates
remain. Bench is AR; complete algorithm and matched repeated performance
acceptance have not been achieved.
