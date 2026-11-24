<!-- SPDX-License-Identifier: MIT -->
# SSM original-Q8 token-tile reuse — R245/R246

The candidate is numerically exact but increases complete projection plus
convolution latency9.9836%, with0of6favorable pairs. It stays private and
unselected. Normal R223, ordinary AR and MTP dispatch remain unchanged.

|Complete synthetic operator|Mean ms/call|
|---|---:|
|Native BM256/BN128/BK2|4.809343011|
|Token-reuse BM256/BN256/BK2|5.289488422|

These are matched fixed-operand GPU times, not model PP/TG. Halving logical
weight-load payload did not improve this implementation; the result does not
establish a physical bandwidth ceiling or reject all weight reuse.

## All timing pairs

Each event includes three distinct44.56MBweight banks and separate output
destinations, in the same captured-graph route. Full outputs from all48timed
calls match the retained references before reuse. Checks and archiving are
outside both timing arms. No sample is excluded.

|Round|First arm|Warmup|Native3calls ms|Candidate3calls ms|
|---:|---|---|---:|---:|
|0|native|yes|14.3023520|15.7879620|
|1|candidate|yes|14.6016665|15.8210011|
|2|native|no|14.1395950|15.9983969|
|3|candidate|no|14.6143045|15.5075674|
|4|native|no|14.1915140|16.0718765|
|5|candidate|no|14.5378265|15.6829243|
|6|native|no|14.2169542|16.2902622|
|7|candidate|no|14.8679800|15.6597643|

Two declared warmup pairs are separate from six measured pairs. Per-call
latency uses their18calls per arm. Whole fixture process time9.556s includes
allocation, initialization, output transfer/checking and archiving; it is not
GPU operator latency. No cause-specific counter or phase-resolved clock
measurement assigns the loss to LDS, residency or compiler scheduling.

## Measured target and one hypothesis

The selected normal2K profile in the [stage ledger](SELECTED-STAGE-LEDGER.md)
spends154.209ms in the largest exact dense F16-compute projection. Its weights
are original Q8_0, not uncompressed F16: M16384/K2560, N2048, four-tap SSM
convolution on10240channels. Numerical inputs and outputs retain their types.

Widen the output token tile, retaining the original K64 stage, per-output K16
WMMA accumulation order, original decoded values and original convolution.
Do not change weight files, introduce a mirror or requantize activations.

|Source work at2048tokens|Native|Private candidate|
|---|---:|---:|
|BM/BN/BK|256/128/2|256/256/2|
|WM/WN; threads|8/1;256|8/2;512|
|CTAs|1024|512|
|F32 accumulators/thread|128|128|
|Original unique Q8 weight bytes|44564480|44564480|
|Original unique F16 input bytes|10485760|10485760|
|Repeated logical weight-load payload|713031680|356515840|
|Repeated logical input-load payload|671088640|671088640|
|Static LDS bytes|49152|65536|
|VGPR|220|221|
|Private scratch bytes; spills|0;0|0;0|

The logical load reduction is25.758%of combined weight/input payload, not
measured DRAM transactions or a speed prediction. More waves and64KiBLDS may
reduce residency. No hardware bandwidth ceiling or achieved occupancy is
assumed. The prior same-output wave16 and BM512/BN128/BK1 negatives retain
their scope; this design doubles tokens per weight tile without halving BK.

## Ownership and compiled selection

Each wave retains the native two feature fragments and eight token fragments.
The original32-token/32-feature convolution transpose, raw QKV boundary rows,
last-three-row history, Z stores and common boundary kernel remain. Two
complete-wave cohorts reuse eight disjoint scratch slices, separated by one
CTA retirement barrier. There is no barrier inside an inactive-wave predicate.

The first compiled image had56private bytes/thread and21reported VGPR spills.
It is retained without a GPU claim. A compiler scheduling anchor after each
token fragment, emitting no GPU synchronization instruction, removes that
scratch. The initial fixture link failure from a missing current-parent C17 HC
plan dependency is also retained. Neither failure is hidden as a passing run.

All23normal device bodies and11normal host entries match the selected archive
byte for byte. The actual qualifier binds all24provider bodies, including the
new candidate. It uses the same full-array/FP64/graph harness, with a new exact
grid check: native16x64/256threads, candidate8x64/512threads at2048rows.
R246 verifies the actual four-node captured graph, two distinct projection
functions and three changed-input continuations. No normal model selector or
model launch is claimed.

- Private C17 binding: `lie_qualify_ssm_token_reuse_binding_plan`.
- HIP enqueue entry: `lie_qualify_ssm_token_reuse`.
- Device variant: `DenseF16SsmTokenReuseKernel`, shared numerical body.
- Current caller: dedicated `ssm_token_reuse` qualifier only.
- Native real-model caller: shared `DenseF16SsmGemmOwned`; unchanged.

The source derives from the existing MIT numerical port, independently pinned
Gufo revision`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. SPDX and original
notices remain; no additional donor code is imported.

## Executed numerical qualification and closure

Three focused CTests pass, covering native reviewer compatibility, five
dispatch/array/FP64 checker groups, stage-reader regression, complete token/
feature transpose ownership, tails and unchanged-output launch refusal. The
binding check also passes ASan/UBSan/LeakSanitizer outside sandbox ptrace.
Local GPU visibility is masked; peak CPU temperature is94.25C.

R246 passes11cases and22complete projection/convolution array pairs,
44independent FP64 witnesses,22one-bit corruption controls,19invalid bindings
and three changed-input graph continuations. Required finite writes, poisoned
unwritten interiors, guards, tail/history/Z stores and unchanged inputs pass.
The private descriptor accepts1024..8192rows; the executed GPU envelope is
1024/1025/1055/1056/2047/2048/2049only, not every descriptor value.

All21artifact hashes verify:20local metadata/executable artifacts and the
1,462,789,143-byte raw gzip retained remotely. Independent GPU-masked CPU
replay rechecks all2,400,316,160compared bytes per arm and exactly matches the
frozen reviewer. The raw arrays are not claimed collected locally. Workload,
review, launcher and external verifier exit0. GPU-window CPU/GPU peaks are
79.375/50C, below100C. The replay has a separate bounded CPU/thermal guard.

Plan`0ad869757fb1b5be9decec2511025409935f02ed5bea29ab70829a4f0fa92741`;
strong`32a146c783fa97cde21fdbbf43168f12621d85c4b4db4b6c718645df22b1bec7`;
release`a0f8429237543ef1f0c5cd8a5b207c8c48206abb34d83408cdd4dc099e6884f2`.
Two external scans find owned PID/start/groups absent, KFD empty, original
model/boot unchanged and exact registry receipts matching. Ports are outside
scope. Standing original-five-FD/GLM-off waivers apply without a held/released-
lock claim. No inference/modelhash/modelchange, remote build/install/tuning,
foreign cleanup or future grant occurs. No owned GPU workload remains.

The candidate's normal admission is resolved negatively; no losing path is
wired into the shared model. Broader P01 operand/fragment specialization and
all16families/2300PP/37AR objectives remain open. The next useful design must
address delivery/resource costs rather than infer speed from wider tiles.
MTP optimization stays paused.

[Portable CPU/static qualification](../../../../../development/validation/qwen-ssm-token-reuse-cpu-2026-10-23.json).
[Full GPU result, all samples, artifact hashes and scope](../../../../../development/validation/qwen-ssm-token-reuse-2026-10-23.json).
