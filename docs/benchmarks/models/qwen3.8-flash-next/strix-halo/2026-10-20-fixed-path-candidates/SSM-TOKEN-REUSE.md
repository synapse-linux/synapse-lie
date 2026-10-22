<!-- SPDX-License-Identifier: MIT -->
# SSM original-Q8 token-tile reuse — R245 preparation

The private candidate is implemented and CPU/static qualification passes.
GPU numerical correctness, complete-operator timing and model admission remain
unverified. Normal R223, ordinary AR and MTP dispatch remain unchanged.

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
grid check: native16x64/256threads, candidate8x64/512threads at2048rows. A
planned selection is not a verified device launch.

- Private C17 binding: `lie_qualify_ssm_token_reuse_binding_plan`.
- HIP enqueue entry: `lie_qualify_ssm_token_reuse`.
- Device variant: `DenseF16SsmTokenReuseKernel`, shared numerical body.
- Current caller: dedicated `ssm_token_reuse` qualifier only.
- Native real-model caller: shared `DenseF16SsmGemmOwned`; unchanged.

The source derives from the existing MIT numerical port, independently pinned
Gufo revision`f783fedb9bea2ec7de941f6da4e02f4a4596b29e`. SPDX and original
notices remain; no additional donor code is imported.

## Executed prerequisite checks and next gate

Three focused CTests pass, covering native reviewer compatibility, five
dispatch/array/FP64 checker groups, stage-reader regression, complete token/
feature transpose ownership, tails and unchanged-output launch refusal. The
binding check also passes ASan/UBSan/LeakSanitizer outside sandbox ptrace.
Local GPU visibility is masked; peak CPU temperature is94.25C.

The private descriptor accepts1024..8192rows, but no GPU envelope is yet
qualified. The next bounded window must check complete projection/convolution
arrays at1024/1025/1055/1056/2047/2048/2049rows, independent FP64 witnesses,
poisoned unwritten regions, guards, changed-input graph replay and invalid
bindings before any timing claim. Timing includes projection plus boundary,
three distinct weight banks, all slow samples and complete timed output checks.
Only a useful qualified result proceeds to shared model selection and the
historical PP2048/TG128 corpus walk. All16families/2300PP/37AR remain open;
MTP optimization stays paused.

[Portable CPU/static qualification](../../../../../development/validation/qwen-ssm-token-reuse-cpu-2026-10-23.json).
