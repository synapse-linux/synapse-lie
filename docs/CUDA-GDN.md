# CUDA DeltaNet and recurrent state

The additive [original tree/replay path](DGX-GDN-TREE.md) imports the complete
v0.6.1 numerical body with its own C17 ABI1 and prior accepted-row in-place
folding. Its154 private original/native GPU cases match complete output/state
bytes; guard/capture/replay and all four CUDA sanitizer controls pass. It remains
model-unselected, with owner/prefill/front/back integration still open. Its state
semantics differ from the older candidate-bank primitive described below;
the older tolerance-based synthetic campaign does not qualify the new path.

The [selected complete-model decode observations](DGX-DECODE-FRONTIER.md) now
compare committed input frontiers across the native immediate commit and
v0.6.1 delayed accepted-row fold. Observed first/second linear-layer states
are exact at the first two decode steps. Later the second layer's incoming
state differs while current projection/K/V/decay/beta remain exact; its cause
requires earlier-round isolation. These read-only diagnostic changes preserve
the production ABI/state/guard/completion contracts and every runtime source.
Synthetic operator tolerances do not replace complete-model full-ID parity.

The optional `lie_cuda_gdn` library composes one sequence's DeltaNet operations
through a C17 API. It is a selected numerical port, not a Qwen model executor.
The subsequent [original-weight branch](CUDA-GDN-BLOCK.md) now binds and
composes its input/output projections. [HC operators](CUDA-HC.md) are now available
with synthetic qualification; original-weight integration, the complete model
graph, MTP sampling and shared-owner completion remain separate work.

## Execution and numerical contract

`include/lie/cuda_gdn.h` declares ABI 1. The owner prepares a device descriptor
once, then supplies a non-default stream and explicit bounded device spans.
`lie_cuda_gdn_layout` reports exact required extents without initializing CUDA;
`validate` checks ABI, dimensions, epsilon, prepared fields, alignment, overflow,
capacities and pairwise non-overlap before any enqueue. Unused spans must be zero.
Supported head counts are 16 key / 48 value or 8 / 24, with 128 channels per
head and four convolution taps. Projection rows are BF16 `qkv | z | b | a`;
convolution state is BF16 `[3,C]`, recurrent state F32 `[nv,128,128]`.

- Decode fuses convolution, activation, Q/K normalization, gating, recurrence,
  readout and gated RMS normalization. It saves K/V/decay/beta for prefix replay.
- Prefill submits front → recurrence → back. Front uses a direct single-sequence
  convolution window, avoiding a borrowed GPU table of raw state pointers.
  Value-row tiles are 128 when value heads cover the prepared SM count and 64
  otherwise, following the pinned reference policy.
- Replay consumes the original states and a prefix of **decode** scratch. It
  reconstructs the accepted recurrent state. Every mode also writes the last
  three accepted convolution inputs into a separate candidate buffer. Zero-row
  replay copies both original states, representing acceptance of no draft rows.

Decode and prefill intentionally retain different accumulation orders, as does
upstream. Both are compiled with `--fmad=false`; the prefill recurrence retains
its explicit `__fmaf_rn` operations. Equality between prefill and decode is not
promised. Chunk partition invariance is checked within each mode. Decode replay
must not consume prefill scratch. The caller is responsible for scratch/state
identity and accepted-prefix association; the low-level span API cannot prove it.

The C17 composition allocates no storage, waits for no GPU event and creates no
thread. It stops on the first submission error. The initial states are immutable;
the candidate state and convolution history become publishable only after device
completion and caller numerical/fault checks. Nonfinite-value detection is not
implemented by this primitive. A partially submitted or cancelled invocation
still pins every span and stream until retirement. CUDA Graphs also retain fixed
pointer/shape lifetimes. No completed-call executor capability is added here.

## Verification scope

The native synthetic campaign covers both head configurations, decode and
prefill, at 1, 2, 7, 33 and 65 rows: **20 cases**. It includes both prefill tile
branches on GB10, crossing the 32-step internal prefill tile, and nonzero initial
state/convolution history. These are synthetic projections and parameters;
no original model weights or token generation are part of this campaign.

An independent scalar GPU specification implements the front directly and
checks its saved K/V/decay/beta exactly (also Q in prefill). It then computes the
recurrence with serial FP64 dot products, rather than either production FP32
layout. The final state must satisfy `abs(error) <= 2e-6 + 2e-5*abs(reference)`;
the BF16-normalized output uses `5e-4 + 0.025*abs(reference)` to allow different
rounding around BF16 boundaries. These are **test tolerances**, not proven
roundoff bounds or model-quality scores. Raw results report error/tolerance
ratios. The independent oracle runs only on the GPU; there is no CPU forward.

Separate exact checks cover every output/scratch buffer and final state across
uneven chunks, convolution-tail indexing, initial-state immutability and repeated
CUDA Graph replay. Decode prefix reconstruction covers zero, one, half and all
rows. It checks both recurrent and convolution state against direct prefix
execution. This supplies a rollback primitive; it does not establish MTP output
quality, full-session rollback or complete prefix-cache compatibility.

The first native build failure (CUDA 13 graph-instantiation API in the test) is
preserved. The corrected source also removes an unused upstream BF16-Q/K helper
and corrects the inline copyright to the full retained contributors' notice.
No production recurrence arithmetic changed between those capsules. A premature
CPU configure admission was refused by the held local lease before child launch;
that result is retained separately from executed checks.

See the [verification receipt](benchmarks/2026-10-02/dgx-gdn/verification.json)
for actual exits, sanitizer results, capsule/binary hashes and postflight.
Debug and ASan/UBSan CTest pass 10/10 locally and on ARM64; memcheck reports
zero errors and racecheck zero hazards/warnings. Maximum state/output ratios
are 0.001546 / 0.4645. Postflight at 10:53:50 UTC verifies all 27 recorded owned
identities absent and the lease free; all 60 collected files verify by hash.
GPU/platform peaks are 51/64.3 C. Minimum sampled MemAvailable in racecheck
was 937652224 bytes, so the 2048 MiB admission estimate must not be reused as
a sizing guarantee for larger instrumented tests. Reference TensorFold remained
loaded; this is not a clean performance campaign.
The subsequent [branch campaign](CUDA-GDN-BLOCK.md) extends qualification to
original parameters and both projections. A complete first layer and model
quality/performance remain separate gates.

## Complete original prefill restoration

The selected [prefill candidate](DGX-GDN-PREFILL.md) now restores the entire
v0.6.1 body, including original register prefetch/shared alignment. Source checks
pass and a fresh complete native build/private GPU qualification is active.
Existing ABI/launch/ownership and IO/decode sources remain unchanged. This
replacement has no completed new GPU/model/performance acceptance yet.

## Provenance

The selected IO/decode numerical kernels derive from official TensorFold v0.3.6.3,
commit `191188075bca56a7c71074a79375eb4c1cb22e1c`: family `gdn.cu`, `gdn_io.cu`
and the preceding shared prefill source. The current prefill candidate instead
uses complete v0.6.1 `gdn_prefill.cu`, pin17c73e189f5e6a5304cda7ea37f086f9c49b4788,
retaining its Apache-2.0 license and the first-party MIT wrappers;
[current prefill provenance](../third_party/tensorfold-gdn-prefill-v061-audit.json).
ATen launchers are replaced by private raw-pointer
CUDA launchers behind first-party C17 contracts/composition. The prefill port
selects float Q/K, the type emitted by this model's front. Generic tree scheduling
and tensor-parallel transport are not imported. Original SHA-256 identities,
derivation scope and the full MIT notice are in `third_party/tensorfold-audit.json`
and `third_party/TensorFold-LICENSE`. PyTorch, Triton and TensorFold serving are
not linked into this library. Tests and convolution-tail ownership are first-party.
