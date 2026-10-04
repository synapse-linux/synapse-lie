# Original router rounding and actual prefix witnesses

The native router now preserves the original `_topk_rows` exponential and
division instructions before rounding the selected weights to BF16. Exactly
one of the 179 production/build files changes against the qualified QSA64
runtime: `kernels/cuda/moe.cu`. The other 178 hashes preserve the shared C17
reactive scheduling, state, resource, completion and metrics contracts.
This arithmetic correction adds no inference thread, allocation or host wait.

## Observed frontier

The unchanged original and native run the same first 4096 physical tokens of
the retained 128K prompt, in two 2048-row chunks, with capacity 262144,
int8 KV, one request, device sampling and drafting disabled. Temperature is
zero, top-k 20, top-p 0.95 and seed 1234; native loading uses 16 I/O workers.
Observers copy already computed GPU bytes; their waits are excluded from
performance evidence. They do not modify production numerical functions.

|Diagnostic before correction|Paired fields|Exact fields|Controller exit|
|---|---:|---:|---:|
|Two-chunk attention/HC prefix|920|818|125|
|Selected layer36 DeltaNet|44|28|125|
|Layer35 attention and HC166–168|69|64|125|
|Layer35 MoE and writeback|23|15|125|

The selected DeltaNet's entire first-chunk inputs/intermediates/state match.
Its second-chunk incoming state and convolution history also match, but its
mixed input already differs. Capturing complete HC rows establishes that the
layer35 attention inputs, consumed int8 KV/scales, selected IDs and all 2048
attention outputs match. H and partial sums at HC166 and HC167 match too.
The first differing byte captured in the subsequent H is 18432036, at row900
of the second chunk, physical position2948. This is a selected frontier,
not a proof that every earlier field of the complete forward was observed.

At layer35 MoE, all 2048 inputs, router logits, selected expert IDs, gate/up
activations and expert-slot outputs match. The router weights differ first
at byte39606: row900, slot1, the 9901st zero-based weight. H and inject entering
the MoE writeback match; H and its partial sums afterward differ. Thus the
attention kernel and RMS normalization are not the originating mismatch at
this captured frontier.

## Equal-input arithmetic replay

The unchanged original `_topk_rows` is independently replayed on the saved
actual logits. All 22528 original weights and IDs are reproduced exactly.
Its cached PTX, cubin, TTIR and TTGIR are retained with hashes. The current
function AST equals the retained MIT-derived version; imported original
sources and their licenses remain unchanged.

The native CUDA arithmetic reproduces exactly its previously captured weights,
with one differing weight against the original. Replacing only the division
with the original `div.full.f32` reproduces every original weight. Explicit
reciprocal multiplication also happens to match this input, but is not selected
as the production contract. Using a more accurate exponential instead produces
three mismatches. The port must preserve the original arithmetic choices,
including rounding at BF16 midpoints, rather than substitute a nominally more
accurate formula.

The restored path uses multiplication by the original F32 log2(e) constant,
`ex2.approx.f32`, and `div.full.f32` for both routed normalization and the
sigmoid shared-expert weight. Tie ordering, expert grouping, slot accumulation
and numerical fault guards retain their prior implementation.

## Qualification and limits

Dedicated .158 verifies the complete 849-file original capsule, the qualified
391-file native capsule and the three explicitly transferred correction/test
sources. The isolated persistent build copies that qualified source and checks
that only the MoE CUDA file changes among all 179 production/build hashes.

Debug, Release and ASan/UBSan each pass eight focused CTests, 24 executions.
CUDA builds, the 12 synthetic MoE cases and 24 mixed-mode GPU guard cases pass.
An actual-input replay matches all 22528 weights and selected IDs in each of
six modes: Release, host ASan/UBSan with leak detection, memcheck, initcheck,
racecheck and synccheck. All 13 qualification arms and the controller exit0.
These replays load saved GPU witnesses and perform no CPU model forward.

The model-level 4K recapture passes all 921 observed fields byte for byte,
including final BF16 logits; its build/native-ASan/original arms and controller
exit0. This is the same two-chunk input that exposed 102 differing fields in
the initial 920-field observer. The added final-logit field also matches.
The fresh 128K recapture passes all72 observed fields across12 attention layers:
queries, complete consumed pooled-key prefixes, F32 scores, selected IDs,
counts and sparse flags. All36 native status words are zero. Its three arms
and controller exit0. The preceding24/72-field failure remains preserved.
This closes these measured frontiers; complete execution conversion, broader
model-state/context quality and performance acceptance remain open.
The [execution audit](DGX-EXECUTION-PATH.md) still records the original HC
fusions, multi dispatch, branch/buffer reuse and PLE overlap that must be
preserved before reorganization.

The separate uninstrumented physical131072-token control retains all256 AR
outputs, with drafting disabled and the same capacity/chunk/KV/sampling profile.
Native and unchanged-original arms/controller exit0; both full output witnesses
match. It is one serial paired trial with no warmup, not a stable-gain estimate.

|128K control after router correction|Native|Unchanged original|
|---|---:|---:|
|Prefill, tok/s|1720.745|2342.860|
|Decode, tok/s|25.829|30.978|
|Complete256-output sequence|Equal|Equal|

These values are close to the preceding QSA64 control. Restoring numerical
rounding does not demonstrate a performance or reactive gain; the original
fusion, dispatch and buffer-reuse gaps remain separate work.

Both engines actually select EOS248046 in these prefix diagnostics. Native
generation omits EOS from visible tokens, while the original fixed-output
benchmark retains it. Later observers compare the actual 8-byte native device
sampling result, including status0. The first prefix controller's obsolete
visible-token assertion remains a recorded exit125; its native/original GPU
arms completed with exit0. No failure or tolerance is relabeled as acceptance.

Sources, private builds, compiler caches and raw activations remain persistent
under the owned .158 `dgx-spark` root. SHA-verified JSON/log metadata and command
exit receipts are also saved locally under `evidence/`. The complete raw archive
is also downloaded locally; no activation is discarded. Each completed
controller retains the persistent exclusive lease device66306/inode35395086,
verifies GPU free afterward, and preserves the stopped reference's complete
configuration, image and mounts. No reference restart, foreign process signal,
installation, tuning, HTTP deployment, model alteration or .157 action occurs.

Collection verifies4865 files,12 immutable capsules and278 absent recorded
process identities. Independent postflight checks279, including collector
retirement, and391 corrected source files/five corrected CUDA artifacts.
Archive SHA-256 eaac09fca7617931eb3c49792f84d3323f8274f524dae44c2f6b4b69b5b14be9,
3329164926 bytes, passes local transport verification; every4865 archived member
hash also verifies locally without extraction, covering4272648031 raw bytes.
The initial
collector's missing redundant capsule-path field exits125 and remains preserved;
the corrected collector derives the unambiguous ID from the already verified
source manifest, then collection/postflight exit0. No GPU test is repeated for
this bookkeeping correction.

[MoE counterexample](benchmarks/2026-10-04/dgx-router-rounding/moe-before-fields.json),
[arithmetic alternatives](benchmarks/2026-10-04/dgx-router-rounding/arithmetic-probe-variants.json),
[qualification](benchmarks/2026-10-04/dgx-router-rounding/qualification.json) and
[all921 post-correction fields](benchmarks/2026-10-04/dgx-router-rounding/prefix-after-fields.json),
[all72 post-correction128K fields](benchmarks/2026-10-04/dgx-router-rounding/128k-after-fields.json)
and [all fresh128K timing values](benchmarks/2026-10-04/dgx-router-rounding/128k-times.json)
retain actual exits and source-bound hashes. The local execution audit accepts
`--router`, verifies all815 original and179 current production/build sources,
and keeps full conversion/performance acceptance false.

The fixed entry point `python3 -B tools/dgx-parity-remote.py` reuses the already
approved command prefix for bounded source transfers, known controllers and
owned evidence reads. Parameters travel as JSON data, never interpolated code.
