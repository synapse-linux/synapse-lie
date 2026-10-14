# Native HC arithmetic matching the original path

The first original-weight HC prefill now matches all11 retained original GPU
fields bit for bit. The native build and12 focused GPU arms pass on dedicated
.158, including memcheck/initcheck/racecheck. This closes the first HC
arithmetic difference; full48-layer logits/output parity and matched native
performance remain open.

## What changed

The previous native PSS tree summed256 elements in a balanced descending pair
order. The original compiled TensorFold layout instead gives each lane four
adjacent elements, accumulates them sequentially, reduces32 lanes and combines
two warps. Group32 activation sums likewise perform adjacent-four accumulation
before an eight-lane reduction. The new CUDA implementation preserves that
order, including the first square followed by three FP32 FMA additions.
PSS uses64 CUDA threads and two shared warp totals. The normalized, activation
and mixed group sums share one bounded CUDA helper in standalone/fused HC.

After this change, all2560 PSS values match, but two of655360 normalized BF16
values still differ. The retained original compiler artifacts show separate
`div.full.f32`, epsilon addition, `sqrt.approx.ftz.f32` and a second
`div.full.f32`. CUDA's ordinary `sqrtf`/division path has a different precision
contract. The native standalone and fused normalization now use those explicit
instructions, with no change to weights, dimensions, epsilon or rounding
criteria. Both historical v0.3.6.3 and imported v0.6.1 norm artifacts show this
same instruction sequence.

No host callback, allocation, synchronization or thread is added to inference.
The C17 stage/stream/guard contracts remain unchanged. Fewer CUDA block threads
do not mean fewer CPU inference workers; the shared reactive scheduler and
completion ownership remain outside these numerical helpers. No reactive
speedup or complete-model performance result is claimed here.

## Exact original-weight capture

The C17 capture client stages the original first HC weights and the retained
64-row GPU embedding input, then executes only native CUDA HC. Model files are
read-only. Expected values come from the original GPU capture at MIT source
pin191188075bca56a7c71074a79375eb4c1cb22e1c; they are hash-verified before use.
The original capture controller completed successfully. Its preceding native
observer's injected PLE-count failure remains explicit reference history.
There is no CPU model forward, complete new v0.6.1 inference run or measured
request timing in this component capture.

| Field | Elements | Previous native exact | Reduction-only exact | Final exact |
|---|---:|---:|---:|---:|
|Input H|655360|655360|655360|655360|
|PSS|2560|1760|2560|2560|
|Normalized|655360|655358|655358|655360|
|Norm group sums|20480|20453|20478|20480|
|Down projection|20736|20732|20732|20736|
|Activation|20480|20476|20476|20480|
|Activation group sums|640|617|636|640|
|Injection|256|256|256|256|
|Up projection|655360|654882|654882|655360|
|Mixed|163840|163820|163820|163840|
|Mix group sums|5120|5094|5102|5120|

The unchanged input is an invariance check; the other fields are computed GPU
outputs. [Every capture and comparison](benchmarks/2026-10-04/dgx-hc-order/summary.json).

## Operator and lifetime checks

Six writeback geometries cover1/7/33/129/257/2048 rows, model/small/wide
dimensions and six branch/partial variants each. Independent scalar GPU order
and FP64 error-envelope oracles pass. Exact in-place output, graph replay,
immutable input and clear/blocked guards remain required, including borrowed
uninitialized input behind a blocked guard. Full HC decode1 and prefill33 pass
fused/decomposed equality, chunk/graph replay and the same nonlinear BF16
criterion. Three compute-sanitizer arms pass with error-exitcode99 configured.

The FP64 sum envelope reflects the new arithmetic depth:9 rounding levels for
PSS and6 for a group32 sum, versus8/5 in the preceding balanced tree. This is
the forward-error bound of the stated order, not a looser original-ID or
capture comparison. Capture/PSS equality remains bit-exact; the nonlinear
BF16 criterion is unchanged. The existing shared C17 lifetime/flow fixtures
were qualified separately in [the reactive checkpoint](TENSORFOLD-REACTIVE.md).

## Provenance and retirement

Final source capsuleff9f2a4b34632a2c verifies369 files. A first build attempt
retains build1/controller125 because its explicit DGX profile was missing.
The corrected reduction-only attempt passes operators and PSS, while preserving
its downstream mismatches. The final attempt completes the native build plus
12 GPU arms, all exit0, and all first HC fields exact. No failed or partial
attempt is relabelled as full parity. A host-only compiler inspection failure
is also retained; the successful subsequent inspection reads original cached
artifacts without initializing or compiling GPU work.

The dedicated persistent lease remains device66306/inode35395086. Final
GPU/ACPI peaks46/55.4 C, minimum firmware headroom50 C, no violations. The
pinned reference stays stopped with configuration/image/mounts preserved.
Final collection verifies253 raw files,192 recorded owned identities absent
and9 immutable capsules. Independent postflight verifies qualifier/collector
retirement, GPU free, lease available and the identities of the built native
executables/libraries. All archived/extracted hashes pass locally. Archive:
`d73b6504b51db15dc2d1b6b82f72b71e5f11931383b8fc4be4b6ebe2e9b786d3`.
Sources, builds and evidence remain outside `/tmp`; no install, tuning,
foreign signal, .155/.157 action, deployment or publication occurs.

[Qualification](benchmarks/2026-10-04/dgx-hc-order/qualification.json),
[source/process verification](benchmarks/2026-10-04/dgx-hc-order/verification.json),
[independent retirement and artifact hashes](benchmarks/2026-10-04/dgx-hc-order/postflight.json),
[local hashes](benchmarks/2026-10-04/dgx-hc-order/local-verification.json),
[retained failures](benchmarks/2026-10-04/dgx-hc-order/failures.json),
[original compiler identities](benchmarks/2026-10-04/dgx-hc-order/compiler-artifacts.json).

Next is the complete48-layer capture against the fixed original path, locating
any subsequent difference before sampled-output and matched performance gates.
The subsequent [complete-forward/branch FMA checkpoint](DGX-HC-BLEND.md)
records that capture and the next equal-input arithmetic difference separately.
