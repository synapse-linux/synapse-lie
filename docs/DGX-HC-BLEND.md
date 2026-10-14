# Native HC branch blending and complete-forward diagnosis

The subsequent [RMS FMA checkpoint](DGX-HC-NORM.md) closes every captured
initial prefill difference. The values below retain this earlier branch-only
campaign; full sampled decode and native performance remain open.

The native first DeltaNet and its output projection now match the original GPU
path exactly. HC writeback now preserves the original **single BF16 FMA**;
the next HC receives identical H and PSS. The complete 48-layer diagnostic
still finds numerical differences, so sampled-output and performance parity
remain open. Shared C17 reactive ownership and asynchronous contracts are
preserved.

## Original reference and diagnostic geometry

Both complete originals execute unchanged numerical functions on the same
64 physical prompt tokens: historical MIT v0.3.6.3 and imported v0.6.1.
All 1,297 comparable captured fields are bit-identical between them. The
historical capture also reproduces every one of the 1,070 retained original
fields. Modern down-projection scratch is excluded where its fused path does
not compute that buffer; scratch contents are never treated as model outputs.

Capacity is 262144, prefill chunks 2048, int8 KV, one AR output, C1,
T1/top-k20/top-p0.95/seed1234; native I/O workers remain 16. Drafts are off.
Observers copy borrowed GPU data and add diagnostic stream waits. They are
linked only into dedicated test targets; their elapsed times are not inference
performance evidence. Both initial HCs and the first DeltaNet capture all 64
rows; later HC/DeltaNet captures retain the last row. This is not every
activation at every position or long-context qualification.

## Why the branch differed

All nine first DeltaNet intermediates match both originals. Its isolated
output projection also matches: prefill and affine each produce 163,840 exact
BF16 values; all 9,830,400 packed weight bytes match. The mismatch came from
blending that exact branch into H.

The original cached compiler artifacts emit `fma.rn.bf16`/`bf16x2`, despite
the Python expression's intermediate cast. The native implementation previously
rounded the product to BF16 and then rounded the addition again. It now uses
one BF16 FMA after the combined branch's existing BF16 conversion. This is a
numerical translation of the audited historical MIT path; modern inspection
is corroboration, without copying Apache-licensed code into an MIT file.

| Isolated prefill field | Previous exact | Corrected exact | Elements |
|---|---:|---:|---:|
| Projected branch | 163840 | 163840 | 163840 |
| H after writeback | 509770 | 655360 | 655360 |
| PSS after writeback | 0 | 2560 | 2560 |

Affine and borrowed-original-branch controls are also exact. The isolated
original reproduces the complete original capture's H/PSS; memcheck output
matches the ordinary native output exactly.

## Complete-forward result and remaining difference

The corrected native forward completes all 48 layers: 97 HCs, one PLE and
36 DeltaNet stages, with 1,394 captured files. Against the fresh originals,
64/1394 historical and 62/1297 modern fields are exact. Against the retained
1,070-field reference, 49 are exact. These counts describe captured fields,
not percentages of model correctness.

The first nonexact HC field is now `hc-001-normed.bf16`: 655359/655360 values
match, while its H and PSS are fully exact. Its activation, injection, up
projection and mixed output still match. Thus the isolated normalized value
does not establish the cause of all later drift. The next investigation uses
equal-input witnesses to locate subsequent differences before changing math.

At the same initial prefill position 64, logit RMS error changes from
0.1918610044 to 0.1680514528; maximum error changes from 0.9375 to 0.96875.
Exact logits remain incomplete. The earlier 0.333436 RMS was measured at
output 21/position 84 and is not a before/after comparator. No output parity,
quality acceptance or speedup follows from these diagnostic errors.

[Every field and error](benchmarks/2026-10-04/dgx-hc-blend/summary.json),
[complete retained-reference comparison](benchmarks/2026-10-04/dgx-hc-blend/full-forward-comparison.json),
[two-original comparison](benchmarks/2026-10-04/dgx-hc-blend/original-version-comparison.json).

## Checks, source identities and retirement

Source capsule `90b377b4b2a0be67` verifies 376 files. One native build and 12
focused GPU arms pass: six writeback geometries with six variants each,
HC decode/prefill, first HC exact capture and memcheck/initcheck/racecheck.
The independent FP64 blend oracle rounds directly to BF16; a preceding
mixed-exponent failure exposed its intermediate FP32 double rounding and
retains GPU exit 2/controller 125. Exact comparisons were not relaxed.
The isolated projection build and three GPU arms also pass. Full-forward
capsule `d4eefc3f87f78135` verifies 376 files; build, native arm and controller
exit 0 while explicitly recording incomplete numerical equality. An earlier
original preflight's manifest-case failure retains 125 and dispatches no GPU
work.

The private arithmetic change adds no inference allocation, host wait or
thread, and preserves HC ABI1, stream/guard behavior, completion pins, credits
and shared client ownership. The production core provider and independent
ready-row scheduling remain separate gates. Existing lifetime fixtures are
qualified in [the reactive checkpoint](TENSORFOLD-REACTIVE.md); this campaign
adds numerical GPU checks, not a new reactive speed claim.

Dedicated .158 uses the unchanged exclusive lease device66306/inode35395086.
All current diagnostic observations report no thermal violation: GPU/ACPI
peaks 61/60.2 C, minimum recorded GPU firmware margin 25 C. The pinned
reference remains stopped with configuration/image/mounts preserved.
Collection verifies 5,826 raw files, 434 recorded owned identities absent and
13 immutable capsules. Independent postflight confirms qualifiers/collector
retired, GPU free, lease available and native artifact identities. Every
archived/extracted hash verifies locally. Archive SHA-256:
`58d678e2069f2f65d6a634503ff5bcde54c56ad99e5fd6cc9bd32e732632e0fa`.
Sources, builds and private activations/weights remain persistent outside
`/tmp`; the small committed receipts contain no binary model data.

[Qualification](benchmarks/2026-10-04/dgx-hc-blend/qualification.json),
[compiler identities](benchmarks/2026-10-04/dgx-hc-blend/compiler-artifacts.json),
[retained failures](benchmarks/2026-10-04/dgx-hc-blend/failures.json),
[thermal observations](benchmarks/2026-10-04/dgx-hc-blend/thermal.json),
[collection](benchmarks/2026-10-04/dgx-hc-blend/verification.json),
[independent postflight](benchmarks/2026-10-04/dgx-hc-blend/postflight.json),
[local hashes](benchmarks/2026-10-04/dgx-hc-blend/local-verification.json).
