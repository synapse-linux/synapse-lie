# Native RMS FMA and exact initial prefill

The subsequent [MoE dispatch correction](DGX-MOE-POLICY.md) matches all897
captured first-decode fields. Its full sampled-output control first differs
at ordinal97; the ordinal20 failure below is preserved historical evidence.

The native 48-layer text prefill now matches both complete original GPU paths
at the captured fields, including all 248320 initial BF16 logits. The remaining
sampled decode differs from the current v0.6.1 original at output ordinal20.
This closes the fixed64-token prefill diagnostic, not full decode quality or
native performance acceptance. Shared C17 reactive contracts remain unchanged.

## Equal-input diagnosis and correction

After the [branch FMA correction](DGX-HC-BLEND.md), the second HC receives
identical H, PSS and all10240 scale values. Direct GPU normalization on those
same inputs nevertheless differs in one of655360 BF16 outputs and one of20480
F32 group sums. The isolated original reproduces the retained complete-forward
values; the difference is therefore inside normalization on equal inputs.

Final original cubins, historical and v0.6.1, use one FP32 FMA of total,
rounded reciprocal2560 and epsilon. Their earlier textual PTX has division and
addition, which PTXAS contracts during assembly. The preceding native runtime
division, multiply and add did not reproduce this final machine instruction.
The shared native helper now uses explicit FP32 FMA, followed by the original
sqrt.approx/div.full sequence. Both standalone and fused HC down use it; the
launcher prepares the reciprocal once from validated dimensions.

| Equal-input field | Previous exact | Corrected exact | Elements |
|---|---:|---:|---:|
| Scale |10240|10240|10240|
| Normalized BF16 |655359|655360|655360|
| F32 group sums |20479|20480|20480|

Projection, writeback, packing and borrowed-original controls remain exact.
The corrected component build and12 focused GPU arms pass, including
memcheck/initcheck/racecheck. The isolated normalization build and three GPU
arms also pass, with memcheck output identical to the ordinary capture.
The existing independent nonlinear criteria are unchanged.

[Every component value](benchmarks/2026-10-04/dgx-hc-norm/normalization.json),
[final compiler instructions](benchmarks/2026-10-04/dgx-hc-norm/compiler-mean-fma.json),
[all command exits](benchmarks/2026-10-04/dgx-hc-norm/qualification.json).

## Complete prefill scope

The diagnostic uses64 physical prompt tokens, one AR output, C1, capacity262144,
chunk2048, int8 KV and T1/top-k20/top-p0.95/seed1234. The first eight HCs and
three DeltaNet stages capture every prompt row; subsequent fields capture the
last row. There are97 HCs, one PLE and36 DeltaNet stages. Every retained1070
field matches; the fresh historical original matches all1394 native fields,
and v0.6.1 matches all1297 comparable fields. Modern down scratch is excluded
where its fused path does not compute that buffer.

The initial logits are bit-exact over the full248320 vocabulary. This does not
assert equality of every persistent KV/recurrent-state value or every later
decode activation.262144 is capacity, not the physical context tested here.
Observers add GPU copy/waits only to dedicated diagnostic binaries, so their
elapsed times are not inference performance measurements.

[Every field and hash](benchmarks/2026-10-04/dgx-hc-norm/full-forward-comparison.json),
[scope summary](benchmarks/2026-10-04/dgx-hc-norm/summary.json).

## Retained decode failure

The pure native device-sampling benchmark and unchanged complete v0.6.1 each
finish one warmup and five measured256-output AR requests. Both GPU arms exit0;
the quality controller retains125 because full generated sequences differ.
Each backend is internally deterministic; the paired current-version runs
first differ at ordinal20, the21st generated token. Historical v0.3.6.3 also
differs from current v0.6.1 there, while native agrees with that legacy witness
through ordinal125. Legacy output is reference evidence, not the authority for
accepting a current-version numerical port. The validator now pairs against
fresh v0.6.1 and saves timing even when quality fails; the earlier immutable
failed attempt is preserved unchanged.

A separate read-only capture at position84 observes logits after the same20
generated input tokens. Its native host sampler reproduces the device control's
21-token prefix; the original observer reproduces its own current control.
Only4047/248320 BF16 logits match, maximum error1.5 and RMS0.2499556372.
The divergence includes the numerical forward; it is not explained solely by
which sampler consumed the logits. The first-decode activation gate follows.

The five measured unqualified decode medians are29.9933 native and36.2091
original token/s. Short-prompt prefill-to-sample rates are327.9475/340.3540;
these include dispatch, SSD and first sample observation, rather than measuring
long-context pure prefill. Full distributions and IDs remain visible, with
quality explicitly false. No native performance acceptance follows from them.

[Paired full IDs and every timing](benchmarks/2026-10-04/dgx-hc-norm/decode-comparison.json),
[selected logits and observer identity](benchmarks/2026-10-04/dgx-hc-norm/decode-logits.json).

The subsequent first-decode gate completes both numerical arms and controller0
with887 computed-field comparisons. Embedding, the first two HCs and first
DeltaNet match exactly. The residue after the first MoE already differs before
PLE; after PLE, HC002's H has8591/10240 exact BF16 values, maximum error0.0009765625.
Only28/887 compared fields match overall. Position65 logits have RMS0.1095294693
and maximum error0.578125, although the sampled second token is still the same.
Thus equal early sampled tokens do not establish exact numerical decode.
The next equal-input gate must distinguish the first MoE from its writeback;
this capture alone does not attribute the cause to either implementation.

Fused original decode scratch that is not computed is excluded. Both entries
reproduce the first two IDs of their retained current controls. The observers
call original numerical functions once, without replacing their operations.
Source capsule8a502f5b36649d98 verifies382 files and the same179 runtime source
files as the qualified initial prefill. Separate collection verifies1910 files,
168 retired recorded identities and seven capsules; independent postflight
checks169 identities including the collector. Every archive/file hash verifies
locally, with the GPU/lease free and reference stopped/preserved.
GPU/ACPI peaks50/59.5 C, minimum firmware margin25 C, no thermal violations.

[First-decode fields and limits](benchmarks/2026-10-04/dgx-first-decode/summary.json),
[every activation and hash](benchmarks/2026-10-04/dgx-first-decode/activation-comparison.json),
[qualification](benchmarks/2026-10-04/dgx-first-decode/qualification.json),
[collection](benchmarks/2026-10-04/dgx-first-decode/verification.json),
[postflight](benchmarks/2026-10-04/dgx-first-decode/postflight.json),
[local hashes](benchmarks/2026-10-04/dgx-first-decode/local-verification.json).

## Reactive, ownership and retirement

This private arithmetic change preserves HC ABI1, borrowed spans, guards,
stream ownership and asynchronous completion. It adds no inference allocation,
host wait or thread. Native inference retains one owner and16 precreated I/O
workers; the shared C17 demand/credit machinery is unchanged. Full-original
reactive credit/cancellation/error qualification remains in
[the preceding comparison](TENSORFOLD-REACTIVE.md). That campaign establishes
continuity at its tested points, without an established reactive speedup.
Production shared-core provider binding, independent ready-row selection,
complete native batching and decode/performance acceptance remain open.
Native MTP and vision belong to separate forks.

Dedicated .158 uses the unchanged exclusive lease device66306/inode35395086.
The nine current attempts record GPU/ACPI peaks62/69.6 C, minimum firmware
headroom22 C and no thermal violations. Collection verifies4475 raw files,
426 retired recorded identities and12 immutable capsules. Independent
postflight checks427 identities including the retired collector, GPU free,
lease available, reference stopped with configuration/image/mounts preserved,
and the native executable/artifact identities. Local archive and every extracted
file hash also pass. Sources/builds/cache/raw evidence remain persistent outside
`/tmp`; binary model data is not included in these committed receipts.

Archive SHA-256:
`654d4e05f640b5305dd8eb19a2ecf7f48ed2bb9a04a791186a20295f831bfc93`.
No reference restart, deployment, install, tuning or foreign signal occurs.

[Thermal values](benchmarks/2026-10-04/dgx-hc-norm/thermal.json),
[collection](benchmarks/2026-10-04/dgx-hc-norm/verification.json),
[independent postflight](benchmarks/2026-10-04/dgx-hc-norm/postflight.json),
[local hashes](benchmarks/2026-10-04/dgx-hc-norm/local-verification.json).
`tools/tensorfold-hc-norm-report.py` reproduces the small receipts from verified
private evidence without executing a model on the CPU.
