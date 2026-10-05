# Complete-path conversion and execution parity

The current [algorithm parity audit](ALGORITHM-PARITY.md) is bound to the actual
984-field model-qualified SDK. It supersedes the historical open/closed stage
descriptions below for that source and makes algorithm/dataflow alignment a
prerequisite for new comparative timing. The audit
is not a semantic equivalence proof. Subsequent checkpoint32a5209 restores the
output FP32-slice/HC boundary; a new actual-model control passes all1848 fields,
including864 new boundary snapshots and every12240 producer/consumer pairing.
The other findings and whole-path gate remain open. The historical inventory
retains its exact source binding; [current status and evidence](ALGORITHM-PARITY.md).

The latest [deferred/shared/final-readout conversion](DGX-DEFERRED-FLOW.md) passes
all28 source-bound CPU/CUDA controls and a same-binary full128K comparison:
548 observed fields,256 full logits and256 output IDs match. Actual model calls
select the original pending-MoE/next-HC fold and shared HC loans. A separate
uninstrumented pair gives native/current-original prefill1851.209/2345.699 and
decode26.142/31.094 tok/s; complete execution/performance acceptance remains open.
Its last original pending recurrent row is outside the equivalent-frontier
comparison. GDN/attention multi/tree dispatch, pending replay publication,
batching/context growth/PLE read-ahead and CUDA Graph integration remain required.
The historical audit/table/traces below retain their preceding source bindings
and must not be interpreted as traces of this changed candidate.

Current worktree source adds the [HC prompt integration candidate](DGX-HC-PROMPT.md).
The GPU/source-audit receipts below remain bound to their preceding qualified
snapshots; `--hc-check-rng` does not qualify the changed integration build.

The [subsequent QSA64 restoration](DGX-QSA-LAYOUT.md) closes the score-tile
difference identified below. The source table and traces here retain the
preceding8-block baseline; they do not describe the newly rebuilt kernel.
Other full-path differences and whole-model acceptance remain open.

The native text forward is not yet an accepted one-to-one conversion of the
complete frozen TensorFold execution path. Matching captured values and full
output IDs establishes numerical evidence at the tested points; it does not
establish equal launch geometry, fusion, buffer reuse, I/O overlap or throughput.
Conversion must preserve these behaviors before reorganizing or optimizing the
engine. The complete imported original remains unchanged and supplies the control.

The [source audit](benchmarks/2026-10-04/dgx-execution-path/source-audit.json)
verifies all 815 files of the imported, officially patched engine and all 179
qualified native production/build sources. Its source pin is
17c73e189f5e6a5304cda7ea37f086f9c49b4788, recipe pin
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. This is a static source and saved GPU
receipt audit, not a new performance measurement. The original retains its
Apache-2.0, MIT and third-party notices; first-party observers remain MIT.

## Actual execution of the 128K comparison

The saved original log explicitly reports eager execution and zero captured
decode graphs. Five slots select `MultiDecoder`; its per-slot engine has
`graphs=None`. Passing `graphs=True` to the outer constructor does not enable
replay in this path. Consequently, missing native CUDA graph replay is not an
explanation for the recorded 2341.08 versus 1600.90 tok/s comparison. The
original single-slot graph path remains a separate conversion obligation.

The same log reports that both original GB10 HC self-checks passed and enabled
their prompt fusion. Native HC decode fusion is present, but its eligibility
explicitly excludes prefill. Two concrete execution differences remain:

| Stage | Complete original actually enabled | Qualified native path |
|---|---|---|
|Prompt HC writeback and normalization|One fused launch after byte self-check|Separate writeback and normalization launches|
|Prompt HC up projection and mix, rows >=512|Fused projection/mix after byte self-check|Separate projection and mix; prefill excluded from fusion|
|Prompt QSA score tile|64 sparse blocks per CTA, four warps|8 sparse blocks per CTA, 128 threads|
|Decode PLE projections|Original shape policy, split-K 1/4|Same qualified policy after correction|
|Base decode experts|Grouped BF16, independently of decode mode|Same qualified policy after correction|
|Decode DeltaNet at C1 within five-slot engine|Multi/tree dispatch, with per-stream tables|Serial chain dispatch|
|Decode attention at C1 within five-slot engine|Multi attention, with per-stream tables|Single-state attention block|
|Compared original CUDA graph selection|Eager multi-decoder, zero replay|Eager staged forward|
|Next prompt chunk PLE reads|Original read-ahead path|Current-window reads; equivalent overlap unqualified|
|Live GPU rows and prompt passes|Shared buffers and batched/mixed forward|Complete native batching and corresponding growth/reuse open|
|MoE branch and HC stream reuse|Pending branch folded into the next HC, streams updated in place|Branch applied at layer exit, then extra entrance copy/PSS rebuilding|

The table identifies conversion gaps, not their share of the performance loss.
The 128K pair includes all 48 native text layers, 131072 physical prompt tokens
and 256 generated tokens, with complete output equality. It is not a sequence
of timings taken after each component replacement. There is no qualified
per-replacement 128K performance history from which to assign that loss.

## Current matched CUDA traces

The new unchanged-binary profile completes a 64-token prompt and a physical
131072-token prompt, each with 256 AR outputs. Both numerical arms, both quality
controllers and both corrected report runs exit0. All four complete output
witnesses equal the corresponding uninstrumented current-original controls.
Sources/build/cache remain unchanged; the reference HTTP container remains STOP.

The 128K request's selected device interval contains the following totals.
These include instrumentation and are not replacement benchmark throughput:

| Prefill diagnostic | Native | Complete original |
|---|---:|---:|
|Device window, seconds|81.6811|55.3850|
|Kernel busy union, seconds|81.4247|55.3097|
|Time without a traced kernel/copy/memset, seconds|0.2369|0.0456|
|Kernel calls|126409|97730|
|QSA scoring kernel sum, seconds|15.0206|5.4952|
|Attention chunk kernel sum, seconds|13.0205|5.1068|

The two last families account for 17.4392 seconds of the observed 26.1150-second
kernel-busy difference. This locates a large execution gap in scoring/attention;
it is not an ablation establishing which launch/layout/guard/compiler difference
causes it, nor proof that a particular port will recover those seconds. Missing
HC fusion, extra stream writebacks and other translated kernels also differ.
There is no basis here for assigning the 128K prefill loss to the C reactive gate.

The original request has 6144 `_scores` and 6144 `_chunks` calls, as does the
native request for its corresponding kernels. Equal call counts do not make
their execution equal. The source audit identifies original `BB=64` versus
native eight-score-block launch geometry; original prompt HC `_write_norm`
and `_upmix` each execute6144 times in this 128K request. Native instead has
9216 separate writebacks,6145 normalizations and6145 mixes.

Decode also retains different active paths at C1: original multi/tree DeltaNet
and multi attention versus native serial chain/single-state attention. Complete
sampled equality does not accept these dispatch changes or establish every
long-context intermediate as byte exact.

The report selects the last complete prompt-plus-255-input embedding suffix,
excluding original startup warmups. Native token rows are on gridY; original
rows are on gridX. Prefill ends at the next forward's embedding; decode ends
after final observed state/copy activity. These device boundaries are separate
from consumer-visible TTFT and255 inter-output intervals. The first analyzer
incorrectly used gridX for native token rows and exits1 without a report;
its log/source are preserved. The corrected analyzer runs against the same
unchanged traces and exits0; no GPU measurement is repeated to hide that failure.

[Full short trace totals](benchmarks/2026-10-04/dgx-execution-path/profile-prose.json),
[full128K totals](benchmarks/2026-10-04/dgx-execution-path/profile-128k.json),
[all128K output IDs](benchmarks/2026-10-04/dgx-execution-path/128k-outputs.json).

Collection verifies50 raw files and six source capsules. The126140623-byte
archive SHA-256 is5ccd2222f21c5fb4a15e61226e3aa44fa47a218954a66c90a013e48247dadf2b.
Independent postflight verifies61 absent owned identities including collector
retirement and all four qualified CUDA artifacts. The archive and every file
verify locally; local regenerated reports equal the remote corrected reports.
GPU/ACPI peaks76/86.9 C, minimum recorded firmware margin10 C, zero violations.
The reference stays STOP with complete configuration/image/mounts preserved;
GPU and lease are free. No installation, tuning, foreign signal or publication.
[Collection](benchmarks/2026-10-04/dgx-execution-path/collection.json),
[independent postflight](benchmarks/2026-10-04/dgx-execution-path/postflight.json),
[local verification](benchmarks/2026-10-04/dgx-execution-path/local-verification.json).

## Acceptance order

The subsequent [tiled/fragment loader](DGX-HC-TILED-LOADER.md) now qualifies
both actual weight layouts, and the [private HC generator](DGX-HC-CHECK-RNG.md)
qualifies original self-check input bytes/counters without a PyTorch runtime.
The native released projection/mix self-check, owner selection/fallback and
production omission of UP remain open; none of these auxiliary gates enables
model fusion or accepts the full execution path. For the current build file,
use `--hc-check-rng` when regenerating the source audit below; it verifies
the exact additional dormant targets and all preceding model controls.

The [HC prefill upmix candidate](DGX-PREFILL-UPMIX.md) now passes the actual
original self-check and all30 primitive output fields, with CPU/CUDA sanitizer
coverage. The native model still selects its preceding separate projection/mix
path: tiled loading, model self-check/fallback and production intermediate
contract are not integrated. This closes a primitive gate, not the original
model dispatch gap or performance acceptance.

Preserve the actual original branch for the fixed model, device and workload:
operator sequence, row/shape policy, reduction and rounding order, layout,
fusion eligibility, state publication, staging, prefetch and buffer lifetime.
Reproduce byte self-checks and fallback behavior when porting optional original
GB10 fusion. Qualification of the older native MIT kernel ancestry does not
qualify the newer original fused implementation or its performance.

The matched execution comparison uses the unchanged qualified native executable
and the unchanged complete original under the dedicated .158 lease, with the
same physical prompts, sampling and complete output controls. Its controller is
[run-execution-profile.py](../tools/tensorfold-v061/run-execution-profile.py).
GPU traces remain persistent on .158, independent of the stopped HTTP service.

Close original-path gaps first, then repeat uninstrumented full-output and
performance controls through 128K and the larger documented contexts. Extend
to the required 2048-output and concurrency cases before accepting the complete
base engine. Reordering and speculative optimization follow that acceptance.
MTP and vision remain assigned to their existing forks.

C17 credit, readiness, cancellation and drain-before-retirement remain shared
in inference independently of HTTP. The conversion must preserve these ownership
contracts while avoiding unnecessary changes to the original numerical schedule.
No isolated reactive speedup, complete production provider or completed engine
conversion is established by equal IDs or by this static audit.

Regenerate the audit without initializing a model or CUDA:

```sh
python3 -B tools/tensorfold-execution-audit.py --prefill-upmix \
  --output docs/benchmarks/2026-10-04/dgx-execution-path/source-audit.json
```

Regenerate a trace report from the locally verified raw collection without CUDA:

```sh
python3 -B tools/tensorfold-execution-profile-report.py \
  --attempt evidence/native-execution-profile-collection-r1/raw/native-execution-profile-128k-r1 \
  --output docs/benchmarks/2026-10-04/dgx-execution-path/profile-128k.json
```
