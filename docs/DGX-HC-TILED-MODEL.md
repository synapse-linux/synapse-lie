# Rebuilt HC loader: full128K model controls — 2026-10-04

The [tiled/fragment loader](DGX-HC-TILED-LOADER.md) retains fresh numerical
qualification on the complete48-layer original-weight model. Native and unchanged
TensorFold v0.6.1 match all548 observed fields byte-for-byte, including all256
complete248320-value BF16 logits. Full256 AR output sequences also match.
This qualifies the rebuilt loader at this point; original fusion, dispatch and
buffer-reuse conversion remain open.

| Measured128K control | Native C17/CUDA | Original v0.6.1 |
| --- | ---: | ---: |
| Prefill tok/s | 1722.700384 | 2338.476583 |
| Decode tok/s | 25.795096 | 31.010594 |

Separate uninstrumented arms use one trial, zero warmups,131072 physical prompt
tokens, capacity262144, chunk2048, output256, concurrency1, int8 KV, native16
I/O workers, device sampling T0/K20/P.95/seed1234 and no drafts. Decode measures255
inter-output intervals. Model loading is outside the request timer; diagnostic
copies/waits are outside these performance arms. Filesystem/thermal history is
uncontrolled. Rates remain close to the preceding1720.745/25.829 native and
2342.860/30.978 original control, without causal speedup/performance acceptance.
Original uses unchanged five-slot eager MultiDecoder with zero graph replay.

Diagnostic coverage is146 committed prompt-state fields at131072,72 linear
input fields at131326,74 committed decode cache/PLE/history fields at131327
and256 full logits:63569920 BF16 values. Consumed prompt cache prefixes/pools
are observed. The original final accepted recurrent candidate remains pending
and is excluded; its previous-row-folded input is compared at the equivalent
frontier. Both sides'548 hashes equal the preceding original witnesses too.
Sampling status is checked for all256 outputs; every output matches the
uninstrumented and retained AR witnesses. This does not qualify unobserved
intermediates or arbitrary shapes/contexts.

Observer build/native/original diagnostic arms and both controllers exit0,
as do separate uninstrumented native/original arms. The ASan/UBSan observer
instruments benchmark/capture C translation units and links verified release
executor libraries; it is not a full-library ASan build. Leak detection is
enabled. Prior fully instrumented owner/packer fixtures and selected-device
CUDA gates remain separate evidence.

All183 production/build hashes,403 compiled source files and six qualified
binaries retain the loader identity before/after both campaigns. Numerical CUDA
and shared C17 reactive/state/metrics sources are unchanged. Diagnostic capsule
6eedc762e587eebb contains four files; collector4a908ecfaf079ca1 contains one.
Complete original849-file capsule801f56ba21ff5eba remains immutable. The dormant
HC prefill fusion is not selected. No model conversion, install, tuning, HTTP
restart, foreign signal, .157 action or publication occurs.

Per-arm collections/postflights preserve1352 raw activations, hashes and
command/process receipts. Archives/every member verify locally without
extraction. Source/build/cache/witnesses persist outside`/tmp`. Exclusive .158
lease remains device66306/inode35395086; GPU free and reference STOP/full
configuration/image/mounts are verified. Diagnostic411 monitor samples peak
GPU/ACPI76/87 C; uninstrumented380 samples peak78/88.2 C. Fan reaches12/12 and
monitoring stays active, with zero violations. No power/fan setting is changed.

Native/original archives contain827/571 members,2272234581/2272225688 compressed
bytes, SHA-25676ca9c508a86ad930e9b7653c192c9daf5487e5f2a06c438495db8d79373cd61
and50975d63c38f7f85e197f14b0caef45ced733697eadfd21f98f31479843c69af.
The performance archive has16 members/48227 bytes,
SHA-256cf73abfdb74ec1c0809cadb9f87c3708eb59a48df5a7d42163fcfebfae93cbe7.
Each collection/postflight exits0, confirming5/6,5/6,3/4 retired identities.
Local audit rejects nine injected missing/altered field, capacity, sequence,
source, archive and original-execution witnesses; initial local syntax1 is preserved.
No actual GPU numerical arm fails in these two campaigns.

[Numerical capture](benchmarks/2026-10-04/dgx-hc-tiled-model/capture.json),
[every field/hash](benchmarks/2026-10-04/dgx-hc-tiled-model/field-comparison.json),
[uninstrumented control](benchmarks/2026-10-04/dgx-hc-tiled-model/128k-control.json),
[all rates](benchmarks/2026-10-04/dgx-hc-tiled-model/timing-summary.json).

Regenerate the complete source/receipt audit:

```sh
python3 -B tools/tensorfold-execution-audit.py --hc-tiled-model \
  --output docs/benchmarks/2026-10-04/dgx-hc-tiled-model/execution-audit.json
```

Next activate the qualified prefill upmix through an explicit owned contract,
preserving original capability/shape eligibility, byte self-check and fallback.
Repeat complete controls after that change. Writeback/normalization fusion,
pending branch/buffer reuse, multi GDN/attention, read-ahead and broader
context/output/concurrency gates remain open. Full one-to-one conversion and
performance acceptance remain false.
