# Original HC prefill upmix primitive — 2026-10-04

The independent C17/CUDA candidate passes the unchanged TensorFold v0.6.1
`hc_check._check_upmix` on the dedicated GB10. All30 compared outputs are
byte exact, with no tolerance. This qualifies one numerical primitive; the
model executor does not select it yet and no performance gain is measured.
The complete frozen original engine remains the control.

The original uses tiled group32 weights, a32×128 tile, eight warps and two
stages. Dequantization rounds the BF16 weight FMA before the ordered MMA
chain. Each stream rounds the projection, sigmoid gate and product to BF16;
stream addition order and group32 reduction are preserved. Production omits
the full `UP` write; the diagnostic variant exposes it. Expanding the existing
native decode fusion would instead retain different FP32 weight arithmetic.

| Rows | With `UP` saved | Without `UP` saved | Purpose |
| ---: | --- | --- | --- |
| 17 | UP/mixed/sums exact | mixed/sums exact | Unchanged original self-check |
| 32 | UP/mixed/sums exact | mixed/sums exact | Unchanged original self-check |
| 511 | UP/mixed/sums exact | mixed/sums exact | Immediately below model eligibility |
| 512 | UP/mixed/sums exact | mixed/sums exact | Original model eligibility threshold |
| 513 | UP/mixed/sums exact | mixed/sums exact | Ragged row tile |
| 2048 | UP/mixed/sums exact | mixed/sums exact | Original default prompt chunk |

The first four calls are made by the actual unchanged original self-check,
including its private CUDA generator/seed2639 and released projection+mix
oracle. Boundary/chunk inputs use a separate private generator with the same
seed and dimensions: D2560, four streams, low320, N10240. All input buffers
remain byte identical. These are primitive inputs, not real model activations
or tests of the corresponding context lengths.

All ten controller arms exit0: build, ordinary/ASan CPU contract, unchanged
original self-check with the native callable, C equal-input ordinary/ASan,
CUDA memcheck/initcheck/racecheck/synccheck. Native host ASan/UBSan uses leak
detection on .158. Each C GPU arm verifies all12 row/mode cases and36 nonzero
guards; guarded operands are deliberately uninitialized fresh allocations.
Outputs and immutable guard remain untouched. The Python comparator additionally
checks24 guards. Local focused CTest passes three ordinary and three ASan/UBSan
cases; local leak detection remains disabled for the known ptrace constraint.

The new public candidate ABI is isolated in `cuda_hc_prefill.h`. Its metadata
contract and launch borrow checked disjoint spans and a nondefault stream;
there is no allocation, synchronization, implicit fallback or global cache in
the enqueue path. The caller retains every buffer until completion/drain.
`store_up=0` requires an empty UP span. Existing HC ABI/intermediate promises,
model state, C17 reactive scheduling and metrics remain unchanged.

Candidate capsulee9b64519004f7140 contains seven named licensed files. The
qualified391-file native source, five production CUDA artifacts and complete
original849-file capsule remain unchanged before/after execution. CMake adds
only a separate candidate library/contract and its host fixture, without linking
the candidate into the model executor. The audit removes only those exact
additions and hashes the entire reconstructed preceding build definition.

Collection and independent postflight exit0, verify all66 raw fixture files,
110 archive members, seven candidate artifacts and41/42 retired owned identities.
The220009908-byte archive SHA-256 is
e1418e5caa839c39575a9d21e6db78b9b726d3a5d3ccf36238b5ff68b3934960.
Transport and every member verify locally without extraction. All277606752 raw
bytes remain persistent locally and on .158. The lease keeps device66306/inode
35395086; reference STOP/configuration/image/mounts are preserved and GPU is free.
Thirty-eight monitor samples record GPU/ACPI peaks52/77.8 C and zero thermal
violations. There is no .157 action, installation, tuning, HTTP restart,
foreign signal or publication. The previously approved fixed helper is reused.

[Qualification](benchmarks/2026-10-04/dgx-prefill-upmix/qualification.json),
[every comparison/input hash](benchmarks/2026-10-04/dgx-prefill-upmix/primitive.json),
[collection](benchmarks/2026-10-04/dgx-prefill-upmix/collection.json),
[independent postflight](benchmarks/2026-10-04/dgx-prefill-upmix/postflight.json),
[local member verification](benchmarks/2026-10-04/dgx-prefill-upmix/members.json).

At this primitive checkpoint the native owner retained only fragment HC up.
The subsequent [tiled/fragment loader](DGX-HC-TILED-LOADER.md) now qualifies both
original layouts and their accounting. Integration remains open: the owner must retain the
original capability/shape eligibility, byte self-check and fallback. Existing
public HC APIs promise every intermediate, so production `STORE_UP=false` must
use an explicit contract rather than silently invalidating that promise.
Original writeback+normalization fusion, pending branch/state reuse, multi
dispatch and read-ahead remain separate open execution gates. Repeat actual
model numerical and uninstrumented performance controls after integration.
The prior128K prefill/decode rates remain1720.745/25.829 tok/s native versus
2342.860/30.978 original; this diagnostic does not change those measurements.

Regenerate the full audit including this dormant candidate without CUDA:

```sh
python3 -B tools/tensorfold-execution-audit.py --prefill-upmix \
  --output docs/benchmarks/2026-10-04/dgx-prefill-upmix/execution-audit.json
```

This flag also checks the preceding128K state/logits proofs. The older audit
flags correctly reject the changed CMake file unless this exact additive
candidate qualification is included. Complete conversion and performance
acceptance remain false.

After the loader change, use `--hc-tiled-loader` to bind the full new compiled
source; the above historical flag rejects that further source modification.
