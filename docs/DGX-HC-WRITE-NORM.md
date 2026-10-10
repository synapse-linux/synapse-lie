# HC writeback/normalization conversion candidate

This increment ports the complete five-mode original HC write/norm operator,
its private preparation and its prompt selection into C17-owned compositions.
Its frozen 432-source/197-runtime build now passes original-input GPU byte and
sanitizer qualification. Its separate full128K model capture also passes all548
observed fields,256 full logits and256 output IDs, with6144 actual write/norm
selections. Separate uninstrumented controls also complete; preceding
checkpoint1fad07c retains its [activated128K controls](DGX-HC-PROMPT.md).
These receipts do not establish complete execution conversion.

The source reference is TensorFold v0.6.1 at
17c73e189f5e6a5304cda7ea37f086f9c49b4788:
`families/qwen4_exp/cuda/hc_fused.py`, `hc_check.py` and the `hc_block` selection
in `forward.py`. Upstream Apache-2.0 attribution is retained alongside MIT
first-party contracts and ownership. No Python model forward is introduced.

The candidate preserves modes0..4, ordered branch accumulation/BF16 writeback,
per-stream256-column square partials, normalization and group32 sums in one
row/four-warp CUDA launch. All47 private input/released/fused output fields now
match unchanged original bytes across six ordinary/sanitizer controls. These
receipts qualify the original private geometry and guarded dispatch; they do
not establish every future shape or complete model execution/performance.
Its additive ABI supports exact H/HOUT aliasing or disjoint buffers. Mode0
copies disjoint HOUT to satisfy the existing immutable-input C owner.

Private startup uses the original seed1927, rows7, D2560, four streams,
nine slots and three partials, drawing seven private inputs and checking all
five modes. The process-lifetime C17 decision is independent of the existing
upmix decision. Exact mismatch or a successfully drained exception selects the
released path; undrained failure stays fatal. Pending DMA storage is separate
from the published decision. The caller retains scratch and temporary startup
stream until successful completion/retirement.

After a successful check, actual prefill rows>16 selects the operator in both
HC compositions of linear/attention layers and consumes its ready normalized
outputs without another normalization launch. The head remains on the original
separate readout behavior. Inference adds no allocation, host wait, thread or
publication. Deferred MoE branch folding, in-place production stream reuse and
original full buffer lifetime/reuse are still a separate remaining group.

Thirteen focused CPU fixtures pass Debug and ASan/UBSan, covering120 shape/mode/
in-place cases,59 private-operation fault boundaries, all five preparation modes,
fallback/cache/delayed DMA/concurrent first callers, canonical layer validation
and model startup/retirement. They perform no CPU model arithmetic or GPU work.
Local leak detection is off under ptrace; dedicated leak-enabled controls now
pass. [Source-bound local records](benchmarks/2026-10-04/dgx-hc-write-norm-local/local-tests.json).

Dedicated .158 also completes14 CPU fixtures each in Debug, Release and
ASan/UBSan with leak detection enabled. All12 qualification arms/controller now
exit0, including the full CUDA build, original unchanged private check, ordinary
and ASan C controls and CUDA memcheck/initcheck/racecheck/synccheck. The original
oracle freezes seven inputs/20 outputs and five sets of PTX/cubin/IR/SASS.
Every C control proves47 byte-exact fields and60 nonzero-guard cases, including
rows512/2048, all five modes, released/fused and three nonzero guard values.
All282 raw C witnesses and384 archive members verify locally; collection and
independent postflight exit0 and retire278/279 owned identities. The original
849 sources, prior421 sources/seven binaries and reference STOP/full config are
preserved. [Completed frozen GPU qualification](benchmarks/2026-10-04/dgx-hc-write-norm/qualification-summary.json).

The separate full-model observer completes all three arms/controller0. It
records6144 write/norm and6144 upmix enqueues, all548 exact observed128K fields,
all256 full248320-BF16 logits and256 output IDs. Physical prompt is131072 tokens,
context capacity262144, chunks2048, int8 KV, C1,16 I/O workers, device sampling,
temperature0/top-k20/top-p.95/seed1234 and draft off. Prefill frontier is131072;
equivalent late input frontier131326 and committed cache/PLE/history131327. The
last pending original recurrent candidate is excluded. Raw observations total
5154648640 bytes and are separate from performance. Uninstrumented serial
controls and raw model collections/postflights are complete. The shared demand/
cancellation/completion/publication path is unchanged by these diagnostic-only
wrappers. [Complete model-control metadata](benchmarks/2026-10-04/dgx-hc-write-norm/model-summary.json).

| Physical128K prompt,256 AR outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Frozen LIE C17/CUDA write/norm build | 1828.688 | 26.095 |
| Unchanged original TensorFold v0.6.1 | 2345.349 | 31.002 |

These are one serial paired trial, warmup0/repetition1, without diagnostic
captures or MTP. The preceding native point was1788.386/25.880 with its own
original control2350.432/31.019. The new point is2.25% above the preceding
native prefill observation; uncontrolled filesystem/thermal history and one
pair do not establish a repeatable or causal gain. Current native/original
ratios are0.7797 prefill and0.8417 decode. The remaining execution differences
are still material. [Complete timings and independently recomputed rates](benchmarks/2026-10-04/dgx-hc-write-norm/performance-summary.json).

All four immutable collections and independent postflights exit0. Their
384/831/571/16 archive members, all1802 members locally, all1352 model raw
bindings and all282 private self-check witnesses verify. Native sampled results
use the actual eight-byte signed32-token/unsigned32-status contract; every one
of256 statuses is zero and every token matches original output. Initial local
audit's four-byte assumption retains exit1; corrected audits use the unchanged
captured ABI. Qualified source/binaries and original sources/reference remain
unchanged. [Complete phase bindings](benchmarks/2026-10-04/dgx-hc-write-norm/phase-completion.json).

The prepared performance controller initially expected the preceding13-file
prompt change list and would refuse the actual11-file write/norm scope. Static
evaluation preserved that refusal before correction; both model controllers
now accept the actual frozen scope and refuse missing/extra/reordered sources,
wrong count and changed reactive ownership. Collection also requires actual
write/norm activation and binds the same-source/full548-field/256-logit control
by its report hash. Thirty predicate cases pass. The first predicate harness's
nonzero-integer-versus-True assertion retains exit1; corrected checks use truth
values. Model capsule6e3e37bd6ea91ef7 supersedes unlaunched20d35133b525bf0d.
[Controller checks](benchmarks/2026-10-04/dgx-hc-write-norm/control-gate-tests.json).

Two current runtime files differ from the qualified frozen build:
`include/lie/cuda_head.h` and `src/cuda_head.c`, for the additive, unselected
[final readout API](DGX-HEAD-READOUT.md) at checkpointd2fb2c3. The local archive
audit explicitly records those differences; it does not qualify them using the
preceding source binding. Every remaining qualified runtime hash matches.

Failures are preserved in local `evidence/native-hc-write-norm-local-r1` through
`r5`: wrong-host DGX profile configuration, two fixture compilation errors,
then incorrect fixture expectations for legitimate H/HOUT aliasing and a tiny
aligned span that did not overflow. The corrected run is `local-r6`; sanitizer
configuration/build/test records are `native-hc-write-norm-asan-r1`. Validators
were not weakened to satisfy these fixtures.

Next conversion is the remaining deferred-branch/in-place-buffer/finalization
group, including graph selection of the prepared readout-only API. GDN/attention
multi/tree/prefill dispatch, batching/context growth/PLE read-ahead and CUDA
Graph preparation/selection/fallback also remain. Final requested context/
output/concurrency/quality/performance coverage stays open. MTP and vision
retain their existing fork ownership.
