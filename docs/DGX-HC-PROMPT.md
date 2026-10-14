# Activated C17 HC prompt integration

The model owner now selects the byte-qualified HC prefill upmix with original
eligibility, private preparation and released fallback. A fresh .158 CUDA build,
actual original-input self-check, host/CUDA sanitizer controls and full128K model
comparison qualify this increment. Complete engine conversion and performance
acceptance remain open.

Eligible GB10 preparation uses the original private seed2639, rows17/32 and
released projection/mix. It checks UP/mixed/sums with `store_up=1`, then checks
mixed/sums with production `store_up=0`. Exact byte mismatch or an enqueue
exception caches released fallback. An unsuccessful drain returns backend
failure and retains the caller's borrowed scratch/stream. Subsequent prepares
also reject an undrained device decision. A delayed DMA destination has separate
process-lifetime storage and cannot mutate the published decision. A C17 mutex
shares one process-lifetime decision per device, retaining no GPU/model loans.

The model owner admits8478740 scratch bytes within its existing working arena
and uses a temporary nondefault startup stream. Capability12.1, model D2560,
streams4/low320 and admitted max_rows>=512 select preparation. Actual prompt
rows>=512 select the qualified fusion. Decode, smaller prompt windows and failed
checks retain existing kernels. Selection is automatic.

Linear, attention and head compositions have explicit prompt entry points.
Their validators include tiled weights in the complete canonical loan topology,
including the other HC, recurrent/cache/MoE operands and immutable guards,
before the first launch. Only the new prompt entry permits an invalid UP
intermediate. Existing public argument layouts/APIs preserve full UP validity.
The old workspace reservation remains to support fallback without allocation.

Preparation may block during setup; inference begin/step/enqueue add no host
wait, allocation or thread. C17 credit, cancellation, completion and candidate
publication remain shared independently of HTTP. The owner snapshot reports
preparation/fallback and upmix submissions; submissions count accepted enqueues,
not device completions or a measured reactive speedup.

Nine local focused CTests pass Debug and ASan/UBSan. They cover30 helper failure
boundaries, mismatch/failed drain, four concurrent first callers,14 startup and
two private-stream retirement failures. CPU fixtures execute no model arithmetic
or GPU work. Local LeakSanitizer is disabled under ptrace; the dedicated .158
fully instrumented12-case CPU suite passes with leak detection enabled.
[Source-bound local controls](benchmarks/2026-10-04/dgx-hc-prompt/final-tests.json).

Fresh qualification passes all11 arms: Debug/Release/ASan CPU suites, complete
CUDA build, separate ASan diagnostic build, ordinary/ASan original-input device
checks and memcheck/initcheck/racecheck/synccheck. All30 fields match unchanged
original frozen inputs/outputs, across180 archived binary witnesses. Each arm
passes six nonzero-guard cases with uninitialized operands, nine untouched
outputs and preserved guards, plus one cached decision with no additional draws.
The ASan GPU driver links release numerical libraries; the separate CPU suite
instruments C17 owner lifetimes. [GPU qualification](benchmarks/2026-10-04/dgx-hc-prompt/qualification.json).

Actual model controls use131072 physical tokens, capacity262144, chunk2048,
256 AR outputs, C1, int8 KV, device sampling, T0/K20/P0.95/seed1234, drafts off.
All548 observed fields are byte exact, including256 complete248320-value BF16
logit vectors; all256 output IDs match. The equivalent late linear input frontier
is131326 and committed decode cache/PLE/history frontier131327. The last pending
original recurrent candidate remains explicitly excluded. Creation reports a
successful check/count0; final retirement reports6144 upmix submissions:
64 prompt chunks ×48 layers ×2 HC connections. This verifies actual selection.
[Model capture](benchmarks/2026-10-04/dgx-hc-prompt/capture.json),
[every observed field](benchmarks/2026-10-04/dgx-hc-prompt/field-comparison.json),
[owner activation](benchmarks/2026-10-04/dgx-hc-prompt/hc-final.json).

Separate uninstrumented controls use the same qualified production executable,
source and physical workload, warmups0/repetitions1. Original execution retains
its frozen slots5/depth6, both HC fusers and eager AR selection. Neither arm
uses MTP. These serial one-trial measurements establish the remaining difference;
filesystem/thermal history is uncontrolled and no causal fusion/reactive gain or
broader quality/performance acceptance is claimed.

| 128K physical prompt, 256 AR outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| LIE C17 owner/current CUDA path | 1788.386 | 25.880 |
| Original TensorFold v0.6.1 | 2350.432 | 31.019 |

[Complete timing values](benchmarks/2026-10-04/dgx-hc-prompt/timing-summary.json),
[frozen arguments and complete output gate](benchmarks/2026-10-04/dgx-hc-prompt/128k-control.json).
The preceding unfused loader control measured1722.700/2338.477 prefill and
25.795/31.011 decode; those are separate trials, not a controlled before/after.

All421 compiled-source and192 runtime/build hashes verify. The preceding403
sources/six binaries and original849-source capsule remain unchanged. Thirteen
preceding runtime files change; nine are added. Existing numerical kernel
sources, including the independently qualified private RNG and upmix, and
shared C17 scheduling/state/metrics retain preceding hashes. Four
collection/independent-postflight pairs pass; all four
archive transports and every249/829/571/16 member verify locally, without
extraction. Raw proofs, sources, build/cache and immutable archives persist
locally and on .158 outside `/tmp`. Reference STOP/full configuration/image/
mounts are preserved, GPU/lease release is verified, and no publication occurs.
[Complete receipt bindings](benchmarks/2026-10-04/dgx-hc-prompt/receipt-bindings.json).

`tools/tensorfold-execution-audit.py --hc-prompt` checks the current complete
source, self-check raw witnesses, activation/logits/output and archive bindings.
It reruns the unmodified ancestor auditor from0867fc5 in a separately rebuilt,
hash-verified403-source view. This preserves every prior815-original/183-runtime
gate while checking current192-runtime source separately. The older
`--hc-check-rng` mode still correctly rejects the changed current integration.
Initial driver-build125, initial historical-view1 and initial witness-metadata
comparison1 remain preserved; corrected checks compare exact byte size/hash,
retain original dtype/shape metadata and restore all ancestor fixtures. Local
parser/archive checks refuse34 malformed proofs. [Complete current audit](benchmarks/2026-10-04/dgx-hc-prompt/execution-audit.json).

Five original execution groups remain:

| Remaining group | Work still required |
| --- | --- |
| HC writeback/normalization | Preserve the original fused operator, eligibility, self-check and fallback. |
| Deferred branches and buffers | Preserve pending branch, in-place HC streams and original buffer reuse/lifetime. |
| GDN and attention dispatch | Complete multi/tree GDN, multi-attention and prefill attention paths. |
| Batching and context growth | Preserve batched forward, memory growth and PLE next-chunk read-ahead. |
| CUDA Graph selection | Preserve original single-slot graph preparation, dispatch and fallback. |

After these groups, acceptance still requires the requested larger-context
matrix,2048 output tokens, concurrency and broader quality/performance checks.
Requested256K/1M tests need actual admitted memory/context qualification;128K
numerical results do not establish those limits. MTP/vision remain assigned to
their existing forks. Next conversion: the original HC writeback/norm path,
with a separate exact numerical and frozen-workload performance gate.
