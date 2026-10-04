# C17 HC prompt integration candidate

The worktree now connects the byte-qualified HC upmix primitive and private
RNG to the model owner. This is a **CPU-qualified integration candidate**:
no new CUDA build, device self-check, whole-model numerical run or performance
control has yet qualified this source. The last GPU-qualified model remains
checkpoint566ad66; independent generator qualification remains0867fc5.

Eligible GB10 preparation uses the original private seed2639, rows17/32 and
released projection/mix. It checks UP/mixed/sums with `store_up=1`, then checks
mixed/sums with production `store_up=0`. Exact byte mismatch or an enqueue
exception caches released fallback. An unsuccessful drain returns backend
failure and retains the caller's borrowed scratch/stream. Subsequent prepares
also reject an undrained device decision. A possible delayed DMA destination
has separate process-lifetime storage and cannot mutate the published decision. A C17 mutex shares
one process-lifetime decision per device; it retains no GPU or model loans.

The model owner admits8478740 scratch bytes within its existing shared working
arena and uses a temporary nondefault startup stream. Device capability12.1,
model D2560/streams4/low320 and admitted max_rows>=512 select preparation.
Actual prompt rows>=512 select the qualified fusion. Decode, smaller prompt
windows and failed checks retain existing kernels. Selection is automatic.

Linear, attention and head compositions have explicit prompt entry points.
Their validators include tiled weights in the complete canonical loan topology,
including the other HC, recurrent/cache/MoE operands and immutable guards,
before the first launch. Only the new prompt entry permits an invalid UP
intermediate. Existing public argument layouts/APIs preserve full UP validity.
The old workspace reservation remains to support fallback without allocation.

Preparation may block during model setup; inference begin/step/enqueue do not
add a host wait, allocation or thread. Original C17 credit, cancellation,
completion and candidate publication remain shared independently of HTTP.
The new owner snapshot reports preparation/fallback and upmix submissions;
these counts are submissions, not GPU completions or measured speedup.

Nine focused CTests pass in ordinary Debug and fully instrumented ASan/UBSan
builds. All configure/build/test commands exit0. The local container cannot
run LeakSanitizer under ptrace; local leak detection is explicitly disabled,
with dedicated leak-enabled/GPU qualification still pending. These CPU tests
execute no model arithmetic and access no GPU. They cover:

- eligibility at511/512/2048 rows, omitted UP wiring and stop-at-error ordering;
- tiled/canonical/guard aliases across both HCs and the complete compositions;
- private preparation draw order,30 fault boundaries, mismatch, failed drain
  and four concurrent first callers sharing exactly one device decision;
- the model owner's14 startup and two private-stream retirement failure
  boundaries, retaining stream/arena/pin/handle until successful retirement;
- existing graph PP/TG, bounded logits, no-head, BF16/int8 and cancellation
  ownership fixtures.

[Source-bound final CPU controls](benchmarks/2026-10-04/dgx-hc-prompt/final-tests.json),
[initial build and focused suites](benchmarks/2026-10-04/dgx-hc-prompt/build-tests.json),
[additional startup ownership coverage](benchmarks/2026-10-04/dgx-hc-prompt/startup-lifetimes.json).
Full logs and exact command exit codes persist under local
`evidence/native-hc-prompt-local-r1` through`r5`.

The prior `--hc-check-rng` source audit correctly refuses the changed model
build/source; its exit1 is preserved locally. The old GPU gate remains bound
to its original checkpoint rather than accepting this candidate by removing
additional checks. A new complete source/build and activation proof is required.
[Prior gate refusal](benchmarks/2026-10-04/dgx-hc-prompt/prior-gate-refusal.json).

Next: fresh .158 lease/identity preflight, consistent native CUDA rebuild,
original-input self-check/guard/CUDA sanitizer controls, then whole-model128K
state/logits/output and uninstrumented native/original performance controls.
The other original HC writeback/norm fusion, pending-branch/in-place streams,
multi/tree GDN, multi/prefill attention, batching/growth/read-ahead and single-slot
CUDA Graph paths still remain conversion obligations. Larger contexts,2048
outputs, concurrency and quality remain final acceptance work. MTP/vision
remain assigned to their existing forks.

No remote process, model, reference container, fan/power setting or qualified
artifact changes during this CPU integration increment. No publication.
